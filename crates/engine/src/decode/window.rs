//! Windows of up to MAX_COLS columns (verification rounds, quiet prompt windows).

use super::*;

/// MAD_KTRACE: push constants of `nan_check.comp` (one buffer checkpoint per dispatch).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NanArgs {
    pub(crate) src: u64,
    pub(crate) flags: u64,
    pub(crate) n: u32,
    pub(crate) tag: u32,
    /// Flag word: 0 = residual, 1 = mixed, 2 = out, 3 = GDN state.
    pub(crate) slot: u32,
    /// Word that receives the first-bad-element index (the window keeps slot+16; prefill uses 64+il
    /// and 104.. so 40 layer tags never collide with idx words).
    pub(crate) idx_word: u32,
}
unsafe impl gpu::Args for NanArgs {}

impl<'g> Decoder<'g> {
    /// Records the step for a verify window of `cols` columns (TODO 6.3): the same sequence as
    /// [`Decoder::record`] with every kernel in its multi-column form on the window scratch. Weights are
    /// read once per window where the kernel allows it (dense mat-vecs, mixers, router, shared expert).
    /// GDN states, conv windows and the PLE history are not advanced (lazy commit, TODO 6.4).
    /// `log`: also copy each layer's routed expert ids to the expert log (TODO B5).
    /// `split` = (a, b): the first `a` columns are the decoder's sequence, the other `b` the second
    /// one's ([`Decoder::split_on`], TODO MA1) — the sequence-bound kernels once per sequence.
    pub(super) fn record_window(
        &self,
        cols: u32,
        quiet: bool,
        log: bool,
        split: Option<(u32, u32)>,
    ) -> Result<(Commands<'g>, u64)> {
        let (k, s) = (&self.k, &self.ws);
        let step = self.step.addr;
        // (step header, first column, columns) per sequence; the second with its own buffers
        let second = split.map(|(a, b)| {
            assert_eq!(a + b, cols);
            (self.second().expect("a second sequence"), a, b)
        });
        let second = second.as_ref().map(|(sp, a, b)| (sp, *a, *b));
        let own_cols = second.map_or(cols, |(_, a, _)| a);
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        // Debug (bisecting differences against the plain step): WIN_PLAIN = comma-separated families
        // (gdn, ple) recorded with the plain single-token kernels. Only meaningful for 1-column windows
        // that are all accepted: those kernels advance the state at once and ignore the commit count.
        let plain = std::env::var("WIN_PLAIN").unwrap_or_default();
        let plain = |f: &str| cols == 1 && plain.split(',').any(|x| x == f);
        // timing ablation ([`Decoder::set_skip`])
        let on = |f: &str| self.records(f);
        // MAD_KTRACE: flag the first NaN checkpoint per buffer class (nan_check.comp). Tags are
        // il * 2 + side within each class; the head residual uses 80. Each class has its own flag
        // word so one poisoned early buffer does not hide the others. The fill is recorded in the
        // stream so every replay of this cached command resets the flags before the checks.
        let nanchk = ktrace();
        let (kn, nflags) = (&self.k.nan, self.step.addr + STEP_NANCHK);
        let nanchk_buf = |r: &mut Recorder<'g>, addr: u64, n: u32, tag: u32, slot: u32| {
            r.dispatch(
                kn,
                [n.div_ceil(256), 1, 1],
                &NanArgs {
                    src: addr,
                    flags: nflags,
                    n,
                    tag,
                    slot,
                    idx_word: slot + 16,
                },
            );
        };
        if nanchk {
            r.fill(&self.step, STEP_NANCHK, 128, u32::MAX);
            r.barrier();
            // MAD-FWSP: scan every mixer's gamma (the F32 hc-norm weight) at window start. If a
            // GPU copy holds NaN/Inf, hc_norm poisons xn from a clean residual — and the poison
            // would be in the weights, not in the activations. Slot 8, tags as usual.
            for (il, l) in self.layers.iter().enumerate() {
                for (mw, side) in [(&l.hc_attn, 0u32), (&l.hc_ffn, 1u32)] {
                    nanchk_buf(&mut r, mw.norm, 8192, il as u32 * 2 + side, 8);
                }
            }
            nanchk_buf(&mut r, self.head.mixer.norm, 8192, 80, 8);
            r.barrier();
        }
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        // column c's token id = word 4 + c (the embed kernel reads word 1 + c of its step address)
        k.ple
            .record_embed_cols(&mut r, &self.ple, step + STEP_WIN_TOK - 4, s.res[cur], cols);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                let c = pending.take().unwrap();
                for col in 0..cols as u64 {
                    k.hc.record_combine(
                        &mut r,
                        s.res[cur] + col * 8192 * 4,
                        c.out + col * 2048 * 4,
                        c.inj + col * 16,
                    );
                }
                r.barrier();
                if !on("ple") {
                } else if plain("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_WIN_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                } else {
                    let mut seqs = vec![crate::ple::PleSeq {
                        step,
                        win: self.ple_win,
                        store: self.ple_store,
                        c0: 0,
                        cols: own_cols,
                    }];
                    if let Some((sp, a, b)) = second {
                        seqs.push(crate::ple::PleSeq {
                            step: step + STEP_SEQ_B,
                            win: sp.ple_win,
                            store: sp.ple_store,
                            c0: a,
                            cols: b,
                        });
                    }
                    k.ple.record_ple_window_seqs(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        &seqs,
                        step + STEP_WIN_PLE,
                        s.res[cur],
                        cols,
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        true,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        cols,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) if plain("gdn") => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Gdn(w, st) => {
                            if nanchk {
                                // S (f32[32 × 128 × 128]) + the conv window: the exact block size
                                nanchk_buf(
                                    &mut r,
                                    *st,
                                    (32 * 128 * 128 + 3 * 8192) as u32,
                                    il as u32,
                                    3,
                                );
                            }
                            let mut seqs = vec![crate::gdn::GdnSeq {
                                state: *st,
                                store: self.gdn_stores[il].as_ref().unwrap(),
                                step,
                                c0: 0,
                                cols: own_cols,
                            }];
                            if let Some((sp, a, b)) = second {
                                seqs.push(crate::gdn::GdnSeq {
                                    state: *st - self.states.buffer.addr + sp.states,
                                    store: sp.gdn_stores[il].as_ref().unwrap(),
                                    step: step + STEP_SEQ_B,
                                    c0: a,
                                    cols: b,
                                });
                            }
                            k.gdn.record_window_seqs(
                                &mut r, &k.mv, w, &s.gdn, self.eps, &seqs, s.mixed, s.out, cols,
                            )
                        }
                        Mixer::Attn(w, c) => {
                            let mut seqs = vec![crate::attn::AttnSeq {
                                cache: c,
                                step,
                                c0: 0,
                                cols: own_cols,
                                mpos: k.attn.mpos,
                            }];
                            if let Some((sp, a, b)) = second {
                                seqs.push(crate::attn::AttnSeq {
                                    cache: sp.attn[il].as_ref().unwrap(),
                                    step: step + STEP_SEQ_B,
                                    c0: a,
                                    cols: b,
                                    mpos: sp.mpos,
                                });
                            }
                            // this layer's tree-stash region: every layer's column 2 writes its
                            // own, or the layers clobber each other's stash before the `[0, 2]`
                            // fix-up reads it (r3: all cells ended up holding the last layer's
                            // alt K/V). Chain windows never set the tree flag, so the base only
                            // matters for tree windows.
                            let attn_i = (0..il).filter(|&j| is_attn(j)).count() as u64;
                            k.attn.record_cols_seqs(
                                &mut r,
                                &k.mv,
                                w,
                                &s.attn,
                                &seqs,
                                self.eps,
                                self.rope_base,
                                s.mixed,
                                s.out,
                                s.attn.tkv + attn_i * crate::attn::TKV_LAYER_BYTES,
                                cols,
                            )
                        }
                    }
                } else {
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    k.moe.record_parts(
                        &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, cols, routed, shared,
                    );
                }
                r.barrier();
                if nanchk {
                    let t = (il * 2 + side) as u32;
                    nanchk_buf(&mut r, s.res[cur], 8192, t, 0);
                    nanchk_buf(&mut r, s.mixed, 2048, t, 1);
                    nanchk_buf(&mut r, s.out, 2048, t, 2);
                    // the unfused HC chain intermediates of this side's record_mixer
                    nanchk_buf(&mut r, s.hc.xn, 8192, t, 4);
                    nanchk_buf(&mut r, s.hc.li, 260, t, 5);
                    nanchk_buf(&mut r, s.hc.lo, 256, t, 6);
                    nanchk_buf(&mut r, s.hc.g, 8192, t, 7);
                    r.barrier();
                }
                if nanchk && il == 0 && side == 0 {
                    // MAD-FWSP: freeze the first mixer's evidence — the heads of xn (the norm
                    // output) and of the residual hc_norm read — into the step buffer, because
                    // every later layer reuses the same scratch. The window runs on its own
                    // workspace scratch, so pick whichever arena holds the address.
                    // Zone after the 32 flag/idx words.
                    let pick = |a: u64| -> Option<(&gpu::Buffer, u64)> {
                        for sb in [&self.scratch.buffer, &self.wscratch.buffer] {
                            if a >= sb.addr && a + 4096 <= sb.addr + sb.size {
                                return Some((sb, a - sb.addr));
                            }
                        }
                        None
                    };
                    if let (Some((sb1, o1)), Some((sb2, o2))) = (pick(s.hc.xn), pick(s.res[cur])) {
                        r.copy(sb1, o1, &self.step, STEP_NANCHK + 128, 4096);
                        r.copy(sb2, o2, &self.step, STEP_NANCHK + 128 + 4096, 4096);
                    }
                }
                // the router's ids of this layer, before the next layer's router rewrites them (a
                // barrier lies between: the next mixer's)
                if let (true, 1, Some((dst, off))) = (log, side, self.elog_dst(il)) {
                    let src = &self.wscratch.buffer;
                    r.copy(src, s.moe.ids - src.addr, dst, off, cols as u64 * 32);
                }
                pending = Some(Combine {
                    out: s.out,
                    inj: s.inj[m % 2],
                });
                m += 1;
            }
        }
        self.record_mixer(
            &mut r,
            true,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            cols,
        );
        cur = 1 - cur;
        if quiet {
            r.barrier_host();
            return Ok((r.finish()?, s.res[cur]));
        }
        r.barrier();
        if nanchk {
            nanchk_buf(&mut r, s.res[cur], 8192, 80, 0);
            r.barrier();
        }
        if on("head") {
            k.mv.record_batch(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                self.head.rb,
                N_VOCAB,
                s.mixed,
                s.logits,
                &Batch::cols(cols, 2048, N_VOCAB),
            );
        }
        r.barrier();
        if on("sampler") {
            k.smp.record_cols(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_WIN_PARAMS,
                STEP_WIN_PARAMS_STRIDE,
                step + STEP_WIN_OUT,
                STEP_WIN_OUT_STRIDE,
                cols,
            );
        }
        r.barrier_host();
        Ok((r.finish()?, s.res[cur]))
    }

    /// Verify window (TODO 6.3): decodes `toks` (1..=4 tokens) at positions `pos ..` in one step, as if
    /// they were decoded one by one, and samples after each of them (`params[c]` for column c). `ples` =
    /// the gathered PLE embeddings of the columns (2048 floats each). The attention caches are appended,
    /// but GDN states, conv windows and the PLE history stay at the committed sequence: call
    /// [`Decoder::accept`] with the number of columns that become part of the sequence before the next
    /// window, which then commits exactly those. Each column's result is bit-identical to plain steps.
    pub fn window(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        self.window_common(toks, pos, ples, params, false)
    }

    /// TODO R3: [`Decoder::window`] for the tree window `[id, d1, d1', d2]`: columns 1 and 2 are the
    /// head's two candidates of one position and column 3 sits behind `d1`, so the columns are not at
    /// `word 0 + column` — the step buffer carries their position offsets ([`STEP_WIN_POS`]) and the
    /// tree marker ([`STEP_WIN_TREE`]). Accept it with [`Decoder::accept_path`], whose path lists the
    /// window columns that joined the sequence.
    pub fn window_tree(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: &[SampleParams],
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        assert_eq!(toks.len(), MAX_COLS, "the tree window is [id, d1, d1', d2]");
        self.window_common(toks, pos, ples, params, true)
    }

    fn window_common(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: &[SampleParams],
        tree: bool,
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        assert_eq!(params.len(), toks.len());
        let t = self.window_run(toks, pos, ples, Some(params), tree)?;
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let tr = std::time::Instant::now();
        let outs = (0..toks.len())
            .map(|c| {
                Pick::from_bytes(&b[(STEP_WIN_OUT + c as u64 * STEP_WIN_OUT_STRIDE) as usize..])
            })
            .collect();
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((outs, t))
    }

    /// The whole sampler output of column `col` of the last window (candidates and probabilities;
    /// [`Decoder::window`] reads only the head).
    pub fn window_out(&mut self, col: u32) -> SampleOut {
        assert!(col < self.win_last.0);
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let o = (STEP_WIN_OUT + col as u64 * STEP_WIN_OUT_STRIDE) as usize;
        SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
    }

    /// [`Decoder::window`] for tokens whose predictions are not needed (a prompt, 4 tokens at a time:
    /// every weight is read once per window instead of once per token): the same step without the LM
    /// head and the sampler. State, caches and the window residual are written exactly as by `window`;
    /// [`Decoder::accept`] the columns afterwards.
    pub fn window_quiet(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
    ) -> Result<Option<gpu::Timings>> {
        self.window_run(toks, pos, ples, None, false)
    }

    /// The position offsets of the tree window's columns (TODO R3): `d1'` shares `d1`'s position,
    /// `d2` sits behind `d1`.
    const TREE_POS: [u32; MAX_COLS] = [0, 1, 1, 2];

    pub(super) fn window_run(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: Option<&[SampleParams]>,
        tree: bool,
    ) -> Result<Option<gpu::Timings>> {
        assert!(!self.q35, "qwen35moe: no verify window (TODO QM3)");
        // TODO R3: the tree needs the shipping attention forms — the XP variants are chain-only.
        assert!(
            !tree || !(self.k.attn.xp || self.k.attn.xp_sparse),
            "the tree window needs the shipping attention forms (ATTN_XP / ATTN_SPARSE_XP off)"
        );
        let cols = toks.len();
        assert!((1..=MAX_COLS).contains(&cols), "1..=4 columns");
        assert!(
            pos as usize + cols <= self.ctx as usize,
            "window beyond the context"
        );
        assert_eq!(ples.len(), cols * 2048);
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        self.tier_before(tier::TRUNK, pos, cols as u32)?;
        let quiet = params.is_none();
        if quiet && self.cmd_winq[cols - 1].is_none() {
            self.cmd_winq[cols - 1] = Some(self.record_window(cols as u32, true, false, None)?);
        }
        let log = !quiet && self.elog_tick();
        if log {
            self.elog_cmd(cols)?;
        } else if !quiet && self.cmd_win[cols - 1].is_none() {
            self.cmd_win[cols - 1] = Some(self.record_window(cols as u32, false, false, None)?);
        }
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        let o = STEP_COMMIT_WORD as usize * 4;
        b[o..o + 4].copy_from_slice(&self.commit.to_le_bytes());
        // TODO R3: the lazy commit's mode and path (the previous window's) and this window's
        // per-column position offsets — the chain kernels never read these words.
        let o = STEP_COMMIT_MODE as usize;
        b[o..o + 4].copy_from_slice(&(self.commit_tree as u32).to_le_bytes());
        if self.commit_tree {
            for (i, &c) in self.commit_path.iter().enumerate() {
                let o = (STEP_COMMIT_PATH + 4 * i as u64) as usize;
                b[o..o + 4].copy_from_slice(&c.to_le_bytes());
            }
        }
        let o = STEP_WIN_TREE as usize;
        b[o..o + 4].copy_from_slice(&(tree as u32).to_le_bytes());
        if tree {
            // TODO R3: the scratch slot this window's column 2 writes; the fix-up of a pending
            // [0, 2] commit reads the other one (see STEP_WIN_SLOT).
            let o = STEP_WIN_SLOT as usize;
            b[o..o + 4].copy_from_slice(&self.tree_slot.to_le_bytes());
            self.tree_slot ^= 1;
        }
        for c in 0..toks.len() {
            let off = if tree { Self::TREE_POS[c] } else { c as u32 };
            let o = (STEP_WIN_POS + 4 * c as u64) as usize;
            b[o..o + 4].copy_from_slice(&off.to_le_bytes());
        }
        for (c, t) in toks.iter().enumerate() {
            let o = STEP_WIN_TOK as usize + 4 * c;
            b[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_WIN_PLE as usize;
        for (i, v) in ples.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (c, p) in params.unwrap_or(&[]).iter().enumerate() {
            let o = (STEP_WIN_PARAMS + c as u64 * STEP_WIN_PARAMS_STRIDE) as usize;
            b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let (cmd, res) = if quiet {
            self.cmd_winq[cols - 1].as_ref().unwrap()
        } else if log {
            self.elog.as_ref().unwrap().cmd_for(cols)
        } else {
            self.cmd_win[cols - 1].as_ref().unwrap()
        };
        let t = self.gpu.run(cmd)?;
        let res = *res;
        if ktrace() {
            self.ktrace_window(cols, pos, quiet, res);
        }
        if log {
            self.elog_read(cols);
        }
        self.win_last = (cols as u32, res);
        self.win_pos = pos;
        self.h_src = HSrc::Lost;
        self.commit = 0;
        self.awaiting = cols as u32;
        Ok(t)
    }
}
