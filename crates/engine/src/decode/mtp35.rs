//! The teacher MTP sidecar's drafts (TODO AR3): [`Decoder::set_mtp_sidecar`] installs the loaded
//! teacher GGUF, [`Decoder::draft`] chains its greedy drafts and [`Decoder::mtp_debug35`] runs one
//! step for the tests. The step is `mtp_in35` → `eh_proj` → attn norm → the block's dense
//! attention on the sidecar's own cache → residual add → post-attention norm → dense SwiGLU FFN →
//! residual add → `shared_head_norm` → the teacher head → greedy pick. The bookkeeping (catch-up
//! cells, [`HSrc`] arms, the command cache) mirrors [`super::mtp`]'s qwen4exp draft exactly; the
//! hidden rows are the trunk's 8192-wide residual at its first 5120 columns.

use super::*;

/// One sidecar draft step's reach (the qwen4exp [`MtpRun`], reused).
type Step35 = MtpRun;

/// `MTP_H_NORM` (TODO AR3): which hidden row the sidecar consumes as h.
/// 1 (default): the trunk-side rows (the prefill fill's h, the catch-up cells, the draft's h0) go
/// through the trunk's `output_norm` first — the post-norm hidden state llama.cpp feeds the
/// sidecar as `t_h_nextn` (assigned after the norm in qwen35.cpp). 0: the raw residual, as the
/// qwen4exp MTP path feeds it. 2: mode 1 plus the chained steps consume the sidecar's own
/// `shared_head_norm` output (measured identical to mode 1, kept for the A/B).
/// Measured on the parity prompts at N=32: mode 1 acceptance 0.605 vs mode 0's 0.580 and
/// llama.cpp-rdna3's 0.619 on the same prompts — the raw-h drafts were the one semantic the two
/// still differed in, after the Q4_0 kernel fix had lifted acceptance off 0.000.
pub(super) fn h_norm_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("MTP_H_NORM").as_deref() {
        Err(_) | Ok("1") => 1,
        Ok("0") => 0,
        Ok("2") => 2,
        Ok(v) => panic!("MTP_H_NORM = {v}"),
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct In35Args {
    pub tok: u64,
    pub emb: u64,
    pub enorm: u64,
    pub hnorm: u64,
    pub h: u64,
    pub cat: u64,
    pub eps: f32,
    pub pad: u32,
    pub row_bytes: u32,
    pub rows: u32,
}
unsafe impl Args for In35Args {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Kv35Args {
    pub step: u64,
    pub kf: u64,
    pub vf: u64,
    pub kn: u64,
    pub kc: u64,
    pub vc: u64,
    pub eps: f32,
    pub rope_scale: f32,
    pub pad: u32,
}
unsafe impl Args for Kv35Args {}

impl<'g> Decoder<'g> {
    /// The teacher MTP sidecar is installed ([`Decoder::set_mtp_sidecar`]).
    pub fn mtp_sidecar(&self) -> bool {
        self.mtp35.is_some()
    }

    /// Installs the teacher MTP sidecar ([`crate::mtp35::load_mtp_sidecar`]'s weights): the draft
    /// path, the verify window's accept bookkeeping and the prefill fill go live. The decoder must
    /// be the `qwen35` dense one and carry no sidecar yet.
    pub fn set_mtp_sidecar(&mut self, w: &crate::weights::DeviceWeights) -> Result<()> {
        assert!(self.q35d, "the MTP sidecar drafts the qwen35 dense path");
        assert!(self.mtp35.is_none(), "the sidecar is installed once");
        let sc = crate::mtp35::Sidecar35::new(self.gpu, w, self.ctx)?;
        self.mtp35 = Some(sc);
        Ok(())
    }

    /// Records one sidecar step: token at `tok` (u32 address), position at word 0 of `pos`, hidden
    /// row `h_in` (f32[5120] inside the 8192-wide trunk residual). [`Step35::Cell`] stops at the
    /// cache append; [`Step35::Draft`] runs the whole block and the head, writing the greedy
    /// [`SampleOut`] to the draft's address. Returns h_out's address (the resident `m_res[0]`).
    pub(super) fn record_mtp35_step(
        &self,
        r: &mut Recorder<'g>,
        tok: u64,
        pos: u64,
        h_in: u64,
        run: Step35,
    ) -> u64 {
        let (k, s) = (&self.k, &self.s);
        let sc = self.mtp35.as_ref().expect("no sidecar");
        let w = &sc.w;
        r.dispatch(
            &k.mtp_in35,
            [1, 1, 1],
            &In35Args {
                tok,
                emb: w.emb,
                enorm: w.enorm,
                hnorm: w.hnorm,
                h: h_in,
                cat: sc.cat,
                eps: self.eps,
                pad: 0,
                row_bytes: w.emb_rb as u32,
                rows: N_VOCAB,
            },
        );
        r.barrier();
        // eh_proj · cat → the block's input row
        k.mv.record(r, w.eh_ty, w.eh, 10_240, w.eh_rb, 5120, sc.cat, s.m_res[0]);
        r.barrier();
        k.plain
            .record_norm(r, s.m_res[0], w.attn_norm, s.mixed, self.eps);
        r.barrier();
        let rope_scale = self.rope_base.powf(-2.0 / 32.0);
        let Step35::Cell = run else {
            // the whole block: dense attention on the sidecar's own cache
            k.dense.record(
                &k.attn,
                r,
                &k.mv,
                &w.attn,
                &s.attn,
                &sc.cache,
                self.eps,
                self.rope_base,
                pos,
                s.mixed,
                s.out,
            );
            r.barrier();
            k.plain.record_add(r, s.m_res[0], s.out, s.m_res[1]);
            r.barrier();
            k.plain
                .record_norm(r, s.m_res[1], w.post_norm, s.mixed, self.eps);
            r.barrier();
            self.record_ffn35(r, &w.ffn);
            r.barrier();
            k.plain.record_add(r, s.m_res[1], s.out, s.m_res[0]);
            r.barrier();
            k.plain
                .record_norm(r, s.m_res[0], w.head_norm, s.mixed, self.eps);
            r.barrier();
            k.mv.record(
                r, w.head_ty, w.head, 5120, w.head_rb, N_VOCAB, s.mixed, s.logits,
            );
            r.barrier();
            let Step35::Draft(o) = run else {
                unreachable!()
            };
            k.smp.record_argmax(r, s.logits, N_VOCAB, s.cand, o, 0);
            r.barrier();
            return s.m_res[0];
        };
        // Cell: the k / v projections and the cache append (`mtp_kv35`), no attention
        let (a, kn) = (&w.attn, w.attn.k_norm);
        k.mv.record(r, a.k.ty, a.k.addr, 5120, a.k.rb, 1024, s.mixed, sc.kf);
        k.mv.record(r, a.v.ty, a.v.addr, 5120, a.v.rb, 1024, s.mixed, sc.vf);
        r.barrier();
        r.dispatch(
            &k.mtp_kv35,
            [4, 1, 1],
            &Kv35Args {
                step: pos,
                kf: sc.kf,
                vf: sc.vf,
                kn,
                kc: sc.cache.k(),
                vc: sc.cache.v(),
                eps: self.eps,
                rope_scale,
                pad: 0,
            },
        );
        r.barrier();
        s.m_res[0]
    }

    /// The block's dense SwiGLU FFN (17408): `s.mixed` in, `s.out` out, through `s.ffn[0..3]`.
    fn record_ffn35(&self, r: &mut Recorder<'g>, f: &crate::q35::DffnW) {
        let (k, s) = (&self.k, &self.s);
        k.mv.record(
            r,
            f.gate.ty,
            f.gate.addr,
            5120,
            f.gate.rb,
            17_408,
            s.mixed,
            s.ffn[0],
        );
        k.mv.record(
            r, f.up.ty, f.up.addr, 5120, f.up.rb, 17_408, s.mixed, s.ffn[1],
        );
        r.barrier();
        k.moe.swiglu(r, s.ffn[0], s.ffn[1], s.ffn[2], 17_408);
        r.barrier();
        k.mv.record(
            r,
            f.down.ty,
            f.down.addr,
            17_408,
            f.down.rb,
            5120,
            s.ffn[2],
            s.out,
        );
    }

    /// [`Decoder::draft`] for the sidecar: the same contract as the qwen4exp one (see
    /// [`super::mtp`]) — brings the sidecar cache up to `pos` (the catch-up cells of the last
    /// window's accepted columns, then `tok`'s own) and chains `depth` greedy drafts.
    pub fn draft(
        &mut self,
        tok: u32,
        pos: u32,
        depth: usize,
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        if self.mtp35.is_some() {
            return self.draft35(tok, pos, depth);
        }
        self.draft_q4(tok, pos, depth)
    }

    fn draft35(
        &mut self,
        tok: u32,
        pos: u32,
        depth: usize,
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        assert!(depth <= MAX_DRAFT, "at most {MAX_DRAFT} drafts");
        assert!(
            pos as usize + depth.max(1) <= self.ctx as usize,
            "drafts beyond the context"
        );
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.tier_before(tier::MTP, pos, depth.max(1) as u32)?;
        let st = self.step.addr;
        // (first hidden row, catch-up columns 1..=n_catch of the last window)
        let (mut h0, n_catch) = match self.h_src {
            HSrc::Zero => {
                assert_eq!((pos, self.mtp_pos), (0, 0), "empty sequence");
                (st + STEP_MTP_H, 0)
            }
            HSrc::Plain { next } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (next, next),
                    "sidecar cache behind the sequence"
                );
                (self.res_final, 0)
            }
            HSrc::Win { pos0, n, last } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (pos0 + n, pos0 + 1),
                    "sidecar cache behind the window"
                );
                (self.win_last.1 + last as u64 * 8192 * 4, n - 1)
            }
            HSrc::Chunk { next } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (next, next),
                    "sidecar cache behind the chunk"
                );
                (self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4, 0)
            }
            HSrc::Lost => panic!("no hidden row: the last window was not accepted"),
        };
        let key = (h0, n_catch, depth as u32);
        if !self.cmd_draft.contains_key(&key) {
            let mut r: Recorder<'g> = if self.span && !self.timed {
                self.gpu.record_span()?
            } else {
                self.gpu.record(self.timed)?
            };
            let slot = |i: u64| st + STEP_MTP_POS + 16 * i;
            let hnorm = h_norm_mode();
            if hnorm >= 1 {
                // mode ≥ 1: the trunk-side h rows (the catch-up columns, then the draft's h0) go
                // through the trunk's output_norm into the sidecar's h_norm scratch — llama.cpp
                // feeds the sidecar the post-norm t_h_nextn, not the raw residual.
                let hn = self.mtp35.as_ref().expect("no sidecar").h_norm;
                for c in 0..n_catch as u64 {
                    self.k.plain.record_norm(
                        &mut r,
                        self.win_last.1 + c * 8192 * 4,
                        self.out_norm,
                        hn,
                        self.eps,
                    );
                    r.barrier();
                    self.record_mtp35_step(
                        &mut r,
                        st + STEP_WIN_TOK + 4 * (c + 1),
                        slot(c),
                        hn,
                        Step35::Cell,
                    );
                }
                self.k
                    .plain
                    .record_norm(&mut r, h0, self.out_norm, hn, self.eps);
                r.barrier();
                h0 = hn;
            } else {
                for k in 1..=n_catch as u64 {
                    self.record_mtp35_step(
                        &mut r,
                        st + STEP_WIN_TOK + 4 * k,
                        slot(k - 1),
                        self.win_last.1 + (k - 1) * 8192 * 4,
                        Step35::Cell,
                    );
                }
            }
            let (mut t, mut h) = (st + STEP_MTP_TOK, h0);
            for i in 0..depth.max(1) as u64 {
                let run = if depth == 0 {
                    Step35::Cell
                } else {
                    Step35::Draft(st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE)
                };
                self.record_mtp35_step(&mut r, t, slot(n_catch as u64 + i), h, run);
                t = st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE;
                // mode 2: the next step's h is this step's shared_head_norm output (s.mixed) —
                // the tensor llama.cpp reads back as h_nextn; modes 0/1 keep the raw post-FFN
                // residual (record_mtp35_step's return).
                h = if hnorm == 2 {
                    self.s.mixed
                } else {
                    self.s.m_res[0]
                };
            }
            r.barrier_host();
            self.cmd_draft.insert(key, r.finish()?);
        }
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        if self.h_src == HSrc::Zero {
            b[STEP_MTP_H as usize..][..8192 * 4].fill(0);
        }
        b[STEP_MTP_TOK as usize..][..4].copy_from_slice(&tok.to_le_bytes());
        let first = pos - n_catch;
        for i in 0..n_catch + depth.max(1) as u32 {
            let o = (STEP_MTP_POS + 16 * i as u64) as usize;
            b[o..o + 4].copy_from_slice(&(first + i).to_le_bytes());
        }
        let t = self.gpu.run(&self.cmd_draft[&key])?;
        self.mtp_pos = pos + 1;
        let outs: Vec<Pick> = (0..depth as u64)
            .map(|i| Pick::from_bytes(&b[(STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE) as usize..]))
            .collect();
        Ok((outs, t))
    }
}
