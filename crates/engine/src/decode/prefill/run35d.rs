//! The `qwen35` dense prefill (AREX-2, TODO AR2): the `qwen35moe` chunked scheme of `run35.rs` at
//! its geometry — 5120 live columns of the 8192-wide residual, the GDN and dense attention mixers
//! and the dense SwiGLU FFN in place of the MoE. No hyper-connections, no PLE, no indexer, no MTP,
//! no images; the residual is the first 5120 columns and only it is ever read again.

use super::*;

/// Live residual columns of the `qwen35` dense path.
const D35D: u32 = 5120;
/// Residual buffer width (the plain kernels and the snapshots keep 8192).
const RES35D: u32 = 8192;

impl<'g> Decoder<'g> {
    /// Records the trunk for a chunk of `n` tokens, of which the first `nr` are real and the rest
    /// padding to a multiple of 64 (they are computed but leave nothing behind: only the real
    /// tokens write cache cells, state and conv windows). Returns the commands and the address of
    /// the residual `res` [n][8192]. The bisection env stops mirror `record_prefill35`'s:
    /// `PF_LAYERS`, `PF_UNTIL_GDN`, `PF_GDN_STAGE` and `PF_MIX_BREAK` (here: stop before layer
    /// li's FFN).
    fn record_prefill35d(
        &self,
        pf: &Prefill,
        n: u32,
        nr: u32,
        mtp: bool,
    ) -> Result<(Commands<'g>, u64)> {
        let a = &pf.a;
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        // AREX-2 AR4: a long-prompt chunk under sustained WMMA load can wedge the command
        // processor inside one oversized command buffer on gfx1100 (debug rounds 16-18: the
        // hang dies at the tail of a 64-token chunk after 9 full ones; any partway submission
        // fixes it). Split the recording every PF_FLUSH_K dispatches — the engine-side
        // counterpart of MAD_SYNC_K, on by default for this path; PF_FLUSH_K=0 restores the
        // single-buffer shape, other values re-tune the boundary.
        let flush_every = std::env::var("PF_FLUSH_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(512);
        r.set_flush_every(flush_every);
        // Debug: PF_LAYERS = number of trunk layers to run (the path's own count when unset)
        let n_layers = std::env::var("PF_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(self.n_layer);
        // Debug: PF_UNTIL_GDN = stop after layer 0's mixer residual add
        let until_gdn = std::env::var("PF_UNTIL_GDN").is_ok_and(|v| v == "1");
        // Debug: PF_GDN_STAGE = 0..5 leaves a GDN stage's buffer as the chunk's residual
        let dbg_stage = std::env::var("PF_GDN_STAGE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        // PF_MIX_BREAK = li stops after layer li's mixer add: the residual then stands before that
        // layer's FFN, splitting a divergence into mixer vs FFN
        let mix_break = std::env::var("PF_MIX_BREAK")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        // PF_ATTN_STAGE = 0..3 stops an attention layer's mixer after that phase (projections /
        // prep / rounds / pack); PF_ATTN_LAYER = li limits the stop to layer li (the default stops
        // at the first attention layer). The attn-side counterpart of PF_GDN_STAGE for bisecting
        // the AR4 long-prompt hang.
        let attn_stage = std::env::var("PF_ATTN_STAGE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        let attn_layer = std::env::var("PF_ATTN_LAYER")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        let res = a.res;
        self.k
            .ple
            .record_embed_cols(&mut r, &self.ple, pf.pstep.addr, res, n);
        r.barrier();
        for (li, l) in self.layers.iter().take(n_layers).enumerate() {
            // norm → f16 tiles → mixer → residual add, then the post norm → FFN → add
            self.k
                .plain
                .record_norm_cols(&mut r, res, l.norm, a.mixed, RES35D, D35D, self.eps, n);
            r.barrier();
            pf.gemm
                .record_pack(&mut r, a.mixed, D35D, D35D, n, a.mixed16, a.mixed16_lo);
            r.barrier();
            let mut attn_stop = -1;
            match &l.mixer {
                Mixer::Gdn(w, st) => self.pf_gdn35d(&mut r, pf, w, *st, n, nr, res),
                Mixer::Attn(w, c) => {
                    if attn_stage >= 0 && (attn_layer < 0 || li as i32 == attn_layer) {
                        attn_stop = attn_stage;
                    }
                    self.pf_attn35d(&mut r, pf, w, c, n, nr, attn_stop);
                }
            }
            if dbg_stage >= 0 || attn_stop >= 0 {
                break; // PF_GDN_STAGE / PF_ATTN_STAGE: the mixer stopped mid-way, nothing is added
            }
            r.barrier();
            self.k
                .plain
                .record_add_cols(&mut r, res, a.out, res, RES35D, D35D, RES35D, n);
            r.barrier();
            if mix_break >= 0 && li as i32 == mix_break {
                break;
            }
            if until_gdn && li == 0 {
                break;
            }
            self.k
                .plain
                .record_norm_cols(&mut r, res, l.post, a.mixed, RES35D, D35D, self.eps, n);
            r.barrier();
            pf.gemm
                .record_pack(&mut r, a.mixed, D35D, D35D, n, a.mixed16, a.mixed16_lo);
            r.barrier();
            self.pf_ffn35d(&mut r, pf, &l.ffn, n);
            r.barrier();
            self.k
                .plain
                .record_add_cols(&mut r, res, a.out, res, RES35D, D35D, RES35D, n);
            r.barrier();
        }
        if mtp {
            // the sidecar cache cells of the chunk's tokens (TODO AR3)
            self.pf_mtp35d(&mut r, pf, nr, res);
        }
        r.barrier_host();
        Ok((r.finish()?, res))
    }

    /// [`Decoder::prefill`] of a `qwen35` dense file (AREX-2): the prompt tokens `toks`
    /// (1 ..= [`pf_max`]) at positions `pos ..` in one chunk; nothing is sampled. The chunk runs
    /// padded to a multiple of 64 tokens (the padding leaves no trace). `ples` must have the
    /// usual length (5120 floats a token) but is ignored (the architecture has no PLE); MTP and
    /// image cells are refused. Afterwards the sequence state (attention caches, GDN states, conv
    /// windows) stands after the last token, as after that many quiet steps, up to the f16 GEMM
    /// noise.
    pub(super) fn prefill35d(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        images: &[(usize, &[f32])],
    ) -> Result<Option<gpu::Timings>> {
        assert!(
            !mtp || self.mtp35.is_some(),
            "qwen35 dense: the prefill fill needs the MTP sidecar"
        );
        assert!(
            images.is_empty(),
            "qwen35 dense: no image cells yet (TODO AR2)"
        );
        let nr = toks.len() as u32;
        assert!((1..=pf_max()).contains(&nr), "chunk of {nr} tokens");
        let n = nr.next_multiple_of(64);
        assert!(
            pos as u64 + n as u64 <= self.ctx as u64,
            "chunk beyond the context"
        );
        assert_eq!(
            ples.len(),
            toks.len() * D35D as usize,
            "qwen35 dense: 5120 PLE slots a token (ignored)"
        );
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, n)?;
        let mut pf = match self.pf.take() {
            Some(p) => p,
            None => Box::new(Prefill::new35d(self.gpu, self.ctx)?),
        };
        assert!(
            !pf.exact,
            "qwen35 dense: PF_EXACT is not wired for this arch"
        );
        {
            // SAFETY: the GPU is idle between steps (run waits for completion).
            let b = unsafe { pf.pstep.bytes_mut() };
            b[0..4].copy_from_slice(&pos.to_le_bytes());
            // TODO R3: prefill is never the tree — the tree marker is off (as in `run`).
            let o = STEP_WIN_TREE as usize;
            b[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
            // padding: the last token again
            let last = *toks.last().unwrap();
            for i in 0..n as usize {
                let t = toks.get(i).copied().unwrap_or(last);
                b[4 + 4 * i..8 + 4 * i].copy_from_slice(&t.to_le_bytes());
            }
            // the per-round position words (nothing on this path reads them; kept level with the
            // qwen35moe chunk layout so a window can follow)
            for rb in 0..n.div_ceil(att_round()) {
                let o = (PS_ROUND + 16 * rb as u64) as usize;
                b[o..o + 4].copy_from_slice(&(pos + rb * att_round()).to_le_bytes());
            }
        }
        if mtp {
            // the positions `mtp_kv35` reads, one per chunk token (TODO AR3)
            let sc = self.mtp35.as_mut().unwrap();
            // SAFETY: the GPU is idle between submissions.
            let pb = unsafe { sc.pos35.bytes_mut() };
            for t in 0..nr as usize {
                pb[4 * t..4 * t + 4].copy_from_slice(&(pos + t as u32).to_le_bytes());
            }
        }
        let rec = self.record_prefill35d(&pf, n, nr, mtp);
        let run = rec.and_then(|(cmd, res)| Ok((self.gpu.run(&cmd)?, res)));
        self.pf = Some(pf);
        let (t, res) = run?;
        self.pf_last = (nr, res);
        if mtp {
            // the sidecar cache now holds the cells of positions `< pos + nr`
            self.mtp_pos = pos + nr;
            self.h_src = HSrc::Chunk { next: pos + nr };
        } else {
            self.h_src = HSrc::Lost;
        }
        Ok(t)
    }
}
