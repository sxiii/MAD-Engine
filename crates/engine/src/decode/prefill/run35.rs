//! The `qwen35moe` prefill (TODO QM3): the chunked scheme of the Qwen4 trunk minus the
//! hyper-connection mixer, PLE, images and MTP — a plain norm / add around the GDN and the dense
//! attention mixers, both feeding the shared MoE machinery. The residual is the first 2048 columns
//! of the 8192-wide `res` region; the embedding fills its four streams like the step's, and only
//! the first is ever read again.

use super::*;

impl<'g> Decoder<'g> {
    /// Records the trunk for a chunk of `n` tokens, of which the first `nr` are real and the rest
    /// padding to a multiple of 64 (they are computed but leave nothing behind: only the real tokens
    /// write cache cells, state and conv windows, and nothing a real token reads depends on a later
    /// one). Returns the commands and the address of the residual `res` [n][8192].
    fn record_prefill35(&self, pf: &Prefill, n: u32, nr: u32) -> Result<(Commands<'g>, u64)> {
        let a = &pf.a;
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        // Debug: PF_LAYERS = number of trunk layers to run.
        let n_layers = std::env::var("PF_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(N_LAYER);
        // Debug: PF_UNTIL_GDN = stop after layer 0's mixer residual add (the QM3 bisection of
        // `gdn_chunk35`: the GDN mixer alone against a CPU reference).
        let until_gdn = std::env::var("PF_UNTIL_GDN").is_ok_and(|v| v == "1");
        // Debug: PF_GDN_STAGE = 0..3 stops before the residual add and leaves the stage's buffer
        // (copied by `pf_gdn` into `res`) as the chunk's residual.
        let dbg_stage = std::env::var("PF_GDN_STAGE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        // PF_MIX_BREAK = li stops after layer li's mixer add: the residual then stands before that
        // layer's MoE, splitting a divergence into mixer vs routing/experts (QM3 bisection).
        let mix_break = std::env::var("PF_MIX_BREAK")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        let res = a.res;
        self.k
            .ple
            .record_embed_cols(&mut r, &self.ple, pf.pstep.addr, res, n);
        r.barrier();
        for (li, l) in self.layers.iter().take(n_layers).enumerate() {
            // norm → f16 tiles → mixer → residual add, then the post norm → MoE → add
            self.k
                .plain
                .record_norm_cols(&mut r, res, l.norm, a.mixed, 8192, 2048, self.eps, n);
            r.barrier();
            pf.gemm
                .record_pack(&mut r, a.mixed, 2048, 2048, n, a.mixed16, a.mixed16_lo);
            r.barrier();
            match &l.mixer {
                Mixer::Gdn(w, st) => self.pf_gdn(&mut r, pf, w, *st, n, nr, res),
                Mixer::Attn(w, c) => self.pf_attn35(&mut r, pf, w, c, n, nr),
            }
            if dbg_stage >= 0 {
                break; // PF_GDN_STAGE: the residual is the stage copy, nothing is added
            }
            r.barrier();
            self.k
                .plain
                .record_add_cols(&mut r, res, a.out, res, 8192, 2048, 8192, n);
            r.barrier();
            if mix_break >= 0 && li as i32 == mix_break {
                break;
            }
            if until_gdn && li == 0 {
                break;
            }
            self.k
                .plain
                .record_norm_cols(&mut r, res, l.post, a.mixed, 8192, 2048, self.eps, n);
            r.barrier();
            pf.gemm
                .record_pack(&mut r, a.mixed, 2048, 2048, n, a.mixed16, a.mixed16_lo);
            r.barrier();
            self.pf_moe(&mut r, pf, &l.moe, n, nr);
            r.barrier();
            self.k
                .plain
                .record_add_cols(&mut r, res, a.out, res, 8192, 2048, 8192, n);
            r.barrier();
        }
        r.barrier_host();
        Ok((r.finish()?, res))
    }

    /// [`Decoder::prefill`] of a `qwen35moe` file: the prompt tokens `toks` (1 ..= [`pf_max`]) at
    /// positions `pos ..` in one chunk; nothing is sampled. The chunk runs padded to a multiple of
    /// 64 tokens (the padding leaves no trace). `ples` must have the usual length but is ignored
    /// (the architecture has no PLE); MTP and image cells are refused. Afterwards the sequence state
    /// (attention caches, GDN states, conv windows) stands after the last token, as after that many
    /// quiet steps, up to the f16 GEMM noise.
    pub(super) fn prefill35(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        images: &[(usize, &[f32])],
    ) -> Result<Option<gpu::Timings>> {
        assert!(!mtp, "qwen35moe: no MTP block (TODO QM4)");
        assert!(
            images.is_empty(),
            "qwen35moe: no image cells yet (TODO QM4)"
        );
        let nr = toks.len() as u32;
        assert!((1..=pf_max()).contains(&nr), "chunk of {nr} tokens");
        let n = nr.next_multiple_of(64);
        assert!(
            pos as u64 + n as u64 <= self.ctx as u64,
            "chunk beyond the context"
        );
        assert_eq!(ples.len(), toks.len() * 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, n)?;
        let mut pf = match self.pf.take() {
            Some(p) => p,
            None => Box::new(Prefill::new(
                self.gpu,
                self.ctx,
                self.kv_hot().unwrap_or(0),
            )?),
        };
        assert!(!pf.exact, "qwen35moe: PF_EXACT is not wired for this arch");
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
            // Qwen4 chunk layout so a window can follow)
            for rb in 0..n.div_ceil(att_round()) {
                let o = (PS_ROUND + 16 * rb as u64) as usize;
                b[o..o + 4].copy_from_slice(&(pos + rb * att_round()).to_le_bytes());
            }
        }
        let rec = self.record_prefill35(&pf, n, nr);
        let run = rec.and_then(|(cmd, res)| Ok((self.gpu.run(&cmd)?, res)));
        self.pf = Some(pf);
        let (t, res) = run?;
        self.pf_last = (nr, res);
        self.h_src = HSrc::Lost;
        Ok(t)
    }
}
