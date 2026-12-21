//! The `qwen35` dense verify window (TODO AR3): [`super::window::Decoder::record_window`]'s
//! multi-column sequence at the dense geometry — the plain residual around the parameterized GDN
//! and dense attention, the dense SwiGLU FFN, the head and the sampler. Every kernel runs its
//! multi-column form with the plain step's own chunk splits, so each column is bit-identical to
//! decoding its token one by one. GDN states, conv windows are not advanced (the lazy commit,
//! [`super::commit::Decoder::flush`]); the attention caches are appended.

use super::debug::{SNAP_GDN, SNAP_GDN_SLOT, snap_gdn_slots};
use super::*;

impl<'g> Decoder<'g> {
    /// Records the window for `cols` columns (1..=4); `quiet` leaves out the head and sampler.
    /// Returns the commands and the window residual's address ([cols][8192], the first 5120 live).
    pub(super) fn record_window35(&self, cols: u32, quiet: bool) -> Result<(Commands<'g>, u64)> {
        let (k, s) = (&self.k, &self.ws);
        let step = self.step.addr;
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        let on = |f: &str| self.records(f);
        // Debug (bisecting against the plain step's snapshots): WIN35_STOP = li ends the window
        // after layer li's FFN add, WIN35_MIX_BREAK = li after layer li's mixer add.
        let stop = std::env::var("WIN35_STOP")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        let mix_break = std::env::var("WIN35_MIX_BREAK")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        // Debug (AR3 bisection): WIN35_EMBED ends the window right after the embedding.
        let embed_only = std::env::var("WIN35_EMBED").is_ok();
        let mut cur = 0usize;
        // Debug (TODO AR3 bisection): the GDN layers whose intermediates go to a SNAP_GDN slot.
        let gdn_slots = snap_gdn_slots();
        // the tokens of the columns: word 1 + c of the step the embed kernel is given
        k.ple
            .record_embed_cols(&mut r, &self.ple, step + STEP_WIN_TOK - 4, s.res[cur], cols);
        r.barrier();
        if embed_only {
            r.barrier_host();
            return Ok((r.finish()?, s.res[cur]));
        }
        for (il, l) in self.layers.iter().enumerate() {
            k.plain.record_norm_cols(
                &mut r, s.res[cur], l.norm, s.mixed, 8192, 5120, self.eps, cols,
            );
            r.barrier();
            match &l.mixer {
                Mixer::Gdn(w, st) if on("gdn") => k.gdn.record_window35(
                    &mut r,
                    &k.mv,
                    w,
                    &s.gdn,
                    self.eps,
                    *st,
                    self.gdn_stores[il].as_ref().unwrap(),
                    step,
                    s.mixed,
                    s.out,
                    cols,
                ),
                Mixer::Attn(w, c) if on("attn") => crate::densewin::record_window(
                    &k.dense,
                    &k.attn,
                    &mut r,
                    &k.mv,
                    w,
                    &s.attn,
                    c,
                    self.eps,
                    self.rope_base,
                    step,
                    s.mixed,
                    s.out,
                    cols,
                ),
                _ => {}
            }
            r.barrier();
            // Debug (TODO AR3 bisection): the GDN intermediates after the mixer (the window's
            // copies — compared against the step's SNAP_GDN slots).
            if let (Mixer::Gdn(..), Some(sn), Some(slot)) = (
                &l.mixer,
                &self.snap,
                gdn_slots.iter().position(|&x| x == il),
            ) {
                let (g, o) = (&s.gdn, SNAP_GDN + slot as u64 * SNAP_GDN_SLOT);
                let wb = self.wscratch.buffer.addr;
                r.copy(&self.wscratch.buffer, g.qkv - wb, sn, o, 10_240 * 4);
                r.copy(
                    &self.wscratch.buffer,
                    g.o - wb,
                    sn,
                    o + 10_240 * 4,
                    6_144 * 4,
                );
                r.copy(
                    &self.wscratch.buffer,
                    g.y - wb,
                    sn,
                    o + 16_384 * 4,
                    6_144 * 4,
                );
                r.copy(
                    &self.wscratch.buffer,
                    s.out - wb,
                    sn,
                    o + 22_528 * 4,
                    5_120 * 4,
                );
                r.barrier();
            }
            k.plain.record_add_cols(
                &mut r,
                s.res[cur],
                s.out,
                s.res[1 - cur],
                8192,
                5120,
                8192,
                cols,
            );
            r.barrier();
            cur = 1 - cur;
            if mix_break >= 0 && il as i32 == mix_break {
                r.barrier_host();
                return Ok((r.finish()?, s.res[cur]));
            }
            k.plain.record_norm_cols(
                &mut r, s.res[cur], l.post, s.mixed, 8192, 5120, self.eps, cols,
            );
            r.barrier();
            // the dense SwiGLU FFN: the products batch over the columns, the SwiGLU runs per column
            let f = &l.ffn;
            let bt = |y_col: u32| Batch::cols(cols, 5120, y_col);
            k.mv.record_batch(
                &mut r,
                f.gate.ty,
                f.gate.addr,
                5120,
                f.gate.rb,
                17_408,
                s.mixed,
                s.ffn[0],
                &bt(17_408),
            );
            k.mv.record_batch(
                &mut r,
                f.up.ty,
                f.up.addr,
                5120,
                f.up.rb,
                17_408,
                s.mixed,
                s.ffn[1],
                &bt(17_408),
            );
            r.barrier();
            for c in 0..cols as u64 {
                let o = c * 17_408 * 4;
                k.moe
                    .swiglu(&mut r, s.ffn[0] + o, s.ffn[1] + o, s.ffn[2] + o, 17_408);
            }
            r.barrier();
            k.mv.record_batch(
                &mut r,
                f.down.ty,
                f.down.addr,
                17_408,
                f.down.rb,
                5120,
                s.ffn[2],
                s.out,
                &Batch::cols(cols, 17_408, 5120),
            );
            r.barrier();
            k.plain.record_add_cols(
                &mut r,
                s.res[cur],
                s.out,
                s.res[1 - cur],
                8192,
                5120,
                8192,
                cols,
            );
            r.barrier();
            cur = 1 - cur;
            if stop >= 0 && il as i32 == stop {
                r.barrier_host();
                return Ok((r.finish()?, s.res[cur]));
            }
        }
        k.plain.record_norm_cols(
            &mut r,
            s.res[cur],
            self.out_norm,
            s.mixed,
            8192,
            5120,
            self.eps,
            cols,
        );
        r.barrier();
        if quiet {
            r.barrier_host();
            return Ok((r.finish()?, s.res[cur]));
        }
        if on("head") {
            k.mv.record_batch(
                &mut r,
                self.head.ty,
                self.head.w,
                5120,
                self.head.rb,
                N_VOCAB,
                s.mixed,
                s.logits,
                &Batch::cols(cols, 5120, N_VOCAB),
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
}
