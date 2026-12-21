//! The recorded decode step of the `qwen35moe` path (TODO QM3): embed → per layer
//! [norm → GDN or dense attention → residual add, norm → MoE → residual add] → output norm → LM
//! head → sampler. No hyper-connections, no PLE, no indexer selection, no MTP; the residual is the
//! first 2048 columns of the 8192-wide buffers, which stay 8192 wide. The verify window, prefill and
//! the drafts are not built for this architecture (their entry points refuse; the server runs
//! `Depth::Off` and quiet steps for prompts).

use super::debug::{SNAP_GDN, SNAP_GDN_SLOT, snap_gdn_slots};
use super::*;

/// `DEC_LAYERS` (debug bisection, TODO AR2): the trunk layers [`Decoder::record35`] runs, `def`
/// when unset (the path's own layer count).
fn dec_layers(def: usize) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let env = *N.get_or_init(|| {
        std::env::var("DEC_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
    });
    // an explicit 0 (embed+head only) is honoured — the bisection loop starts there
    env.unwrap_or(def)
}

impl<'g> Decoder<'g> {
    /// An f32 vector weight by name (the `qwen35moe` norms), panicking on a miss or a shape error.
    pub(super) fn q35_vec(w: &crate::weights::DeviceWeights, name: &str, len: u64) -> u64 {
        let t = w.get(name).unwrap_or_else(|| panic!("{name}"));
        assert_eq!((t.ty, t.dims.clone()), (GgmlType::F32, vec![len]), "{name}");
        t.addr
    }

    /// The MTP block of a file without `blk.40`: zero addresses, [`Mtp::present`] false.
    pub(super) fn mtp_absent(ctx: u32) -> Mtp {
        Mtp {
            present: false,
            weights: None,
            cache: AttnCache::plain(ctx, 0, false),
        }
    }

    pub(super) fn record35(&self, quiet: bool) -> Result<Recorded<'g>> {
        let (k, s) = (&self.k, &self.s);
        let step = self.step.addr;
        let base = self.scratch.buffer.addr;
        // the hidden width: 5120 on the `qwen35` dense path (TODO AR2), 2048 on `qwen35moe`
        let d = if self.q35d { 5120 } else { 2048 };
        let mut sec: Vec<(&'static str, usize)> = Vec::new();
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        macro_rules! mark {
            ($name:expr) => {
                sec.push(($name, r.dispatches()))
            };
        }
        let on = |f: &str| !(quiet && (f == "head" || f == "sampler")) && self.records(f);
        let mut cur = 0usize;
        // Debug (TODO AR3 bisection): the GDN layers whose intermediates go to a SNAP_GDN slot.
        let gdn_slots = snap_gdn_slots();
        mark!("embed");
        // the embedding fills all four streams; only the first is ever read again
        k.ple.record_embed(&mut r, &self.ple, step, s.res[cur]);
        r.barrier();
        // Debug (`DEC_LAYERS`, TODO AR2): run only the first n trunk layers — the bisection of a
        // diverging step against `Q35DReference::logits_upto`.
        let n_layers = dec_layers(self.n_layer);
        for (il, l) in self.layers.iter().take(n_layers).enumerate() {
            mark!("norms");
            k.plain
                .record_norm(&mut r, s.res[cur], l.norm, s.mixed, self.eps);
            r.barrier();
            mark!(if is_attn(il) { "attention" } else { "GDN" });
            match &l.mixer {
                Mixer::Gdn(w, st) if on("gdn") => k
                    .gdn
                    .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                Mixer::Attn(w, c) if on("attn") => k.dense.record(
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
                ),
                _ => {}
            }
            r.barrier();
            // Debug (TODO AR3 bisection): the GDN intermediates after the mixer — the conv output,
            // the delta output, the gated norm and the mixer output, into the layer's SNAP_GDN slot.
            if let (Mixer::Gdn(..), Some(sn), Some(slot)) = (
                &l.mixer,
                &self.snap,
                gdn_slots.iter().position(|&x| x == il),
            ) {
                let (g, o) = (&s.gdn, SNAP_GDN + slot as u64 * SNAP_GDN_SLOT);
                r.copy(&self.scratch.buffer, g.qkv - base, sn, o, 10_240 * 4);
                r.copy(
                    &self.scratch.buffer,
                    g.o - base,
                    sn,
                    o + 10_240 * 4,
                    6_144 * 4,
                );
                r.copy(
                    &self.scratch.buffer,
                    g.y - base,
                    sn,
                    o + 16_384 * 4,
                    6_144 * 4,
                );
                r.copy(
                    &self.scratch.buffer,
                    s.out - base,
                    sn,
                    o + 22_528 * 4,
                    5_120 * 4,
                );
                r.barrier();
            }
            mark!("residual");
            k.plain
                .record_add(&mut r, s.res[cur], s.out, s.res[1 - cur]);
            r.barrier();
            cur = 1 - cur;
            // Debug (TODO AR3 bisection): the residual after the mixer add, into the SNAP_MIX
            // region — the window's WIN35_MIX_BREAK stop is compared against this.
            if let Some(sn) = &self.snap {
                r.copy(
                    &self.scratch.buffer,
                    s.res[cur] - base,
                    sn,
                    SNAP_MIX + il as u64 * 32768,
                    32768,
                );
                r.barrier();
            }
            k.plain
                .record_norm(&mut r, s.res[cur], l.post, s.mixed, self.eps);
            r.barrier();
            if self.q35d {
                // the dense SwiGLU FFN (TODO AR2): gate / up at 17408 rows, SwiGLU, down at 5120
                mark!("FFN");
                let f = &l.ffn;
                let (g, u, h) = (s.ffn[0], s.ffn[1], s.ffn[2]);
                k.mv.record(
                    &mut r,
                    f.gate.ty,
                    f.gate.addr,
                    5120,
                    f.gate.rb,
                    17_408,
                    s.mixed,
                    g,
                );
                k.mv.record(
                    &mut r, f.up.ty, f.up.addr, 5120, f.up.rb, 17_408, s.mixed, u,
                );
                r.barrier();
                k.moe.swiglu(&mut r, g, u, h, 17_408);
                r.barrier();
                k.mv.record(
                    &mut r,
                    f.down.ty,
                    f.down.addr,
                    17_408,
                    f.down.rb,
                    5120,
                    h,
                    s.out,
                );
                if let Some(lo) = &f.down_lora {
                    k.moe
                        .lora
                        .dense_mat(&mut r, lo, h, s.out, 17_408, 5120, 1, 17_408, 5120);
                }
            } else {
                mark!("MoE");
                let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                k.moe.record_parts(
                    &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed, shared,
                );
            }
            r.barrier();
            k.plain
                .record_add(&mut r, s.res[cur], s.out, s.res[1 - cur]);
            r.barrier();
            cur = 1 - cur;
            // Debug: the residual after layer `il` into snapshot slot `il` (the other 6144 columns
            // of the 8192-wide buffer stay stale; qwen35moe is plain, only the first 2048 mean).
            if let Some(sn) = &self.snap {
                r.copy(
                    &self.scratch.buffer,
                    s.res[cur] - base,
                    sn,
                    il as u64 * 32768,
                    32768,
                );
                r.barrier();
            }
        }
        mark!("head (norm + LM head)");
        k.plain
            .record_norm(&mut r, s.res[cur], self.out_norm, s.mixed, self.eps);
        r.barrier();
        if on("head") {
            k.mv.record(
                &mut r,
                self.head.ty,
                self.head.w,
                d as u64,
                self.head.rb,
                N_VOCAB,
                s.mixed,
                s.logits,
            );
        }
        r.barrier();
        mark!("sampler");
        if on("sampler") {
            k.smp.record(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_PARAMS,
                step + STEP_OUT,
                true,
            );
        }
        r.barrier_host();
        Ok((r.finish()?, sec, s.res[cur]))
    }
}
