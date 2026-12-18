//! The recorded decode step of the `qwen35moe` path (TODO QM3): embed → per layer
//! [norm → GDN or dense attention → residual add, norm → MoE → residual add] → output norm → LM
//! head → sampler. No hyper-connections, no PLE, no indexer selection, no MTP; the residual is the
//! first 2048 columns of the 8192-wide buffers, which stay 8192 wide. The verify window, prefill and
//! the drafts are not built for this architecture (their entry points refuse; the server runs
//! `Depth::Off` and quiet steps for prompts).

use super::*;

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
            eh_ty: GgmlType::F32,
            eh: 0,
            eh_rb: 0,
            enorm: 0,
            hnorm: 0,
            hc_attn: MixerW::absent(),
            hc_ffn: MixerW::absent(),
            attn: AttnW::absent(),
            moe: MoeW::absent(),
            head: MixerW::absent(),
            cache: AttnCache::plain(ctx, 0, false),
        }
    }

    pub(super) fn record35(&self, quiet: bool) -> Result<Recorded<'g>> {
        let (k, s) = (&self.k, &self.s);
        let step = self.step.addr;
        let base = self.scratch.buffer.addr;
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
        mark!("embed");
        // the embedding fills all four streams; only the first is ever read again
        k.ple.record_embed(&mut r, &self.ple, step, s.res[cur]);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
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
            mark!("residual");
            k.plain
                .record_add(&mut r, s.res[cur], s.out, s.res[1 - cur]);
            r.barrier();
            cur = 1 - cur;
            k.plain
                .record_norm(&mut r, s.res[cur], l.post, s.mixed, self.eps);
            r.barrier();
            mark!("MoE");
            let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
            k.moe.record_parts(
                &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed, shared,
            );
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
                2048,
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
