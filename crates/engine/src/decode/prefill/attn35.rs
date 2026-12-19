//! The dense attention layer of a chunk on the `qwen35moe` path (TODO QM3): no indexer, no selection,
//! no tiering — [`Dense::record_round`] lets every column attend the whole cache up to its own
//! position, in rounds of [`att_round`] columns sharing one `part` region.

use super::*;

impl<'g> Decoder<'g> {
    /// Attention layer of a chunk: `mixed` → `out`; the K/V cells of the chunk's `nr` real tokens are
    /// appended first (every column's prep reads only cells up to its own position), then the rounds
    /// attend. `w` must be a dense ([`AttnW::dense`]) layer of an untiered cache.
    pub(super) fn pf_attn35(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &AttnW,
        cache: &AttnCache,
        n: u32,
        nr: u32,
    ) {
        assert!(w.dense, "pf_attn35 on an indexer attention layer");
        assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
        let a = &pf.a;
        let (s, bytes) = attn_s(a.fam, pf_max() as u64, self.ctx);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        // the three input projections, decoded back to back
        let mut wb = Bump(a.wbig);
        let mats = [
            (&w.q, 8192u32, s.qf, "gemm_f16:q35_attn_q"),
            (&w.k, 512, s.kf, "gemm_f16:q35_attn_k"),
            (&w.v, 512, s.vf, "gemm_f16:q35_attn_v"),
        ];
        let wa: Vec<u64> = mats
            .iter()
            .map(|m| wb.take(pf.gemm.w_scratch(m.1, 2048)))
            .collect();
        let prods: Vec<Prod> = mats
            .iter()
            .zip(&wa)
            .map(|(m, &d)| Prod {
                role: m.3,
                ty: m.0.ty,
                w: m.0.addr,
                k: 2048,
                rb: m.0.rb,
                rows: m.1,
                wt: d,
                x16: a.mixed16,
                x16_lo: a.mixed16_lo,
                x32: a.mixed,
                xs: 2048,
                c: m.2,
                cs: m.1,
            })
            .collect();
        let out = Prod {
            role: "gemm_f16:q35_attn_out",
            ty: w.out.ty,
            w: w.out.addr,
            k: 4096,
            rb: w.out.rb,
            rows: 2048,
            wt: a.wbig,
            x16: s.o16,
            x16_lo: s.o16_lo,
            x32: s.o,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        for p in &prods {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        for p in &prods {
            self.pf_mul(r, pf, p, n);
        }
        r.barrier();
        // The input projections have consumed their weight scratch: the output projection decodes
        // into it while the prep runs.
        self.pf_dec(r, pf, &out);
        let rope_scale = self.rope_base.powf(-2.0 / 64.0);
        r.dispatch(
            &self.k.dense.prep[cache.q8 as usize],
            [23, nr, 1],
            &PrepArgs {
                step: pf.pstep.addr,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.iqf,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: cache.k(),
                vc: cache.v(),
                ring: cache.ring(),
                pooled: cache.pooled(),
                eps: self.eps,
                rope_scale,
                mpos: self.k.attn.mpos,
                // TODO R3: no tree scratch outside a decode window.
                tkv: 0,
            },
        );
        r.barrier();
        // the rounds: each one's partials stand in the shared `part` region ([`dense_chunks_pf`]
        // keeps them inside the `attn_s` allocation at any context), and its step pointer is the
        // round's PS_ROUND word — `attn_dense` reads the position of its column 0 from there
        for b in 0..nr.div_ceil(att_round()) {
            let c0 = (b * att_round()) as u64;
            let cols = att_round().min(nr - b * att_round());
            self.k.dense.record_round(
                r,
                &self.k.attn,
                cache,
                s.q + c0 * 4096 * 4,
                s.qf + c0 * 8192 * 4,
                s.part,
                s.o + c0 * 4096 * 4,
                cols,
                pf.pstep.addr + PS_ROUND + 16 * b as u64,
            );
        }
        r.barrier();
        g.record_pack(r, s.o, 4096, 4096, n, s.o16, s.o16_lo);
        r.barrier();
        self.pf_mul(r, pf, &out, n);
        if let Some(l) = &w.out_lora {
            self.k
                .attn
                .lora
                .dense_mat(r, l, s.o, a.out, 4096, 2048, n, 4096, 2048);
        }
    }
}
