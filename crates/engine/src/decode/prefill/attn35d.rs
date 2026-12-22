//! The dense attention layer of a chunk on the `qwen35` dense path (AREX-2, TODO AR2):
//! [`Decoder::pf_attn35`] at its geometry — the fused `q | gate` projection [5120 → 12288],
//! K / V at [5120 → 1024], the prep grid of 24 + 4 heads at the −2/32 rope scale, the rounds of
//! [`Dense::record_round`] and attn_output at [6144 → 5120]. The projections row-split.

use super::*;
use crate::attn::Mat;

impl<'g> Decoder<'g> {
    /// Attention layer of a chunk: `mixed` → `out`; the K/V cells of the chunk's `nr` real tokens
    /// are appended first (every column's prep reads only cells up to its own position), then the
    /// rounds attend. `w` must be a dense ([`AttnW::dense`]) layer of an untiered cache.
    #[allow(clippy::too_many_arguments)] // the PF_ATTN_STAGE bisection's `stop`
    pub(super) fn pf_attn35d(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &AttnW,
        cache: &AttnCache,
        n: u32,
        nr: u32,
        stop: i32,
    ) {
        assert!(w.dense, "pf_attn35d on an indexer attention layer");
        assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
        let a = &pf.a;
        let (s, bytes) = attn35d_s(a.fam, pf_max() as u64);
        assert!(bytes <= a.fam_bytes);
        let mixed = |m: &Mat, rows, c, cs, role| Prod {
            role,
            ty: m.ty,
            w: m.addr,
            k: 5120,
            rb: m.rb,
            rows,
            wt: a.wbig,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: a.mixed,
            xs: 5120,
            c,
            cs,
        };
        let prods = [
            mixed(&w.q, 12_288, s.qf, 12_288, "gemm_f16:q35d_attn_q"),
            mixed(&w.k, 1024, s.kf, 1024, "gemm_f16:q35d_attn_k"),
            mixed(&w.v, 1024, s.vf, 1024, "gemm_f16:q35d_attn_v"),
        ];
        for p in &prods {
            self.pf_prod_rowed(r, pf, p, n);
        }
        r.barrier();
        if stop == 0 {
            return; // PF_ATTN_STAGE 0: the projections ran, nothing else
        }
        let out = Prod {
            role: "gemm_f16:q35d_attn_out",
            ty: w.out.ty,
            w: w.out.addr,
            k: 6144,
            rb: w.out.rb,
            rows: 5120,
            wt: a.wbig,
            x16: s.o16,
            x16_lo: s.o16_lo,
            x32: s.o,
            xs: 6144,
            c: a.out,
            cs: 5120,
        };
        // AREX-2 ropes 32 of the 256 head dims (the sections [11, 11, 10, 0])
        let rope_scale = self.rope_base.powf(-2.0 / 32.0);
        r.dispatch(
            &self.k.dense.prep[cache.q8 as usize],
            [28, nr, 1], // 24 q + 4 kv heads; the kernel drops the rest (NO_IDX)
            &PrepArgs {
                step: pf.pstep.addr,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: 0,
                iqf: 0,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: 0,
                ikn: 0,
                q: s.q,
                iq: 0,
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
        if stop == 1 {
            return; // PF_ATTN_STAGE 1: prep wrote the K/V cells, the rounds did not run
        }
        // the rounds: each one's partials stand in the shared `part` region (24 heads at up to
        // N_CHUNKS_PF chunks per column, [`attn35d_s`] sizes it) and its step pointer is the
        // round's PS_ROUND word
        for b in 0..nr.div_ceil(att_round()) {
            let c0 = (b * att_round()) as u64;
            let cols = att_round().min(nr - b * att_round());
            self.k.dense.record_round(
                r,
                cache,
                s.q + c0 * 6144 * 4,
                s.qf + c0 * 12_288 * 4,
                s.part,
                s.o + c0 * 6144 * 4,
                cols,
                pf.pstep.addr + PS_ROUND + 16 * b as u64,
            );
        }
        r.barrier();
        if stop == 2 {
            return; // PF_ATTN_STAGE 2: the rounds ran, the pack and the out product did not
        }
        pf.gemm.record_pack(r, s.o, 6144, 6144, n, s.o16, s.o16_lo);
        r.barrier();
        if stop == 3 {
            return; // PF_ATTN_STAGE 3: the pack ran, the out product did not
        }
        self.pf_prod_rowed(r, pf, &out, n);
        if let Some(l) = &w.out_lora {
            self.k
                .attn
                .lora
                .dense_mat(r, l, s.o, a.out, 6144, 5120, n, 6144, 5120);
        }
    }
}
