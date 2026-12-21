//! The dense SwiGLU FFN of a chunk on the `qwen35` dense path (AREX-2, TODO AR2): in place of the
//! MoE block — gate / up [5120 → 17408] (IQ4_XS), `h = silu(g) · u`, down [17408 → 5120]. All
//! three products run row-split ([`Decoder::pf_prod_rowed`]); the SwiGLU updates `gate` in place
//! and the down product's packed input tiles stand over `up` once the SwiGLU has consumed it
//! ([`ffn35d_s`]).

use super::*;
use crate::attn::Mat;
use crate::q35::DffnW;

impl<'g> Decoder<'g> {
    /// FFN block of a chunk: `mixed` → `out`. Mirrors the decode step's FFN branch
    /// (`record35.rs`), at chunk width.
    pub(super) fn pf_ffn35d(&self, r: &mut Recorder<'g>, pf: &Prefill, f: &DffnW, n: u32) {
        let a = &pf.a;
        let (s, bytes) = ffn35d_s(a.fam, pf_max() as u64);
        assert!(bytes <= a.fam_bytes);
        let mixed = |role, m: &Mat, rows, c, cs| Prod {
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
        let gate = mixed("gemm_f16:q35d_ffn_gate", &f.gate, 17_408, s.g, 17_408);
        let up = mixed("gemm_f16:q35d_ffn_up", &f.up, 17_408, s.u, 17_408);
        self.pf_prod_rowed(r, pf, &gate, n);
        self.pf_prod_rowed(r, pf, &up, n);
        r.barrier();
        r.dispatch(
            &self.k.moe.swiglu,
            [n * 17_408 / 256, 1, 1],
            &SwigluArgs {
                g: s.g,
                u: s.u,
                h: s.h,
                n: n * 17_408,
                pad: 0,
            },
        );
        r.barrier();
        // the down product's input: the SwiGLU output packed to f16 tiles over the dead `up`
        pf.gemm
            .record_pack(r, s.h, 17_408, 17_408, n, s.h16, s.h16_lo);
        r.barrier();
        let down = Prod {
            role: "gemm_f16:q35d_ffn_down",
            ty: f.down.ty,
            w: f.down.addr,
            k: 17_408,
            rb: f.down.rb,
            rows: 5120,
            wt: a.wbig,
            x16: s.h16,
            x16_lo: s.h16_lo,
            x32: s.h,
            xs: 17_408,
            c: a.out,
            cs: 5120,
        };
        self.pf_prod_rowed(r, pf, &down, n);
        if let Some(l) = &f.down_lora {
            self.k
                .moe
                .lora
                .dense_mat(r, l, s.h, a.out, 17_408, 5120, n, 17_408, 5120);
        }
    }
}
