//! The GDN layer of a chunk on the `qwen35` dense path (AREX-2, TODO AR2): the `qwen35moe` scheme
//! at its geometry — qkv [10240] and z [6144] projected from 5120, rank 48, the conv window and
//! the delta rule at 10240 / 6144 floats, `silu(z)` output gate, ssm_out at [6144 → 5120]. The
//! input and output products run row-split ([`Decoder::pf_prod_rowed`]); the debug stops
//! (`PF_GDN_STAGE`) copy a stage's first floats into the residual like `pf_gdn`'s.

use super::*;
use crate::gdn::GdnGeom;

/// Push constants of `pf_gdn_conv35.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Conv35Args {
    qkv: u64,
    w: u64,
    win: u64,
    outv: u64,
    eps: f32,
    stride: u32,
    wstride: u32,
    ostride: u32,
}
unsafe impl Args for Conv35Args {}

/// Push constants of `pf_gdn_delta35.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Delta35Args {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    rank: u32,
    qs: u32,
    os: u32,
    pad: u32,
}
unsafe impl Args for Delta35Args {}

/// The `qwen35` dense geometry constants of the chunked GDN (TODO AR2).
const CH35D: u32 = 10_240; // conv channels = q 2048 | k 2048 | v 6144
const Z35D: u32 = 6144; // the z gate's width = the delta output's
const RANK35D: u32 = 48;
const HEADS35D: u32 = 48; // value heads
const QKVZ35D: u32 = 16_384; // fused qkv | z floats per token

impl<'g> Decoder<'g> {
    /// GDN layer of a chunk: `mixed` → `out`; the state and the conv window advance by the `nr`
    /// real tokens. Mirrors [`Decoder::pf_gdn`] at the AREX-2 widths.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_gdn35d(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &GdnW,
        state: u64,
        n: u32,
        nr: u32,
        res: u64,
    ) {
        let a = &pf.a;
        // PF_GDN_STAGE = 0 projections | 1 conv | 2 delta | 3 gated norm (the QM3 bisection's
        // debug copy: the stage's first floats stand as the chunk's residual)
        let stage = std::env::var("PF_GDN_STAGE")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(-1);
        let dbg_k = (stage >= 0).then(|| {
            self.gpu
                .kernel("pf_dbg_copy", kernels::PF_DBG_COPY, 32, &[])
                .expect("pf_dbg_copy pipeline")
        });
        let dbg = |r: &mut Recorder<'g>, src: u64, ss: u32, width: u32, doff: u32| {
            r.dispatch(
                dbg_k.as_ref().unwrap(),
                [width.div_ceil(256), n, 1],
                &Dbg35Args {
                    src,
                    dst: res + u64::from(doff) * 4,
                    src_stride: ss,
                    dst_stride: 8192,
                    width,
                    cols: n,
                    pad: 0,
                },
            );
        };
        let (s, bytes) = gdn35d_s(a.fam, pf_max() as u64);
        assert!(bytes <= a.fam_bytes);
        let mixed = |role, ty, m, rb, rows, c, cs| Prod {
            role,
            ty,
            w: m,
            k: 5120,
            rb,
            rows,
            wt: a.wbig,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: a.mixed,
            xs: 5120,
            c,
            cs,
        };
        // the separate tensors into the fused scratch layout: qkv | z in the 16384-float token,
        // beta | alpha in the 128-float slot (the GEMM pads 48 rows to 64, so beta's zero padding
        // occupies the rows alpha then overwrites — beta must finish before alpha starts)
        let qkv = mixed(
            "gemm_f16:q35d_qkv",
            w.qkvz_ty,
            w.qkvz,
            w.qkvz_rb,
            CH35D,
            s.qkvz,
            QKVZ35D,
        );
        let z = mixed(
            "gemm_f16:q35d_z",
            w.z_ty,
            w.z,
            w.z_rb,
            Z35D,
            s.qkvz + u64::from(CH35D) * 4,
            QKVZ35D,
        );
        let ba = mixed("gemm_f16:q35d_ba", w.ba_ty, w.ba, w.ba_rb, 48, s.ba, 128);
        let alpha = mixed(
            "gemm_f16:q35d_alpha",
            w.ba_ty,
            w.alpha,
            w.alpha_rb,
            48,
            s.ba + u64::from(RANK35D) * 4,
            128,
        );
        self.pf_prod_rowed(r, pf, &qkv, n);
        self.pf_prod_rowed(r, pf, &z, n);
        self.pf_prod_rowed(r, pf, &ba, n);
        r.barrier();
        self.pf_prod_rowed(r, pf, &alpha, n);
        r.barrier();
        if stage == 0 {
            dbg(r, s.qkvz, QKVZ35D, CH35D, 0);
        }
        if stage == 4 {
            dbg(r, s.ba, 128, 96, 0);
        }
        if stage == 5 {
            dbg(r, s.qkvz + u64::from(CH35D) * 4, QKVZ35D, Z35D, 0);
        }
        let win = GdnGeom::Q35D.win(state);
        r.dispatch(
            &pf.conv,
            [CH35D / 128, n, 1],
            &Conv35Args {
                qkv: s.qkvz,
                w: w.conv,
                win,
                outv: s.qkv,
                eps: self.eps,
                // the projections stand in the fused qkv | z token: 16384 floats a token
                stride: QKVZ35D,
                wstride: CH35D,
                ostride: CH35D,
            },
        );
        let out = Prod {
            role: "gemm_f16:q35d_ssm_out",
            ty: w.out_ty,
            w: w.out,
            k: Z35D,
            rb: w.out_rb,
            rows: 5120,
            wt: a.wbig,
            x16: s.y16,
            x16_lo: s.y16_lo,
            x32: s.y,
            xs: Z35D,
            c: a.out,
            cs: 5120,
        };
        // the conv window becomes the raw projections of the last three tokens of [window | chunk]
        let st = &self.states.buffer;
        for i in 0..3u64 {
            let dst = win + i * u64::from(CH35D) * 4 - st.addr;
            match (i + nr as u64).checked_sub(3) {
                Some(t) => r.copy(
                    &pf.buf,
                    s.qkvz + t * u64::from(QKVZ35D) * 4 - pf.buf.addr,
                    st,
                    dst,
                    u64::from(CH35D) * 4,
                ),
                None => {
                    // the next copy writes the row this one reads: without a barrier the two can
                    // run out of order (the QM3 window-refill fix, carried over)
                    r.copy(
                        st,
                        dst + nr as u64 * u64::from(CH35D) * 4,
                        st,
                        dst,
                        u64::from(CH35D) * 4,
                    );
                    r.barrier();
                }
            }
        }
        r.dispatch(
            &pf.delta.0,
            [pf.delta.1, HEADS35D, 1],
            &Delta35Args {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                n: nr,
                ba_stride: 128,
                n_all: n,
                rank: RANK35D,
                qs: CH35D / 4,
                os: Z35D / 4,
                pad: 0,
            },
        );
        r.barrier();
        if stage == 2 {
            dbg(r, s.o, Z35D, Z35D, 0);
            r.barrier(); // isolate the copy from the in-place gnorm that follows
        }
        // pack16 supplies zeroes beyond the last real row; the exact mode is refused on this path
        r.dispatch(
            &self.k.gdn.norm_silu,
            [HEADS35D, nr, 1],
            &GnormArgs {
                o: s.o,
                z: s.qkvz + u64::from(CH35D) * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: QKVZ35D,
                os: Z35D,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        if stage == 2 {
            dbg(r, s.y, Z35D, Z35D, Z35D);
        }
        if stage == 3 {
            dbg(r, s.y, Z35D, Z35D, 0);
        }
        pf.gemm.record_pack(r, s.y, Z35D, Z35D, nr, s.y16, s.y16_lo);
        r.barrier();
        self.pf_prod_rowed(r, pf, &out, n);
        if let Some(l) = &w.out_lora {
            self.k
                .gdn
                .lora
                .dense_mat(r, l, s.y, a.out, Z35D, 5120, n, Z35D, 5120);
        }
    }
}

/// Debug copy args of `pf_dbg_copy.comp` (the layout of `prefill/gdn.rs`'s).
#[repr(C)]
#[derive(Clone, Copy)]
struct Dbg35Args {
    src: u64,
    dst: u64,
    src_stride: u32,
    dst_stride: u32,
    width: u32,
    cols: u32,
    pad: u32,
}
unsafe impl Args for Dbg35Args {}
