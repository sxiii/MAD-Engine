//! Gated delta-net layer of a chunk.

use super::*;

/// Debug copy of the QM3 bisection (`PF_GDN_STAGE`): `dst[t][i] = src[t][i]` for the first
/// `width` floats of each of `cols` columns.
#[repr(C)]
#[derive(Clone, Copy)]
struct DbgCopyArgs {
    src: u64,
    dst: u64,
    src_stride: u32,
    dst_stride: u32,
    width: u32,
    cols: u32,
    pad: u32,
}
unsafe impl Args for DbgCopyArgs {}
args!(NormPackArgs {
    o: u64,
    z: u64,
    gamma: u64,
    y16: u64,
    eps: f32,
    nr: u32
});

// D3 uses the tail of the shared family region after the live GDN buffers.
// Each 16-token block holds 16 pairs of K,Q and 32 sets of T,P and gates.
#[cfg(feature = "kernel-tuning")]
pub(super) const PREP_BYTES: u64 = 16 * 8192 + 32 * 1216;

#[cfg(feature = "kernel-tuning")]
pub(super) fn prep_kernels(gpu: &Gpu) -> Result<[Kernel; 2]> {
    Ok([
        gpu.kernel("xp_gdn_prep", kernels::XP_GDN_PREP, 32, &[0])?,
        gpu.kernel("xp_gdn_scan", kernels::XP_GDN_PREP, 32, &[1])?,
    ])
}

impl<'g> Decoder<'g> {
    /// GDN layer of a chunk: `mixed` → `out`; the state and the conv window advance by the `nr` real
    /// tokens (the first of the chunk's `n`).
    #[allow(clippy::too_many_arguments)] // the QM3 bisection adds the residual `res`
    pub(super) fn pf_gdn(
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
        // Debug: PF_GDN_STAGE = 0 projections | 1 conv | 2 delta | 3 gated norm — the stage's first
        // `width` floats per token are copied into `res` (the QM3 bisection, tests/q35_gdn.rs).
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
                &DbgCopyArgs {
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
        let (s, bytes) = gdn_s(a.fam, pf_max() as u64, a.wbig, pf.exp_split);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        let w_ba = a.wbig + pf.gemm.w_scratch(12288, 2048);
        let mixed = |role, ty, w, rb, rows, wt, c, cs| Prod {
            role,
            ty,
            w,
            k: 2048,
            rb,
            rows,
            wt,
            x16: a.mixed16,
            x16_lo: a.mixed16_lo,
            x32: a.mixed,
            xs: 2048,
            c,
            cs,
        };
        // The input projections: qwen4exp fuses qkv and the z gate into one 12288-row product; the
        // qwen35moe file keeps qkv, z, beta and alpha apart, but the kernels read the same fused
        // scratch layout either way (TODO QM3).
        let in_prods: Vec<Prod> = if w.q35 {
            let mut wb = Bump(a.wbig);
            let (wq, wz) = (
                wb.take(g.w_scratch(8192, 2048)),
                wb.take(g.w_scratch(4096, 2048)),
            );
            let (wba, wal) = (
                wb.take(g.w_scratch(32, 2048)),
                wb.take(g.w_scratch(32, 2048)),
            );
            vec![
                mixed(
                    "gemm_f16:q35_qkv",
                    w.qkvz_ty,
                    w.qkvz,
                    w.qkvz_rb,
                    8192,
                    wq,
                    s.qkvz,
                    12288,
                ),
                mixed(
                    "gemm_f16:q35_z",
                    w.qkvz_ty,
                    w.z,
                    w.z_rb,
                    4096,
                    wz,
                    s.qkvz + 8192 * 4,
                    12288,
                ),
                mixed(
                    "gemm_f16:q35_ba",
                    w.ba_ty,
                    w.ba,
                    w.ba_rb,
                    32,
                    wba,
                    s.ba,
                    128,
                ),
                mixed(
                    "gemm_f16:q35_alpha",
                    w.ba_ty,
                    w.alpha,
                    w.alpha_rb,
                    32,
                    wal,
                    s.ba + 32 * 4,
                    128,
                ),
            ]
        } else {
            vec![
                mixed(
                    "gemm_f16:qkvz",
                    w.qkvz_ty,
                    w.qkvz,
                    w.qkvz_rb,
                    12288,
                    a.wbig,
                    s.qkvz,
                    12288,
                ),
                mixed("gemm_f16:ba", w.ba_ty, w.ba, w.ba_rb, 64, w_ba, s.ba, 64),
            ]
        };
        let out = Prod {
            role: "gemm_f16:ssm_out",
            ty: w.out_ty,
            w: w.out,
            k: 4096,
            rb: w.out_rb,
            rows: 2048,
            wt: a.wbig,
            x16: s.y16,
            x16_lo: s.y16_lo,
            x32: s.y,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        r.phase("gdn_decode");
        self.pf_dec2(r, pf, &in_prods[0], n);
        for p in &in_prods[1..] {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        r.phase("gdn_projection");
        self.pf_mul2(r, pf, &in_prods[0], n);
        // qwen35moe splits beta/alpha into two 32-row products sharing one 128-float ba slot: the
        // GEMM writes pad(32) = 64 rows each, so beta's zero padding occupies the rows alpha then
        // overwrites — beta must finish before alpha starts (qwen4exp's fused ba is one product).
        if w.q35 {
            self.pf_mul(r, pf, &in_prods[1], n); // z
            self.pf_mul(r, pf, &in_prods[2], n); // beta
            r.barrier();
            self.pf_mul(r, pf, &in_prods[3], n); // alpha
        } else {
            for p in &in_prods[1..] {
                self.pf_mul(r, pf, p, n);
            }
        }
        r.barrier();
        if stage == 0 {
            dbg(r, s.qkvz, 12288, 8192, 0); // the q | k | v projections
        }
        if stage == 4 {
            dbg(r, s.ba, if w.q35 { 128 } else { 64 }, 64, 0); // the beta | alpha projections
        }
        if stage == 5 {
            dbg(r, s.qkvz + 8192 * 4, 12288, 4096, 0); // the z gate projections
        }
        r.phase("gdn_conv");
        let win = GdnState::win(state);
        let conv = ConvArgs {
            qkv: s.qkvz,
            w: w.conv,
            win,
            outv: s.qkv,
            eps: self.eps,
            stride: 12288,
        };
        #[cfg(feature = "disk-validation")]
        record_conv(pf.xtx.is_some());
        if let Some(xtx) = &pf.xtx {
            let (k, tile) = (&xtx.conv, 4);
            // The projections have completed. Read their native layout and
            // reuse BA only after all of its writers are finished. The
            // following barrier publishes both QKV and the new gates.
            args!(ConvTile {
                conv: ConvArgs,
                ba: u64,
                dt_bias: u64,
                a: u64
            });
            assert!(n.is_multiple_of(tile));
            r.dispatch(
                k,
                [64, n / tile, 1],
                &ConvTile {
                    conv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                },
            );
        } else {
            r.dispatch(&pf.conv, [64, n, 1], &conv);
        }
        // Both convolution paths need the output projection weights before pf_mul.
        r.phase("gdn_decode");
        self.pf_dec(r, pf, &out);
        r.barrier();
        if stage == 1 {
            dbg(r, s.qkv, 8192, 8192, 0); // the conv output (normed q | k | v)
        }
        // the conv window becomes the raw projections of the last three tokens of [window | chunk]
        // (oldest first; a row that stays in the window moves down before its place is written)
        r.phase("gdn_conv");
        let st = &self.states.buffer;
        for i in 0..3u64 {
            let dst = win + i * 8192 * 4 - st.addr;
            match (i + nr as u64).checked_sub(3) {
                Some(t) => r.copy(
                    self.family_owner(pf),
                    s.qkvz + t * 12288 * 4 - self.family_owner(pf).addr,
                    st,
                    dst,
                    8192 * 4,
                ),
                None => {
                    // the next copy writes the row this one reads: without a barrier the two can
                    // run out of order (chunks of 1 or 2 tokens diverged in 5 of 14 runs, 2026-12-06)
                    r.copy(st, dst + nr as u64 * 8192 * 4, st, dst, 8192 * 4);
                    r.barrier();
                }
            }
        }
        let ba_stride = if w.q35 { 128 } else { 64 }; // q35 packs beta | alpha in a 128-float slot
        r.phase("gdn_scan");
        let sequential = |r: &mut Recorder<'g>| {
            r.dispatch(
                &pf.delta.0,
                [pf.delta.1, 32, 1],
                &DeltaArgs {
                    s: state,
                    qkv: s.qkv,
                    ba: s.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o,
                    n: nr,
                    ba_stride,
                    n_all: n,
                    pad: 0,
                },
            );
        };
        #[cfg(feature = "kernel-tuning")]
        if let Some([prep, scan]) = &pf.delta_prep {
            let args = PrepDeltaArgs {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                scr: a.fam + bytes,
                n: nr,
                ba_stride,
                n_all: n,
                pad: 0,
            };
            r.dispatch(prep, [32, n / 16, 1], &args);
            r.barrier();
            r.dispatch(scan, [8, 32, 1], &args);
        } else {
            sequential(r);
        }
        #[cfg(not(feature = "kernel-tuning"))]
        sequential(r);
        r.barrier();
        if stage == 2 {
            dbg(r, s.o, 4096, 4096, 0); // the delta rule output
            r.barrier(); // isolate the copy from the in-place gnorm that follows
        }
        // pack16 supplies zeroes beyond the last real row. Exact mat-vecs
        // bypass packing and read all four columns of their final batch.
        r.phase("gdn_norm");
        // The sequential scan no longer reads qkv here. The original pack
        // destination aliases qkv, never o or z. Exact mat-vecs require y32.
        if let Some(xtx) = &pf.xtx {
            let kernel = &xtx.norm;
            assert!(!pf.exact && !g.split && n == gemm::pad(nr));
            r.dispatch(
                kernel,
                [32, n, 1],
                &NormPackArgs {
                    o: s.o,
                    z: s.qkvz + 8192 * 4,
                    gamma: w.norm,
                    y16: s.y16,
                    eps: self.eps,
                    nr,
                },
            );
            r.barrier();
            r.phase("gdn_projection");
            self.pf_mul(r, pf, &out, n);
            return;
        }
        let rows = if pf.exact { n } else { nr };
        r.dispatch(
            if w.q35 {
                &self.k.gdn.norm_silu
            } else {
                &self.k.gdn.norm
            },
            [32, rows, 1],
            &GnormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 12288,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
                os: 4096,
            },
        );
        r.barrier();
        if stage == 2 {
            dbg(r, s.y, 4096, 4096, 4096); // the gated norm output, beside the delta output
        }
        if stage == 3 {
            dbg(r, s.y, 4096, 4096, 0); // the silu(z) gated norm output
        }
        g.record_pack(r, s.y, 4096, 4096, rows, s.y16, s.y16_lo);
        r.barrier();
        r.phase("gdn_projection");
        self.pf_mul(r, pf, &out, n);
        if let Some(l) = &w.out_lora {
            self.k
                .gdn
                .lora
                .dense_mat(r, l, s.y, a.out, 4096, 2048, n, 4096, 2048);
        }
    }
}

#[cfg(all(test, feature = "kernel-tuning"))]
#[test]
fn prep_fits_serving_scratch() {
    // At 2048 tokens the output fits beside the projection weights. At 4096
    // it moves into the family region, so check both sides of the transition.
    for t in [64, 1024, 2048, 4096] {
        let (_, used) = gdn_s(0, t, 0, false);
        let (_, moe) = moe_s(0, t, 0, false);
        assert!(used + t / 16 * PREP_BYTES <= moe, "{t} tokens");
    }
}

#[cfg(feature = "disk-validation")]
thread_local! {
    static CONV_DISPATCHES: std::cell::Cell<(u64,u64)> = const {std::cell::Cell::new((0,0))};
}

#[cfg(feature = "disk-validation")]
fn record_conv(fused: bool) {
    let (generic, xtx) = CONV_DISPATCHES.get();
    CONV_DISPATCHES.set((generic + u64::from(!fused), xtx + u64::from(fused)));
}

#[cfg(feature = "disk-validation")]
impl Decoder<'_> {
    /// Actual GDN convolution recordings since the previous probe on this worker.
    pub fn take_prefill_dispatches(&self) -> (u64, u64) {
        CONV_DISPATCHES.replace((0, 0))
    }
}
