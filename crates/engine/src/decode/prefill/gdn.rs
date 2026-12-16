//! Gated delta-net layer of a chunk.

use super::*;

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
    /// tokens (the first of the chunk's `n`). `nc`: MAD-FWSP layer-0 NaN checkpoints of the GDN
    /// pipeline (qkvz / conv / delta / state / out) into the prefill nanchk zone.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_gdn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &GdnW,
        state: u64,
        n: u32,
        nr: u32,
        nc: bool,
    ) {
        let a = &pf.a;
        let nc_scan = |r: &mut Recorder<'g>, addr: u64, len: u32, slot: u32, idx_word: u32| {
            if nc {
                r.dispatch(
                    &self.k.nan,
                    [len.div_ceil(256), 1, 1],
                    &crate::decode::window::NanArgs {
                        src: addr,
                        flags: self.step.addr + STEP_NANCHK,
                        n: len,
                        tag: slot,
                        slot,
                        idx_word,
                    },
                );
                r.barrier();
            }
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
        let qkvz = mixed(
            "gemm_f16:qkvz",
            w.qkvz_ty,
            w.qkvz,
            w.qkvz_rb,
            12288,
            a.wbig,
            s.qkvz,
            12288,
        );
        let ba = mixed("gemm_f16:ba", w.ba_ty, w.ba, w.ba_rb, 64, w_ba, s.ba, 64);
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
        self.pf_dec2(r, pf, &qkvz, n);
        self.pf_dec(r, pf, &ba);
        r.barrier();
        self.pf_mul2(r, pf, &qkvz, n);
        self.pf_mul(r, pf, &ba, n);
        r.barrier();
        nc_scan(r, s.qkvz, 12288 * n, 40, 104);
        nc_scan(r, s.ba, 64 * n, 47, 111);
        if nc {
            // MAD-FWSP: value dump zone in the step buffer (past the window's freeze at +8320):
            // ba rows 0..16, o/state/y/out/res token 5, res token 5 (run.rs).
            r.copy(
                &pf.buf,
                s.ba - pf.buf.addr,
                &self.step,
                STEP_NANCHK + 8448 - self.step.addr,
                16 * 64 * 4,
            );
        }
        let win = GdnState::win(state);
        r.dispatch(
            &pf.conv,
            [64, n, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win,
                outv: s.qkv,
                eps: self.eps,
                stride: 12288,
            },
        );
        self.pf_dec(r, pf, &out);
        r.barrier();
        nc_scan(r, s.qkv, 8192 * n, 41, 105);
        // the conv window becomes the raw projections of the last three tokens of [window | chunk]
        // (oldest first; a row that stays in the window moves down before its place is written)
        let st = &self.states.buffer;
        for i in 0..3u64 {
            let dst = win + i * 8192 * 4 - st.addr;
            match (i + nr as u64).checked_sub(3) {
                Some(t) => r.copy(
                    &pf.buf,
                    s.qkvz + t * 12288 * 4 - pf.buf.addr,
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
                    ba_stride: 64,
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
                ba_stride: 64,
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
        nc_scan(r, s.o, 4096 * n, 42, 106);
        nc_scan(r, state, 32 * 128 * 128, 43, 107);
        if nc {
            // token 5 (the first poisoned token per the idx scans): o/y head of the delta out,
            // and the state rows from the first bad index.
            r.copy(
                &pf.buf,
                s.o + 4096 * 5 * 4 - pf.buf.addr,
                &self.step,
                STEP_NANCHK + 9472 - self.step.addr,
                1024,
            );
            r.copy(
                &self.states.buffer,
                state - self.states.buffer.addr + 16384 * 4,
                &self.step,
                STEP_NANCHK + 10496 - self.step.addr,
                1024,
            );
        }
        // pack16 supplies zeroes beyond the last real row. Exact mat-vecs
        // bypass packing and read all four columns of their final batch.
        let rows = if pf.exact { n } else { nr };
        r.dispatch(
            &self.k.gdn.norm,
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
            },
        );
        r.barrier();
        g.record_pack(r, s.y, 4096, 4096, rows, s.y16, s.y16_lo);
        r.barrier();
        if nc {
            // y aliases o (the norm updates in place): this dump shows the norm OUTPUT.
            r.copy(
                &pf.buf,
                s.y + 4096 * 5 * 4 - pf.buf.addr,
                &self.step,
                STEP_NANCHK + 11520 - self.step.addr,
                1024,
            );
        }
        self.pf_mul(r, pf, &out, n);
        nc_scan(r, a.out, 2048 * n, 44, 108);
        if nc {
            r.copy(
                &pf.buf,
                a.out + 2048 * 5 * 4 - pf.buf.addr,
                &self.step,
                STEP_NANCHK + 12544 - self.step.addr,
                1024,
            );
        }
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
