//! Verify-window recording for one `qwen35` dense GDN layer (TODO AR3): the `qwen35moe` scheme of
//! `win.rs` at the dense geometry — 5120 hidden, 10240 conv channels (q 2048 | k 2048 | v 6144),
//! GDN inner 6144, rank 48 — with the separate qkv / z / beta / alpha tensors and the sidecar
//! kernels ([`kernels::GDN_CONV_WIN35`], [`GDN_DELTA_WIN35`], [`kernels::GDN_STORE_WIN35`]). The
//! state block is not advanced by the window's columns: the kernels first commit the first
//! `step word 2` columns of the previous window from `store`, then run this window's columns on
//! top in registers. Each column is bit-identical to decoding the token one by one.

use super::*;

impl GdnKernels {
    /// Records one GDN layer for a verify window of `cols` columns (1..=4): `x` / `out` are
    /// [cols][5120], the scratch buffers hold `cols` copies back to back (the qkvz scratch 16384
    /// floats a column: q | k | v | z, the ba scratch 96: beta | alpha). One sequence only — the
    /// dense path serves a single sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window35(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        // the separate tensors into the fused scratch layout, every column at its stride
        let bt = |y_col: u32| Batch::cols(cols, 5120, y_col);
        mv.record_batch(
            r,
            w.qkvz_ty,
            w.qkvz,
            5120,
            w.qkvz_rb,
            10_240,
            x,
            s.qkvz,
            &bt(16_384),
        );
        r.relabel("gdn_qkvz");
        mv.record_batch(
            r,
            w.z_ty,
            w.z,
            5120,
            w.z_rb,
            6144,
            x,
            s.qkvz + 10_240 * 4,
            &bt(16_384),
        );
        mv.record_batch(r, w.ba_ty, w.ba, 5120, w.ba_rb, 48, x, s.ba, &bt(96));
        mv.record_batch(
            r,
            w.ba_ty,
            w.alpha,
            5120,
            w.alpha_rb,
            48,
            x,
            s.ba + 48 * 4,
            &bt(96),
        );
        r.relabel("gdn_ba");
        r.barrier();
        // conv + SiLU + L2 norm, with the previous window's lazy commit (chain-only)
        r.dispatch(
            &self.conv_win35,
            [80, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnGeom::Q35D.win(state),
                out: s.qkv,
                store: store.raw,
                eps,
                cols,
                stride: 16_384,
                pad: 0,
            },
        );
        r.barrier();
        // the delta rule: the commit's columns into the state, the window's in registers
        r.dispatch(
            &self.delta_win35,
            [4, 48, 1],
            &DeltaWinArgs {
                s: state,
                step,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                cols,
                pad: 0,
            },
        );
        r.barrier();
        // this window's delta inputs into the store for the next window's commit (the step's
        // gnorm store copy hardcodes the 8192 / 64 strides, so the dense path copies separately)
        r.dispatch(
            &self.store_win35,
            [80, cols, 1],
            &StoreWin35Args {
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
                cols,
                pad: 0,
            },
        );
        r.barrier();
        // the gated norm (silu(z) gate, 48 heads at 6144 floats a column); z at the qkvz column's
        // second half, no store copy here
        r.dispatch(
            &self.norm_silu,
            [48, cols, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 10_240 * 4,
                gamma: w.norm,
                y: s.y,
                eps,
                zs: 16_384,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
                os: 6144,
            },
        );
        r.barrier();
        mv.record_batch(
            r,
            w.out_ty,
            w.out,
            6144,
            w.out_rb,
            5120,
            s.y,
            out,
            &Batch::cols(cols, 6144, 5120),
        );
        r.relabel("gdn_out");
        if let Some(l) = &w.out_lora {
            self.lora
                .dense_mat(r, l, s.y, out, 6144, 5120, cols, 6144, 5120);
        }
    }
}
