//! GDN kernels and their recording (step, window).

use super::*;

/// One sequence's share of a verify window (TODO MA1, [`GdnKernels::record_window_seqs`]): its state
/// block and commit store, its step header (word 2 = columns of its previous window to commit) and its
/// columns `c0 .. c0 + cols` of the window scratch.
#[derive(Clone, Copy)]
pub struct GdnSeq<'a> {
    pub state: u64,
    pub store: &'a GdnStore,
    pub step: u64,
    pub c0: u32,
    pub cols: u32,
}

mod conv;
#[cfg(feature = "kernel-tuning")]
mod grid;
mod win;
mod win35;
#[cfg(feature = "kernel-tuning")]
use grid::Grid;

pub struct GdnKernels {
    pub(crate) conv: Kernel,
    pub(crate) delta: Kernel,
    pub(crate) norm: Kernel,
    pub(crate) norm_silu: Kernel,
    pub(crate) conv_win: Kernel,
    pub(crate) delta_win: Kernel,
    /// The `qwen35` dense verify-window kernels (TODO AR3): conv + delta + store copy at 10240
    /// channels / 48 heads / rank 48.
    pub(crate) conv_win35: Kernel,
    pub(crate) delta_win35: Kernel,
    pub(crate) store_win35: Kernel,
    /// The fused conv+beta/alpha kernel, one pipeline per column count (1..=4); empty unless
    /// `GDN_CONV_BA` is on (the GDN fusion set's piece 2, [`conv::fuse_ba`]).
    pub(crate) conv_ba: Vec<Kernel>,
    pub(crate) lora: crate::lora::LoraKernels,
    /// Rows per wave of the delta-window kernel: 4 for the baseline, 32 for the XTX two-row window.
    delta_groups: u32,
    #[cfg(feature = "kernel-tuning")]
    trials: Vec<(String, Kernel, Grid)>,
    #[cfg(feature = "kernel-tuning")]
    active: Option<usize>,
}

impl GdnKernels {
    pub fn new(gpu: &Gpu) -> Result<GdnKernels> {
        // the fusion set's piece 2: one pipeline per column count, only with the switch on
        let mut conv_ba = Vec::new();
        if crate::gdn::gdn_conv_ba() {
            for cols in 1..=4 {
                conv_ba.push(gpu.kernel("gdn_conv_ba", kernels::GDN_CONV_BA, 32, &[cols])?);
            }
        }
        // The layout and the wave reduction are unchanged. Keep tuning
        // builds on the original baseline and its explicit grid.
        let verify = !cfg!(feature = "kernel-tuning")
            && gpu.name.contains("RX 7900 XTX")
            && std::env::var("CRIMSON_GDN_WINDOW").as_deref() == Ok("1");
        let (name, code, delta_groups) = if verify {
            eprintln!("engine: XTX two-row GDN window enabled");
            ("xtx_gdn_verify", kernels::XTX_GDN_VERIFY, 32)
        } else {
            ("gdn_delta_win", kernels::GDN_DELTA_WIN, 4)
        };
        let stages = verify && std::env::var("CRIMSON_GDN_EDGES").as_deref() == Ok("1");
        let (conv, norm) = if stages {
            eprintln!("engine: XTX GDN window convolution and normalization enabled");
            (
                ("xtx_gdn_conv_win", kernels::XTX_GDN_CONV_WIN),
                ("xtx_gdn_norm", kernels::XTX_GDN_NORM),
            )
        } else {
            (
                ("gdn_conv_win", kernels::GDN_CONV_WIN),
                ("gdn_gnorm", kernels::GDN_GNORM),
            )
        };
        let kernels = GdnKernels {
            #[cfg(feature = "kernel-tuning")]
            trials: Vec::new(),
            #[cfg(feature = "kernel-tuning")]
            active: None,
            conv: gpu.kernel("gdn_conv", kernels::GDN_CONV, 32, &[])?,
            delta: gpu.kernel("gdn_delta", kernels::GDN_DELTA, 32, &[])?,
            norm: gpu.kernel(norm.0, norm.1, 32, &[])?,
            // the same with the `silu(z)` output gate of `qwen35moe` (TODO QM3): the spec list maps
            // constant ids in order, and `SILU` is declared with id 1, so id 0 has to be filled
            norm_silu: gpu.kernel("gdn_gnorm", kernels::GDN_GNORM, 32, &[0, 1])?,
            conv_win: gpu.kernel(conv.0, conv.1, 32, &[])?,
            delta_win: gpu.kernel(name, code, 32, &[])?,
            delta_groups,
            conv_win35: gpu.kernel("gdn_conv_win35", kernels::GDN_CONV_WIN35, 32, &[])?,
            delta_win35: gpu.kernel("gdn_delta_win35", kernels::GDN_DELTA_WIN35, 32, &[])?,
            store_win35: gpu.kernel("gdn_store_win35", kernels::GDN_STORE_WIN35, 32, &[])?,
            conv_ba,
            lora: crate::lora::LoraKernels::new(gpu)?,
        };
        #[cfg(feature = "kernel-tuning")]
        let kernels = {
            let mut k = kernels;
            if let Ok(name) = std::env::var("GDN_WIN") {
                k.select_delta(gpu, &name)?;
            }
            k
        };
        Ok(kernels)
    }

    /// Retain the pipelines for the entire sweep. Older recordings may still name them.
    #[cfg(feature = "kernel-tuning")]
    pub(crate) fn select_delta(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        self.active = if name == "base" {
            None
        } else if let Some(i) = self.trials.iter().position(|v| v.0 == name) {
            Some(i)
        } else {
            let (k, grid) = grid::build(gpu, name)?;
            self.trials.push((name.to_owned(), k, grid));
            Some(self.trials.len() - 1)
        };
        Ok(())
    }

    #[inline]
    fn window_delta(&self) -> (&Kernel, [u32; 3]) {
        #[cfg(feature = "kernel-tuning")]
        if let Some((_, kernel, Grid::Delta(groups))) = self.active.map(|i| &self.trials[i]) {
            return (kernel, [*groups, 32, 1]);
        }
        (&self.delta_win, [self.delta_groups, 32, 1])
    }

    #[inline]
    fn window_norm(&self) -> (&Kernel, u32) {
        #[cfg(feature = "kernel-tuning")]
        if let Some((_, kernel, Grid::Norm(groups))) = self.active.map(|i| &self.trials[i]) {
            return (kernel, *groups);
        }
        (&self.norm, 32)
    }

    /// Records one GDN layer for one token: reads `x` [2048], advances the state block at `state`,
    /// writes `out` [2048]. Ends with the `out` write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        x: u64,
        out: u64,
    ) {
        assert_eq!(state % 16, 0);
        // the per-path geometry: hidden width, conv channels, GDN inner, decay rank (TODO AR2)
        let (d, ch, inner, rank) = if w.q35d {
            (5120u64, 10_240u32, 6144u64, 48u32)
        } else {
            (2048u64, 8192u32, 4096u64, 32u32)
        };
        let heads = inner as u32 / 128;
        // the conv window stands behind the state block: 48 value heads on the dense path
        let geom = if w.q35d { GdnGeom::Q35D } else { GdnGeom::Q35 };
        if w.q35d {
            // separate tensors into the fused scratch layout: q | k | v | z, then beta | alpha
            mv.record(r, w.qkvz_ty, w.qkvz, 5120, w.qkvz_rb, 10_240, x, s.qkvz);
            mv.record(r, w.z_ty, w.z, 5120, w.z_rb, 6144, x, s.qkvz + 10_240 * 4);
            mv.record(r, w.ba_ty, w.ba, 5120, w.ba_rb, 48, x, s.ba);
            mv.record(r, w.ba_ty, w.alpha, 5120, w.alpha_rb, 48, x, s.ba + 48 * 4);
        } else if w.q35 {
            // separate tensors into the fused scratch layout: q | k | v | z, then beta | alpha
            mv.record(r, w.qkvz_ty, w.qkvz, 2048, w.qkvz_rb, 8192, x, s.qkvz);
            mv.record(r, w.z_ty, w.z, 2048, w.z_rb, 4096, x, s.qkvz + 8192 * 4);
            mv.record(r, w.ba_ty, w.ba, 2048, w.ba_rb, 32, x, s.ba);
            mv.record(r, w.ba_ty, w.alpha, 2048, w.alpha_rb, 32, x, s.ba + 32 * 4);
        } else {
            mv.record(r, w.qkvz_ty, w.qkvz, 2048, w.qkvz_rb, 12288, x, s.qkvz);
            mv.record(r, w.ba_ty, w.ba, 2048, w.ba_rb, 64, x, s.ba);
        }
        r.barrier();
        r.dispatch(
            &self.conv,
            [ch / 128, 1, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win: geom.win(state),
                out: s.qkv,
                eps,
                stride: ch,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.delta,
            [4, heads, 1],
            &DeltaArgs {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                rank,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            if w.q35 || w.q35d {
                &self.norm_silu
            } else {
                &self.norm
            },
            [heads, 1, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + u64::from(ch) * 4,
                gamma: w.norm,
                y: s.y,
                eps,
                zs: 0,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
                os: inner as u32,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, inner, w.out_rb, d as u32, s.y, out);
        if let Some(l) = &w.out_lora {
            self.lora.dense_mat(
                r,
                l,
                s.y,
                out,
                inner as u32,
                d as u32,
                1,
                inner as u32,
                d as u32,
            );
        }
    }

    /// Records only the lazy commit of one layer (TODO 6.4): the first `step word 2` columns of the last
    /// window go from `store` into the state block (conv window and S). No barrier is needed between the
    /// two dispatches or between layers (disjoint memory).
    #[allow(clippy::too_many_arguments)]
    pub fn record_commit(
        &self,
        r: &mut Recorder<'_>,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
    ) {
        if w.q35d {
            // TODO AR3: the dense path's lazy commit (10240 channels, rank 48, the store's conv
            // output at 10240 floats a row)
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
                    cols: 0,
                    stride: 16_384,
                    pad: 0,
                },
            );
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
                    cols: 0,
                    pad: 0,
                },
            );
            return;
        }
        r.dispatch(
            &self.conv_win,
            [64, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                store: store.raw,
                eps,
                cols: 0,
                stride: 12288,
                pad: 0,
            },
        );
        let (delta, grid) = self.window_delta();
        r.dispatch(
            delta,
            grid,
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
                cols: 0,
                pad: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        #[cfg(feature = "kernel-tuning")]
        for (_, k, _) in self.trials {
            gpu.destroy_kernel(k);
        }
        for k in self.conv_ba {
            gpu.destroy_kernel(k);
        }
        for k in [
            self.conv,
            self.delta,
            self.norm,
            self.norm_silu,
            self.conv_win,
            self.delta_win,
            self.conv_win35,
            self.delta_win35,
            self.store_win35,
        ] {
            gpu.destroy_kernel(k);
        }
        self.lora.destroy(gpu);
    }
}
