//! Dense full-range attention of the `qwen35moe` path (TODO QM3): no indexer, no selection — every
//! cell up to the token's position is attended, split over [`dense_chunks`] workgroups whose partials
//! `attn_combine` merges with its own gate. One token at a time (the verify window is not built for
//! this architecture yet), untiered caches only.

use crate::attn::{AttnCache, AttnKernels, AttnScratch, AttnW, PrepArgs, STEP_POS};
use crate::matvec::{Batch, MatVec};
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

/// Cells per `attn_dense` workgroup tile group and their number for a context of `ctx` cells: at
/// most 256 partials per (column, head), which is all `attn_combine` holds in its shared memory.
pub fn dense_chunks(ctx: u32) -> (u32, u32) {
    let span = (ctx.div_ceil(256) as u64).div_ceil(64) * 64;
    let nch = (ctx as u64).div_ceil(span) as u32;
    debug_assert!(nch <= 256 && span * u64::from(nch) >= u64::from(ctx));
    (nch, span as u32)
}

/// Bytes of the dense partial buffer `part` [nheads][nch][258] f32 at a context of `ctx` cells:
/// 16 heads for `qwen35moe` / `qwen4exp`, 24 for the `qwen35` dense path (TODO AR2).
pub fn part_bytes_n(ctx: u32, nheads: u32) -> u64 {
    nheads as u64 * dense_chunks(ctx).0 as u64 * 258 * 4
}

/// Bytes of the dense partial buffer `part` [16][nch][258] f32 at a context of `ctx` cells.
pub fn part_bytes(ctx: u32) -> u64 {
    part_bytes_n(ctx, 16)
}

/// The [`dense_chunks`] split of a prefill round (TODO QM3): at most `N_CHUNKS_PF` partials per
/// (column, head), so the round's partials fit the prefill scratch's `part` region (sized for
/// [`crate::attn::N_CHUNKS`] chunks) at any context; the span stretches past 2048 cells above it.
pub fn dense_chunks_pf(ctx: u32) -> (u32, u32) {
    let nch = (ctx as u64).div_ceil(2048).min(N_CHUNKS_PF as u64) as u32;
    let span = (ctx as u64).div_ceil(nch as u64).div_ceil(64) * 64;
    let n = (ctx as u64).div_ceil(span) as u32;
    debug_assert!(n <= N_CHUNKS_PF && span * u64::from(n) >= u64::from(ctx));
    (n, span as u32)
}

/// Chunk count bound of [`dense_chunks_pf`]: the prefill `part` region holds `N_CHUNKS` columns'
/// worth of partials, so a round of `att_round` ≤ 64 columns never outgrows it.
pub const N_CHUNKS_PF: u32 = crate::attn::N_CHUNKS;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DenseArgs {
    pub(crate) step: u64,
    pub(crate) q: u64,
    pub(crate) kc: u64,
    pub(crate) vc: u64,
    pub(crate) part: u64,
    pub(crate) scale: f32,
    pub(crate) span: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for DenseArgs {}

/// The kernels of the dense path, built once per decoder.
pub struct Dense {
    /// `attn_prep` without the indexer key path (constant `NO_IDX`), `[F16 cache, Q8_0 cache]`.
    /// The prefill records it for a whole chunk's columns (grid y = column, TODO QM3).
    pub(crate) prep: [Kernel; 2],
    /// `attn_dense`, `[F16 cache, Q8_0 cache]`.
    pub(crate) attn: [Kernel; 2],
    /// `attn_combine` at the path's head count and strides (the `qwen35` dense path: 24 heads,
    /// qf 12288, o 6144; TODO AR2).
    pub(crate) combine: Kernel,
    /// The `qwen35` dense geometry (AREX-2, TODO AR2): 24 q / 4 kv heads, hidden 5120.
    pub(crate) q35d: bool,
}

impl Dense {
    pub fn new(gpu: &Gpu, q35d: bool) -> Result<Dense> {
        // the `qwen35` dense spec values, in the constant-id order of each kernel (see
        // kernels/attn_*.comp): NQ, NKV, QFS, QS, KVS for prep; NKV, NHH for attn_dense;
        // NQ, QFS, QS for combine. `spec` maps them to ids 0.. in order.
        let (prep_tail, attn_tail, comb_tail): (Vec<u32>, Vec<u32>, Vec<u32>) = if q35d {
            (
                vec![24, 4, 12_288, 6144, 1024, 32],
                vec![4, 24],
                vec![24, 12_288, 6144],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let spec =
            |base: &[u32], tail: &[u32]| base.iter().chain(tail).copied().collect::<Vec<u32>>();
        let prep = std::array::from_fn(|i| {
            gpu.kernel(
                "attn_prep",
                kernels::ATTN_PREP,
                32,
                &spec(&[i as u32, 0, 0, 1], &prep_tail),
            )
            .expect("attn_prep pipeline")
        });
        let attn = std::array::from_fn(|i| {
            gpu.kernel(
                "attn_dense",
                kernels::ATTN_DENSE,
                32,
                &spec(&[i as u32], &attn_tail),
            )
            .expect("attn_dense pipeline")
        });
        Ok(Dense {
            prep,
            attn,
            combine: gpu.kernel(
                "attn_combine",
                kernels::ATTN_COMBINE,
                32,
                &spec(&[], &comb_tail),
            )?,
            q35d,
        })
    }

    /// The path's widths: hidden, q / kv projection rows, kv head count, q head count.
    pub(crate) fn widths(&self) -> (u32, u32, u32, u32, u32) {
        if self.q35d {
            (5120, 12_288, 1024, 4, 24)
        } else {
            (2048, 8192, 512, 2, 16)
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in self.prep.into_iter().chain(self.attn) {
            gpu.destroy_kernel(k);
        }
    }

    /// Records one dense attention layer for the token whose position is word 0 of `step`: reads
    /// `x` [2048], appends to `cache`, writes `out` [2048]. Same contract as
    /// [`AttnKernels::record`]. `s.part` must hold [`part_bytes`] of the cache's context.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        ak: &AttnKernels,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
    ) {
        assert!(w.dense, "dense kernels on an indexer attention layer");
        assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
        let (d, qrows, kvrows, nkv, nq) = self.widths();
        let (nch, span) = dense_chunks(cache.ctx);
        let mut proj = |m: &crate::attn::Mat, rows: u32, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                d as u64,
                m.rb,
                rows,
                x,
                y,
                &Batch::cols(1, d, rows),
            );
        };
        proj(&w.q, qrows, s.qf);
        proj(&w.k, kvrows, s.kf);
        proj(&w.v, kvrows, s.vf);
        r.barrier();
        // the roped dims: 64 for `qwen4exp` / `qwen35moe`, 32 for AREX-2 (TODO AR2)
        let rope_scale = rope_base.powf(-2.0 / if self.q35d { 32.0 } else { 64.0 });
        r.dispatch(
            &self.prep[cache.q8 as usize],
            [nq + nkv, 1, 1],
            &PrepArgs {
                step: step + STEP_POS,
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
                eps,
                rope_scale,
                mpos: ak.mpos,
                // TODO R3: no tree scratch outside a decode window.
                tkv: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.attn[cache.q8 as usize],
            [nch, nkv, 1],
            &DenseArgs {
                step: step + STEP_POS,
                q: s.q,
                kc: cache.k(),
                vc: cache.v(),
                part: s.part,
                scale: 1.0 / 16.0,
                span,
                pad: 0,
            },
        );
        r.barrier();
        // the same merge as `attn_combine`, over the dense chunk count
        r.dispatch(
            &self.combine,
            [nq, 1, 1],
            &CombineArgs {
                part: s.part,
                qf: s.qf,
                o: s.o,
                nch,
                pad: 0,
            },
        );
        r.barrier();
        mv.record_batch(
            r,
            w.out.ty,
            w.out.addr,
            (nq * 256) as u64,
            w.out.rb,
            d,
            s.o,
            out,
            &Batch::cols(1, nq * 256, d),
        );
        if let Some(l) = &w.out_lora {
            ak.lora
                .dense_mat(r, l, s.o, out, nq * 256, d, 1, nq * 256, d);
        }
    }

    /// One prefill round of a chunk (TODO QM3): `cols` columns whose queries `q` [cols][4096] and
    /// cache cells up to their positions stand ready attend the whole untiered cache, and the gated
    /// merge writes `o` [cols][4096] (`qf` [cols][8192] feeds the gate). `step` word 0 is the
    /// position of column 0; `part` holds [`dense_chunks_pf`] partials per column. Ends with the
    /// `o` write after a barrier.
    #[allow(clippy::too_many_arguments)] // every arg is one buffer of the round
    pub fn record_round(
        &self,
        r: &mut Recorder<'_>,
        cache: &AttnCache,
        q: u64,
        qf: u64,
        part: u64,
        o: u64,
        cols: u32,
        step: u64,
    ) {
        assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
        let (_, _, _, nkv, nq) = self.widths();
        let (nch, span) = dense_chunks_pf(cache.ctx);
        r.dispatch(
            &self.attn[cache.q8 as usize],
            [nch, nkv * cols, 1],
            &DenseArgs {
                step,
                q,
                kc: cache.k(),
                vc: cache.v(),
                part,
                scale: 1.0 / 16.0,
                span,
                pad: 0,
            },
        );
        r.barrier();
        // the merge at the path's head count (the window form of `record`'s combine dispatch)
        r.dispatch(
            &self.combine,
            [nq, cols, 1],
            &CombineArgs {
                part,
                qf,
                o,
                nch,
                pad: 0,
            },
        );
    }
}

/// The `attn_combine` arguments (its struct is crate-private to [`crate::attn`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) part: u64,
    pub(crate) qf: u64,
    pub(crate) o: u64,
    pub(crate) nch: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for CombineArgs {}
