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

/// Bytes of the dense partial buffer `part` [16][nch][258] f32 at a context of `ctx` cells.
pub fn part_bytes(ctx: u32) -> u64 {
    16 * dense_chunks(ctx).0 as u64 * 258 * 4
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
    attn: [Kernel; 2],
}

impl Dense {
    pub fn new(gpu: &Gpu) -> Result<Dense> {
        Ok(Dense {
            prep: [
                gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0, 0, 0, 1])?,
                gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[1, 0, 0, 1])?,
            ],
            attn: [
                gpu.kernel("attn_dense", kernels::ATTN_DENSE, 32, &[0])?,
                gpu.kernel("attn_dense", kernels::ATTN_DENSE, 32, &[1])?,
            ],
        })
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
        let (nch, span) = dense_chunks(cache.ctx);
        let mut proj = |m: &crate::attn::Mat, rows: u32, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                2048,
                m.rb,
                rows,
                x,
                y,
                &Batch::cols(1, 2048, rows),
            );
        };
        proj(&w.q, 8192, s.qf);
        proj(&w.k, 512, s.kf);
        proj(&w.v, 512, s.vf);
        r.barrier();
        let rope_scale = rope_base.powf(-2.0 / 64.0);
        r.dispatch(
            &self.prep[cache.q8 as usize],
            [23, 1, 1],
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
            [nch, 2, 1],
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
            &ak.combine,
            [16, 1, 1],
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
            4096,
            w.out.rb,
            2048,
            s.o,
            out,
            &Batch::cols(1, 4096, 2048),
        );
        if let Some(l) = &w.out_lora {
            ak.lora.dense_mat(r, l, s.o, out, 4096, 2048, 1, 4096, 2048);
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
        ak: &AttnKernels,
        cache: &AttnCache,
        q: u64,
        qf: u64,
        part: u64,
        o: u64,
        cols: u32,
        step: u64,
    ) {
        assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
        let (nch, span) = dense_chunks_pf(cache.ctx);
        r.dispatch(
            &self.attn[cache.q8 as usize],
            [nch, 2 * cols, 1],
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
        ak.record_combine_n(r, part, qf, o, cols, nch);
    }
}

/// The `attn_combine` arguments (its struct is crate-private to [`crate::attn`]).
#[repr(C)]
#[derive(Clone, Copy)]
struct CombineArgs {
    part: u64,
    qf: u64,
    o: u64,
    nch: u32,
    pad: u32,
}
unsafe impl Args for CombineArgs {}
