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

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseArgs {
    step: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    span: u32,
    pad: u32,
}
unsafe impl Args for DenseArgs {}

/// The kernels of the dense path, built once per decoder.
pub struct Dense {
    /// `attn_prep` without the indexer key path (constant `NO_IDX`), `[F16 cache, Q8_0 cache]`.
    prep: [Kernel; 2],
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
