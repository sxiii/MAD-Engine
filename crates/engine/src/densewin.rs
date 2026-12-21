//! The `qwen35` dense verify window (TODO AR3): [`Dense::record_window`] kept in its own file so
//! `dense.rs` stays within the line limit.

use crate::attn::{AttnKernels, AttnScratch, AttnW, PrepArgs, STEP_POS};
use crate::dense::{CombineArgs, Dense, DenseArgs};
use crate::matvec::{Batch, MatVec};
use gpu::Recorder;

/// One verify window of `cols` columns at consecutive positions (`step` word 0 = the position of
/// column 0): the projections, prep and merge in their multi-column forms and `attn_dense` at the
/// decode chunk split ([`crate::dense::dense_chunks`], the plain step's own), so every column is
/// bit-identical to a plain step. `x` / `out` are [cols][5120]; `s.part` holds
/// [`crate::dense::part_bytes_n`] at `cache.ctx` for all columns.
#[allow(clippy::too_many_arguments)]
pub fn record_window(
    d: &Dense,
    ak: &AttnKernels,
    r: &mut Recorder<'_>,
    mv: &MatVec,
    w: &AttnW,
    s: &AttnScratch,
    cache: &crate::attn::AttnCache,
    eps: f32,
    rope_base: f32,
    step: u64,
    x: u64,
    out: u64,
    cols: u32,
) {
    assert!(d.q35d, "the window form is the dense path's");
    assert!((1..=4).contains(&cols), "1..=4 columns");
    assert_eq!(cache.spec_hot(), 0, "dense path: untiered cache");
    let (_, qrows, kvrows, nkv, nq) = d.widths();
    let (nch, span) = crate::dense::dense_chunks(cache.ctx);
    let bt = |y_col: u32| Batch::cols(cols, 5120, y_col);
    mv.record_batch(
        r,
        w.q.ty,
        w.q.addr,
        5120,
        w.q.rb,
        qrows,
        x,
        s.qf,
        &bt(12_288),
    );
    mv.record_batch(
        r,
        w.k.ty,
        w.k.addr,
        5120,
        w.k.rb,
        kvrows,
        x,
        s.kf,
        &bt(1024),
    );
    mv.record_batch(
        r,
        w.v.ty,
        w.v.addr,
        5120,
        w.v.rb,
        kvrows,
        x,
        s.vf,
        &bt(1024),
    );
    r.barrier();
    // norms + RoPE + KV append, grid y = column (pos = word 0 + column)
    let rope_scale = rope_base.powf(-2.0 / 32.0);
    r.dispatch(
        &d.prep[cache.q8 as usize],
        [nq + nkv, cols, 1],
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
            tkv: 0,
        },
    );
    r.barrier();
    // the decode chunk split: grid y = kv heads × columns, one dispatch for the window
    r.dispatch(
        &d.attn[cache.q8 as usize],
        [nch, nkv * cols, 1],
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
    r.dispatch(
        &d.combine,
        [nq, cols, 1],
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
        5120,
        s.o,
        out,
        &Batch::cols(cols, nq * 256, 5120),
    );
}
