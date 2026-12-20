//! The indexer top-k recording: the tier dispatch, the sliced form and the named forms.

use super::*;

impl AttnKernels {
    /// [`AttnKernels::record_topk`] for the caches served: while shallow, or while no submission passes
    /// 131,072 cells (TODO DC5), `attn_topk` over score arrays `stride` apart (at most 32,768 blocks are
    /// visible then), the same selection as the sliced form.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_topk_tier(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        tkv: u64,
    ) {
        if !self.single_pass() {
            return self.record_topk(r, step, score, sel, nsel, stride, cols, tkv);
        }
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
            slices: 1,
            tkv,
        };
        r.dispatch(&self.topk, [cols, 1, 1], &args);
    }

    /// The indexer top-k of `cols` columns (column c at position `step word 0 + c`): scores
    /// `score + c · stride` (f32), selection `sel + c · (TOP_BLOCKS + 4)` words, its count `nsel` at the
    /// same column stride. `stride` = blocks of the context; above 32,768 (context 131072) the sliced
    /// form, which overwrites the scores.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        tkv: u64,
    ) {
        if stride > 32768 {
            self.record_topk_sliced(r, step, score, sel, nsel, stride, cols, tkv);
        } else {
            self.record_topk_form(r, step, score, sel, nsel, stride, cols, false, tkv);
        }
    }

    /// The top-k of `stride` > 32,768 blocks ([`topk_slices`], at most 16 slices, the last one short
    /// for contexts that are no multiple of 131,072): a top-k per slice, a barrier, the merge. The same
    /// selection as [`Self::record_topk_form`]; the score array holds the slices' candidates afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_sliced(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        tkv: u64,
    ) {
        let slices = topk_slices(stride);
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
            slices,
            tkv,
        };
        r.dispatch(&self.topk_sliced[0], [cols, slices, 1], &args);
        r.barrier();
        r.dispatch(&self.topk_sliced[1], [cols, 1, 1], &args);
    }

    /// [`Self::record_topk`] with the form named: `wide` = `attn_topk_wide` (any number of blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_form(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        wide: bool,
        tkv: u64,
    ) {
        assert!(
            wide || stride <= 32768,
            "attn_topk holds at most 32 keys per thread"
        );
        let regular = &self.topk;
        #[cfg(feature = "kernel-tuning")]
        let regular = self.trials.topk().unwrap_or(regular);
        r.dispatch(
            if wide { &self.topk_wide } else { regular },
            [cols, 1, 1],
            &TopkArgs {
                step,
                score,
                sel,
                nsel,
                k: TOP_BLOCKS,
                stride,
                slices: 1,
                tkv,
            },
        );
    }
}
