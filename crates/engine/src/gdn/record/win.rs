//! Verify-window recording for a GDN layer (TODO 6.3 / 6.4): one window over several sequences.
use super::*;

impl GdnKernels {
    /// Records one GDN layer for a verify window of `cols` columns (1..=4, TODO 6.3 / 6.4): `x` / `out`
    /// are [cols][2048], the scratch buffers hold `cols` copies back to back. The state block is not
    /// advanced by this window: the kernels first commit the first `step word 2` columns of the previous
    /// window from `store` (lazy commit of the accepted prefix, one state read + write per layer and
    /// round), then run this window's columns on top in registers and leave their inputs in `store`.
    /// Each column is bit-identical to decoding the tokens one by one.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window(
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
        let seq = GdnSeq {
            state,
            store,
            step,
            c0: 0,
            cols,
        };
        self.record_window_seqs(r, mv, w, s, eps, &[seq], x, out, cols)
    }

    /// [`GdnKernels::record_window`] for a window whose `cols` columns belong to several sequences
    /// (TODO MA1): the projections read the weights once for all columns; the conv, the delta rule and
    /// the store copy run once per sequence on its columns `c0 .. c0 + cols`, with its state block, its
    /// commit store and its step header (word 2 = its columns to commit). One sequence over all columns
    /// records exactly [`GdnKernels::record_window`]'s dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window_seqs(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        seqs: &[GdnSeq<'_>],
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(seqs.iter().map(|q| q.cols).sum::<u32>(), cols);
        let bt = |rows: u32, k: u32| Batch::cols(cols, k, rows);
        mv.record_batch(
            r,
            w.qkvz_ty,
            w.qkvz,
            2048,
            w.qkvz_rb,
            12288,
            x,
            s.qkvz,
            &bt(12288, 2048),
        );
        // the three matvecs of the layer get their own timing labels (the recorded commands are
        // unchanged): round_profile and Timings::by_label can then split qkvz, beta/alpha and out
        r.relabel("gdn_qkvz");
        // the fusion set's piece 2 (`GDN_CONV_BA`): the conv dispatches below also compute the
        // beta/alpha product, so this mat-vec dispatch and its label go away
        let fuse = conv::fuse_ba(w);
        if !fuse {
            mv.record_batch(r, w.ba_ty, w.ba, 2048, w.ba_rb, 64, x, s.ba, &bt(64, 2048));
            r.relabel("gdn_ba");
        }
        r.barrier();
        // the sequences' dispatches of one stage touch disjoint memory: no barrier between them
        for q in seqs {
            conv::record(r, self, w, s, eps, q, x, fuse);
        }
        r.barrier();
        for q in seqs {
            let c0 = q.c0 as u64;
            let (delta, grid) = self.window_delta();
            r.dispatch(
                delta,
                grid,
                &DeltaWinArgs {
                    s: q.state,
                    step: q.step,
                    qkv: s.qkv + c0 * 8192 * 4,
                    ba: s.ba + c0 * 64 * 4,
                    st_qkv: q.store.qkv,
                    st_ba: q.store.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o + c0 * 4096 * 4,
                    cols: q.cols,
                    pad: 0,
                },
            );
        }
        r.barrier();
        for q in seqs {
            let c0 = q.c0 as u64;
            let (norm, groups) = self.window_norm();
            r.dispatch(
                norm,
                [groups, q.cols, 1],
                &NormArgs {
                    o: s.o + c0 * 4096 * 4,
                    z: s.qkvz + 8192 * 4 + c0 * 12288 * 4,
                    gamma: w.norm,
                    y: s.y + c0 * 4096 * 4,
                    eps,
                    zs: 12288,
                    qkv: s.qkv + c0 * 8192 * 4,
                    ba: s.ba + c0 * 64 * 4,
                    st_qkv: q.store.qkv,
                    st_ba: q.store.ba,
                    os: 4096,
                },
            );
        }
        r.barrier();
        mv.record_batch(
            r,
            w.out_ty,
            w.out,
            4096,
            w.out_rb,
            2048,
            s.y,
            out,
            &bt(2048, 4096),
        );
        r.relabel("gdn_out");
        if let Some(l) = &w.out_lora {
            self.lora
                .dense_mat(r, l, s.y, out, 4096, 2048, cols, 4096, 2048);
        }
    }
}
