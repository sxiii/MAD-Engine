//! The per-sequence conv dispatch of a verify window (TODO 6.3 / 6.4), plain ([`GdnKernels::conv_win`])
//! or fused with the beta/alpha product (the GDN fusion set's piece 2, `GDN_CONV_BA`;
//! patches/gdn-fusion-strata-0007.md). The fused kernel ([`kernels::GDN_CONV_BA`]) runs the conv body
//! verbatim and, in workgroups 64..79, the 64-row Q8_0 product with the mv_q8_0 skeleton's lane
//! arithmetic — the same bits per (row, column), the same buffers (`s.qkv`, the store, `s.ba`), only
//! a different writer. One pipeline per column count, the NCOL spec constant of the skeleton.
use super::*;

/// Whether a layer's window runs the fused conv+beta/alpha dispatch: the Q8_0 fused
/// `ssm_beta_alpha`, not qwen35moe (its beta and alpha are separate tensors), and the switch on.
pub(super) fn fuse_ba(w: &GdnW) -> bool {
    w.ba_ty == GgmlType::Q8_0 && !w.q35 && crate::gdn::gdn_conv_ba()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    r: &mut Recorder<'_>,
    k: &GdnKernels,
    w: &GdnW,
    s: &GdnScratch,
    eps: f32,
    q: &GdnSeq<'_>,
    x: u64,
    fuse: bool,
) {
    assert_eq!(q.state % 16, 0);
    let c0 = q.c0 as u64;
    if fuse {
        // the kernel's unit addressing is the Q8_0 one (32 units × 68 B a row)
        assert_eq!(
            w.ba_rb, 2176,
            "the fused a/b product needs the Q8_0 64 × 2048 row"
        );
        assert_eq!(x % 16, 0, "the fused a/b product reads x through vec4");
        r.dispatch(
            &k.conv_ba[q.cols as usize - 1],
            [80, 1, 1],
            &ConvBaArgs {
                step: q.step,
                qkv: s.qkvz + c0 * 12288 * 4,
                w: w.conv,
                win: GdnState::win(q.state),
                out: s.qkv + c0 * 8192 * 4,
                store: q.store.raw,
                ba_w: w.ba,
                ba_x: x + c0 * 2048 * 4,
                ba_out: s.ba + c0 * 64 * 4,
                eps,
                cols: q.cols,
                stride: 12288,
                ba_rb: w.ba_rb as u32,
            },
        );
        return;
    }
    r.dispatch(
        &k.conv_win,
        [64, 1, 1],
        &ConvWinArgs {
            step: q.step,
            qkv: s.qkvz + c0 * 12288 * 4,
            w: w.conv,
            win: GdnState::win(q.state),
            out: s.qkv + c0 * 8192 * 4,
            store: q.store.raw,
            eps,
            cols: q.cols,
            stride: 12288,
            pad: 0,
        },
    );
}
