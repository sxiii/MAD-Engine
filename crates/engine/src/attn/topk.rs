//! The indexer top-k's push-constant arguments and the slice arithmetic of the sliced forms.

use gpu::Args;

use super::TOP_BLOCKS;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TopkArgs {
    pub(crate) step: u64,
    pub(crate) score: u64,
    pub(crate) sel: u64,
    pub(crate) nsel: u64,
    pub(crate) k: u32,
    pub(crate) stride: u32,
    /// Slices of the sliced top-k ([`topk_slices`]): `attn_topk_wide2` selects among `slices · k`
    /// candidates. The plain forms ignore it.
    pub(crate) slices: u32,
    /// TODO R3: the tree's scratch slot; 0 = never the tree. The step word 13 marker alone
    /// is not proof — prefill's step buffer aliases it with a token id / round slots.
    pub(crate) tkv: u64,
}
unsafe impl Args for TopkArgs {}

/// Slices of the sliced indexer top-k (`attn_topk_wide1/2`, TODO Q7) for a score-array stride of
/// `stride` blocks (`ctx / 4`): 32,768 blocks per slice, the last one short when the context is no
/// multiple of 131,072 (307,200 is not; 262,144, 524,288 and 1,048,576 are multiples). The sliced
/// form serves every context above 131,072; 16 slices reach 2,097,152.
pub fn topk_slices(stride: u32) -> u32 {
    let slices = stride.div_ceil(32768);
    assert!(
        (1..=16).contains(&slices),
        "top-k: {stride} blocks need {slices} slices of 32,768, at most 16"
    );
    // every slice writes its 2 · TOP_BLOCKS candidate words over its head of the score array, so the
    // last slice needs 2 · TOP_BLOCKS blocks of its own share
    assert!(
        stride >= (slices - 1) * 32768 + 2 * TOP_BLOCKS,
        "top-k: the last slice of {stride} blocks holds {}, at least {}",
        stride - (slices - 1) * 32768,
        2 * TOP_BLOCKS
    );
    slices
}
