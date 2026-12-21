//! Attention scratch layout: the per-evaluation device buffers and their size tables.

use super::{N_CHUNKS, PART_FLOATS, TOP_BLOCKS};

/// Scratch for one attention evaluation (device addresses, 16-byte aligned). For a window of `cols`
/// columns every buffer holds `cols` copies back to back.
#[derive(Clone, Copy, Debug)]
pub struct AttnScratch {
    /// f32[8192] q | gate projections
    pub qf: u64,
    /// f32[512]
    pub kf: u64,
    /// f32[512]
    pub vf: u64,
    /// f32[128]
    pub ikf: u64,
    /// f32[512]
    pub iqf: u64,
    /// f32[4096] normed, roped queries
    pub q: u64,
    /// f32[512] normed, roped indexer queries
    pub iq: u64,
    /// f32[ctx / 4] block scores
    pub score: u64,
    /// u32[512] selected blocks, then u32 count at `sel + 2048`
    pub sel: u64,
    /// f32[16 × N_CHUNKS × 258] attention partials
    pub part: u64,
    /// f32[4096] gated attention output
    pub o: u64,
    /// The tree's scratch: one [`TKV_LAYER_BYTES`]-sized region PER attention layer — every layer's
    /// column 2 stashes here, and on a shared slot each layer would clobber the previous one's
    /// before the `[0, 2]` fix-up reads it (r3: all layers' cells then held the last layer's K/V).
    /// The recorders take the layer's base (`tkv + layer index * TKV_LAYER_BYTES`) as their `tkv`
    /// argument. Each region holds two 4 KiB slots picked by [`STEP_WIN_SLOT`]: per slot the K/V
    /// planes, the alt's pooled block at 2048, the alt's raw key at 3072. The two slots keep the
    /// `[0, 2]` fix-up's read of the previous window's alt K/V apart from the new window's column 2
    /// write. See `kernels/attn_prep.comp`.
    pub tkv: u64,
}

/// One attention layer's tree-stash region (two 4 KiB parity slots): see [`AttnScratch::tkv`].
pub const TKV_LAYER_BYTES: u64 = 8192;

impl AttnScratch {
    /// Sizes in the field order above, for a cache of `ctx` cells. The tree-stash entry is ONE
    /// layer's region; the builder scales it by the number of attention layers.
    pub fn bytes(ctx: u32) -> [u64; 12] {
        [
            8192 * 4,
            512 * 4,
            512 * 4,
            128 * 4,
            512 * 4,
            4096 * 4,
            512 * 4,
            (ctx as u64 / 4) * 4,
            TOP_BLOCKS as u64 * 4 + 16,
            16 * N_CHUNKS as u64 * PART_FLOATS * 4,
            4096 * 4,
            8192,
        ]
    }

    /// [`AttnScratch::bytes`] at the `qwen35` dense geometry (TODO AR2): qf 12288, kf / vf 1024,
    /// q / o 6144, partials for 24 heads. The indexer entries (`ikf`, `iqf`, `iq`, `score`, `sel`)
    /// stay allocated — the dense path never reads them.
    pub fn bytes_q35d(ctx: u32) -> [u64; 12] {
        [
            12_288 * 4,
            1024 * 4,
            1024 * 4,
            128 * 4,
            512 * 4,
            6144 * 4,
            512 * 4,
            (ctx as u64 / 4) * 4,
            TOP_BLOCKS as u64 * 4 + 16,
            24 * N_CHUNKS as u64 * PART_FLOATS * 4,
            6144 * 4,
            8192,
        ]
    }
    pub fn nsel(&self) -> u64 {
        self.sel + TOP_BLOCKS as u64 * 4
    }
}
