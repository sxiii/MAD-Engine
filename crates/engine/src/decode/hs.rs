//! Where the hidden row of the next MTP step lives (the decoder's bookkeeping for [`super::Mtp`]).

/// Where `h_nextn` of the last position of the sequence is, i.e. the hidden input of the next MTP step.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum HSrc {
    /// Empty sequence: zeros.
    Zero,
    /// After a plain step at position `next - 1`: the step's final residual.
    Plain { next: u32 },
    /// After a window at `pos0` with `n` ≥ 1 accepted columns: column `last` of the window residual —
    /// the chain's is `n - 1`; a tree's is its commit path's last column (TODO R3: on the conversion
    /// the last taken token sits behind column 2, not behind column `n - 1`).
    Win { pos0: u32, n: u32, last: u32 },
    /// After a prefill chunk that ended at position `next - 1`: the last token of the chunk residual.
    Chunk { next: u32 },
    /// Unknown (window not accepted yet, or rejected whole).
    Lost,
}
