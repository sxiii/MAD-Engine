//! Byte offsets for host writes and kernel arguments in the shared step buffer.

/// Step-buffer layout (bytes).
pub const STEP_PLE: u64 = 256;
pub const STEP_PARAMS: u64 = STEP_PLE + 2048 * 4;
pub const STEP_OUT: u64 = STEP_PARAMS + 512;
pub const STEP_BYTES: u64 = 128 << 10;
/// MAD_KTRACE: u32 flag slot for `nan_check` (free zone between the MTP region and `STEP_SEQ_B`).
pub const STEP_NANCHK: u64 = 32768;
/// Verify window (TODO 6.3): word 0 = position of column 0, word 2 = columns of the previous window to
/// commit, words 4.. = the columns' token ids; per column a gathered PLE embedding (f32[2048]), a
/// [`crate::sample::SampleParams`] and a [`crate::sample::SampleOut`].
/// TODO R3 (tree window `[id, d1, d1', d2]`): the header words the chain never reads — word 3 is the
/// lazy commit's mode (0: the chain commits columns `0..word 2`; 1: it walks the commit path at
/// `STEP_COMMIT_PATH`, the columns of the tree window that joined the sequence, in order); word 13 is
/// the current window's tree marker (1 = tree) and words 14..18 its per-column position offsets
/// (`[0, 1, 1, 2]`; the chain's are `0..cols`). Free before [`STEP_PLE`].
pub const STEP_COMMIT_MODE: u64 = 12;
pub const STEP_COMMIT_PATH: u64 = 32;
pub const STEP_WIN_TREE: u64 = 52;
pub const STEP_WIN_POS: u64 = 56;
/// TODO R3: the parity (0 / 1) of the tree scratch slot that this tree window's column 2 writes
/// ([`AttnScratch::tkv`], two 4 KiB slots). The dispatch after a `[0, 2]` commit reads the other
/// slot for the fix-up, so the new window's column 2 can never overwrite the stash it needs
/// mid-dispatch (the workgroups of one dispatch have no order). Tree windows write it and flip
/// [`Decoder::tree_slot`]; chain windows and plain steps leave the word alone.
pub const STEP_WIN_SLOT: u64 = 72;
pub const STEP_WIN_TOK: u64 = 16;
pub const STEP_WIN_PLE: u64 = 65536;
pub const STEP_WIN_PARAMS: u64 = STEP_WIN_PLE + 4 * 2048 * 4;
pub const STEP_WIN_PARAMS_STRIDE: u64 = 512;
pub const STEP_WIN_OUT: u64 = STEP_WIN_PARAMS + 4 * STEP_WIN_PARAMS_STRIDE;
pub const STEP_WIN_OUT_STRIDE: u64 = 1024;
/// Most columns of a verify window.
pub const MAX_COLS: usize = 4;
/// MTP draft path (TODO 6.1): per MTP step slot i, its position at `STEP_MTP_POS + 16 i` (u32);
/// the input token of slot i at `STEP_MTP_TOK + 4 i`; greedy sampler parameters; one `SampleOut`
/// per draft; a host-written hidden row for debugging (f32[8192]).
pub const STEP_MTP_POS: u64 = 9728;
pub const STEP_MTP_TOK: u64 = 9984;
pub const STEP_MTP_PARAMS: u64 = 10240;
pub const STEP_MTP_OUT: u64 = 10752;
pub const STEP_MTP_OUT_STRIDE: u64 = 1024;
pub const STEP_MTP_H: u64 = 16384;
/// Most draft steps per round.
pub const MAX_DRAFT: usize = 4;

pub fn is_attn(il: usize) -> bool {
    il % 4 == 3
}
