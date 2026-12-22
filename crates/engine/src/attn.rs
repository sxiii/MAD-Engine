//! Full-attention layer with the sparse block indexer, decode (one token) (TODO 4.9, `research/01` §6).
//!
//! qf = W_q x (8192: per head q 256 | gate 256), kf = W_k x (512), vf = W_v x (512),
//! ikf = W_ik x (128), iqf = W_iq x (512)
//! prep:   q = rope(rms_norm(q) · q_norm), k likewise → K/V cache cell `pos` (f16);
//!         indexer q = rope(rms_norm · iq_norm); raw indexer key → 8-entry ring (f16); when `pos` closes
//!         block b: pooled[b] = f16(rope_{4b}(rms_norm(mean of 4 raw keys) · ik_norm))
//! score:  s[b] = Σ_hh relu(iq_hh · pooled[b]) / sqrt(128) for the nv = (pos + 1) / 4 complete blocks
//! top-k:  the 512 best blocks (all if nv ≤ 512), lower index on ties, ascending
//! attend: cells of the selected blocks + the tail nv·4 ..= pos; softmax(q·k / 16) · v per head (GQA 8:1),
//!         split over chunks of cells and merged; o = attn · sigmoid(gate); result = W_out o
//!
//! v0 is unfused: 11 dispatches (5 projections, prep, score, top-k, sparse, combine, output), 6 barriers.
//! The position comes from the step buffer, so the recorded commands replay for every token.

use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};
#[cfg(test)]
mod debug;
mod record;
mod score;
mod slots;
mod sparse;
mod topk;
pub use record::*;
pub use slots::{SLOTS_MIN, kv_slots};
pub use sparse::{shallow_limit, shallow_next};
pub(crate) use topk::{TopkArgs, topk_slices};

/// At position zero there is no previous submission in this history.
/// Otherwise a minimum-size ring can never return to the plain kernels
/// after wrapping, making a fresh prompt depend on its predecessor.
pub(crate) fn shallow_for_write(now: bool, hot: u32, pos: u32, n: u32) -> bool {
    shallow_next(now || pos == 0, hot, pos + n)
}

/// Blocks kept by the indexer (`idx_top_k / compress_ratio` = 2048 / 4).
pub const TOP_BLOCKS: u32 = 512;
/// Cells attended per token at most: 512 blocks × 4 + a tail of ≤ 3.
pub const MAX_CELLS: u32 = TOP_BLOCKS * 4 + 3;
/// Cells per `attn_sparse` workgroup.
pub const CHUNK: u32 = 64;
/// Chunks per head (fixed, so the dispatch never depends on the position).
pub const N_CHUNKS: u32 = MAX_CELLS.div_ceil(CHUNK);
const PART_FLOATS: u64 = 2 + 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PrepArgs {
    pub(crate) step: u64,
    pub(crate) qf: u64,
    pub(crate) kf: u64,
    pub(crate) vf: u64,
    pub(crate) ikf: u64,
    pub(crate) iqf: u64,
    pub(crate) qn: u64,
    pub(crate) kn: u64,
    pub(crate) iqn: u64,
    pub(crate) ikn: u64,
    pub(crate) q: u64,
    pub(crate) iq: u64,
    pub(crate) kc: u64,
    pub(crate) vc: u64,
    pub(crate) ring: u64,
    pub(crate) pooled: u64,
    pub(crate) eps: f32,
    pub(crate) rope_scale: f32,
    /// M-RoPE positions per cell ([`AttnKernels::mpos`]), 0 for the text forms.
    pub(crate) mpos: u64,
    /// TODO R3: the tree's scratch slot ([`AttnScratch::tkv`]); 0 but in a decode window.
    pub(crate) tkv: u64,
}
unsafe impl Args for PrepArgs {}
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScoreArgs {
    pub(crate) step: u64,
    pub(crate) iq: u64,
    pub(crate) pooled: u64,
    pub(crate) score: u64,
    pub(crate) scale: f32,
    pub(crate) stride: u32,
    /// TODO R3: the tree's scratch slot + 2048 — the alt's pooled block; 0 for the chain.
    pub(crate) pooled_x: u64,
}
unsafe impl Args for ScoreArgs {}

/// `pf_attn_score.comp` (TODO F6).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScoreMmArgs {
    pub(crate) step: u64,
    pub(crate) iq16: u64,
    pub(crate) pooled: u64,
    pub(crate) score: u64,
    pub(crate) scale: f32,
    pub(crate) stride: u32,
    pub(crate) cols: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ScoreMmArgs {}

/// `pf_iq16.comp` (TODO F6).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Iq16Args {
    pub(crate) iq: u64,
}
unsafe impl Args for Iq16Args {}

/// Words of the union bitmap of `pf_pair_union` per column at a context of `ctx` cells: one bit per
/// block of 4 cells (`ctx / 4` bits = `ctx / 128` words), the kernel's `WORDS` specialization.
pub fn pair_union_words(ctx: u32) -> u32 {
    (ctx / 128).max(1)
}

/// Shared memory a workgroup of `pf_pair_union` takes at a context of `ctx` cells: the two columns'
/// bitmaps plus the wave sums. gfx1100 gives a workgroup 64 KiB; a 1,048,576 context does not fit
/// (TODO LW5), where prefill takes the `pf_attn_q8` / ring-sparse forms instead.
pub fn pair_union_shared(ctx: u32) -> u64 {
    8 * u64::from(pair_union_words(ctx)) + 32
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SparseArgs {
    pub(crate) step: u64,
    pub(crate) sel: u64,
    pub(crate) nsel: u64,
    pub(crate) q: u64,
    pub(crate) kc: u64,
    pub(crate) vc: u64,
    pub(crate) part: u64,
    pub(crate) scale: f32,
    pub(crate) chunk: u32,
    pub(crate) sel_stride: u32,
    pub(crate) ring_end: u32,
    /// Host planes of a tiered cache ([`AttnCache::hk`]); 0 otherwise.
    pub(crate) kh: u64,
    pub(crate) vh: u64,
    /// Slot map and slot planes of a tiered cache with a slot cache (TODO T3); 0 otherwise.
    pub(crate) smap: u64,
    pub(crate) sk: u64,
    pub(crate) sv: u64,
    /// TODO R3: the tree's scratch slot ([`AttnScratch::tkv`]); 0 but in a decode window.
    pub(crate) tkv: u64,
}
unsafe impl Args for SparseArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) part: u64,
    pub(crate) qf: u64,
    pub(crate) o: u64,
    pub(crate) nch: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for CombineArgs {}

/// One weight matrix on the device.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
    /// Bytes of one row (from `TensorInfo::row_byte_len`; AQ-aware).
    pub rb: u64,
}

/// Device addresses and types of one attention layer's weights (`blk.N`, trunk or MTP block 40).
#[derive(Clone, Copy, Debug)]
pub struct AttnW {
    /// 8192 × 2048, q | gate interleaved per head.
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub out: Mat,
    /// The adapter matrix for `out`, if the loaded LoRA has one.
    pub out_lora: Option<crate::lora::LoraMat>,
    /// The adapter matrices for `q`, `k` and `v`, if the loaded LoRA has them.
    pub q_lora: Option<crate::lora::LoraMat>,
    pub k_lora: Option<crate::lora::LoraMat>,
    pub v_lora: Option<crate::lora::LoraMat>,
    /// 512 × 2048 (indexer queries, 4 × 128)
    pub iq: Mat,
    /// 128 × 2048 (indexer raw key)
    pub ik: Mat,
    /// f32 [256], [256], [128], [128]
    pub q_norm: u64,
    pub k_norm: u64,
    pub iq_norm: u64,
    pub ik_norm: u64,
    /// `qwen35moe` (TODO QM3): no indexer, dense attention ([`crate::dense::record_dense`]).
    pub dense: bool,
}

impl AttnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> AttnW {
        if w.q35d {
            return AttnW::from_q35d(w, il);
        }
        if w.q35 {
            return AttnW::from_q35(w, il);
        }
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("blk.{il}.{s}"))
                .unwrap_or_else(|| panic!("blk.{il}.{s}"));
            assert_eq!(t.dims, dims, "blk.{il}.{s}");
            t
        };
        let mat = |s: &str, dims: &[u64]| {
            let t = get(s, dims);
            Mat {
                ty: t.ty,
                addr: t.addr,
                rb: t.bytes / t.dims[1..].iter().product::<u64>().max(1),
            }
        };
        let f32t = |s: &str, n: u64| {
            let t = get(s, &[n]);
            assert_eq!(t.ty, GgmlType::F32, "blk.{il}.{s}");
            t.addr
        };
        AttnW {
            q: mat("attn_q.weight", &[2048, 8192]),
            k: mat("attn_k.weight", &[2048, 512]),
            v: mat("attn_v.weight", &[2048, 512]),
            out: mat("attn_output.weight", &[4096, 2048]),
            out_lora: crate::lora::dense(w, &format!("blk.{il}.attn_output.weight"), 4096, 2048),
            q_lora: crate::lora::dense(w, &format!("blk.{il}.attn_q.weight"), 2048, 8192),
            k_lora: crate::lora::dense(w, &format!("blk.{il}.attn_k.weight"), 2048, 512),
            v_lora: crate::lora::dense(w, &format!("blk.{il}.attn_v.weight"), 2048, 512),
            iq: mat("indexer.q_proj.weight", &[2048, 512]),
            ik: mat("indexer.k_proj.weight", &[2048, 128]),
            q_norm: f32t("attn_q_norm.weight", 256),
            k_norm: f32t("attn_k_norm.weight", 256),
            iq_norm: f32t("indexer.q_norm.weight", 128),
            ik_norm: f32t("indexer.k_norm.weight", 128),
            dense: false,
        }
    }
}

/// KV + indexer cache of one attention layer (`research/05` §3), laid out in one block at `base`:
/// K plane, V plane, pooled indexer keys f16 `[block][128]`, raw-key ring f16 `[8][128]`. A plane is
/// F16 `[cell][2][256]` (1,024 B per cell) or, with `q8`, Q8_0 `[cell][2]{f16 d[8]; i8 q[256]}` (544 B
/// per cell: ggml's Q8_0 values, scales in front). Contents for cells ≥ the sequence length are don't-care.
///
/// Tiered (TODO T2, `hot < ctx`): the K and V planes at `base` are rings of `hot` cells (cell `c` at slot
/// `c % hot`), and `host` is a second block in host memory with both planes whole (K, then V, `ctx` cells
/// each), which the kernels read for cells that left the ring. Pooled keys and the raw-key ring stay as
/// they are, behind the two rings.
#[derive(Clone, Copy, Debug)]
pub struct AttnCache {
    pub ctx: u32,
    pub base: u64,
    pub q8: bool,
    /// KV heads per cell (2 for `qwen4exp` / `qwen35moe`, 4 for the `qwen35` dense path, TODO AR2).
    pub nkv: u32,
    /// Cells per plane on the card: `ctx`, or the ring's size.
    pub hot: u32,
    /// Device address of the host block of a tiered cache; 0 otherwise.
    pub host: u64,
    /// Slot cache of a tiered cache (TODO T3, `attn/slots.rs`): blocks it holds (0 = none) and the
    /// device address of its block.
    pub slots: u32,
    pub slot: u64,
}

mod room;
pub(crate) use room::valid_layout;
pub use room::{HOT_MIN, MAX_RESIDENT_SEQS, kv_hot, score_win, seq_room, seq_slots};
mod scratch;
pub use scratch::{AttnScratch, TKV_LAYER_BYTES};

/// Fixed decode lookahead in cells. Prefill extends it to cover the whole chunk.
pub const HOT_AHEAD: u32 = 2048;

impl AttnCache {
    /// Bytes of one K or V plane cell at the two-kv-head shape of `qwen4exp` / `qwen35moe`.
    pub fn cell_bytes(q8: bool) -> u64 {
        Self::cell_bytes_n(q8, 2)
    }
    /// Bytes of one K or V plane cell at `nkv` kv heads (the `qwen35` dense path runs 4, TODO AR2).
    pub fn cell_bytes_n(q8: bool, nkv: u32) -> u64 {
        if q8 {
            272 * nkv as u64
        } else {
            512 * nkv as u64
        }
    }
    /// [`AttnCache::cell_bytes_n`] at this cache's head count.
    pub fn cell(&self) -> u64 {
        Self::cell_bytes_n(self.q8, self.nkv)
    }
    pub fn bytes(ctx: u32, q8: bool) -> u64 {
        Self::bytes_n(ctx, q8, 2)
    }
    /// Bytes of an untiered cache at `nkv` kv heads (no pooled / ring planes: the dense path of
    /// `qwen35moe` / `qwen35` has no indexer, but the planes stay behind them for [`AttnCache::ring`]).
    pub fn bytes_n(ctx: u32, q8: bool, nkv: u32) -> u64 {
        let c = ctx as u64;
        2 * c * Self::cell_bytes_n(q8, nkv) + (c / 4) * 128 * 2 + 8 * 128 * 2
    }
    /// Card bytes of a cache whose planes hold `hot` cells (`hot == ctx`: [`AttnCache::bytes`]).
    pub fn bytes_hot(ctx: u32, q8: bool, hot: u32) -> u64 {
        Self::bytes_hot_n(ctx, q8, hot, 2)
    }
    /// [`AttnCache::bytes_hot`] at `nkv` kv heads.
    pub fn bytes_hot_n(ctx: u32, q8: bool, hot: u32, nkv: u32) -> u64 {
        2 * hot as u64 * Self::cell_bytes_n(q8, nkv) + (ctx as u64 / 4) * 128 * 2 + 8 * 128 * 2
    }
    /// Host bytes of a tiered cache: both planes whole.
    pub fn host_bytes(ctx: u32, q8: bool) -> u64 {
        2 * ctx as u64 * Self::cell_bytes(q8)
    }
    /// An untiered cache at `base`.
    pub fn plain(ctx: u32, base: u64, q8: bool) -> AttnCache {
        AttnCache {
            ctx,
            base,
            q8,
            nkv: 2,
            hot: ctx,
            host: 0,
            slots: 0,
            slot: 0,
        }
    }
    pub fn tiered(&self) -> bool {
        self.hot < self.ctx
    }
    /// The kernels' `HOT` constant: the ring's cells, 0 for an untiered cache.
    pub fn spec_hot(&self) -> u32 {
        if self.tiered() { self.hot } else { 0 }
    }
    pub fn k(&self) -> u64 {
        self.base
    }
    pub fn v(&self) -> u64 {
        self.base + self.hot as u64 * self.cell()
    }
    /// Host K plane of a tiered cache (0 otherwise).
    pub fn hk(&self) -> u64 {
        self.host
    }
    /// Host V plane of a tiered cache (0 otherwise).
    pub fn hv(&self) -> u64 {
        if self.tiered() {
            self.host + self.ctx as u64 * self.cell()
        } else {
            0
        }
    }
    pub fn pooled(&self) -> u64 {
        self.base + self.hot as u64 * 2 * self.cell()
    }
    pub fn ring(&self) -> u64 {
        self.pooled() + (self.ctx as u64 / 4) * 256
    }
}
