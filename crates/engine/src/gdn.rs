//! Gated delta-net layer, decode (one token) (TODO 4.7, `research/01` §5).
//!
//! qkvz = W_qkv_gate x  (12288: q 2048 | k 2048 | v 4096 | z 4096);  ba = W_beta_alpha x  (32 | 32)
//! conv:  4-tap causal conv over [3-token window | qkv], SiLU, L2 norm of each 128-wide q/k head
//! delta: per value head j (key head j % 16), state S_j in place:
//!        decay = exp(softplus(alpha + dt_bias) · a), beta = sigmoid(beta logit),
//!        S = decay S;  d = (v − S·k) beta;  S += k d;  o = S·q / sqrt(128)
//! out:   y = rms_norm(o_j) · gamma · sigmoid(z);  result = W_out y
//!
//! v0 is unfused: 6 dispatches (2 mat-vecs, conv, delta, gated norm, mat-vec), 4 barriers.

use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

#[cfg(test)]
mod debug;
mod record;
pub use record::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvArgs {
    pub(crate) qkv: u64,
    pub(crate) w: u64,
    pub(crate) win: u64,
    pub(crate) out: u64,
    pub(crate) eps: f32,
    /// Floats between the three rows of the conv window (= the channel count; the `qwen35` dense
    /// path runs 10240 channels, `qwen35moe` 8192, TODO AR2).
    pub(crate) stride: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ConvArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeltaArgs {
    pub(crate) s: u64,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) dt_bias: u64,
    pub(crate) a: u64,
    pub(crate) o: u64,
    /// Rank of the decay: the alpha logits stand at `ba[rank + j]` (32 for `qwen35moe`, 48 for
    /// the `qwen35` dense path, TODO AR2).
    pub(crate) rank: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for DeltaArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormArgs {
    pub(crate) o: u64,
    pub(crate) z: u64,
    pub(crate) gamma: u64,
    pub(crate) y: u64,
    pub(crate) eps: f32,
    pub(crate) zs: u32,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) st_qkv: u64,
    pub(crate) st_ba: u64,
    /// Floats between the columns of `o` and of `y` (a prefill chunk; the step's single column
    /// ignores it — 4096 for `qwen35moe` / `qwen4exp`, 6144 for the `qwen35` dense path, TODO AR2).
    pub(crate) os: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvWinArgs {
    pub(crate) step: u64,
    pub(crate) qkv: u64,
    pub(crate) w: u64,
    pub(crate) win: u64,
    pub(crate) out: u64,
    pub(crate) store: u64,
    pub(crate) eps: f32,
    pub(crate) cols: u32,
    pub(crate) stride: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ConvWinArgs {}

/// [`ConvWinArgs`] plus the beta/alpha product's inputs and output (the GDN fusion set's piece 2,
/// `GDN_CONV_BA`): the Q8_0 `ssm_beta_alpha` weights, the layer input and the `s.ba` output slice of
/// the sequence. The conv fields keep their offsets, so the conv body reads what it read before.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvBaArgs {
    pub(crate) step: u64,
    pub(crate) qkv: u64,
    pub(crate) w: u64,
    pub(crate) win: u64,
    pub(crate) out: u64,
    pub(crate) store: u64,
    pub(crate) ba_w: u64,
    pub(crate) ba_x: u64,
    pub(crate) ba_out: u64,
    pub(crate) eps: f32,
    pub(crate) cols: u32,
    pub(crate) stride: u32,
    /// Bytes of one ba row: 2176 = 32 units × 68 B (the Q8_0 64 × 2048 product).
    pub(crate) ba_rb: u32,
}
unsafe impl Args for ConvBaArgs {}

/// The GDN fusion set's piece 2 (`GDN_CONV_BA`; patches/gdn-fusion-strata-0007.md): the window's
/// conv dispatches also compute the 64-row beta/alpha product, so the `gdn_ba` mat-vec dispatch
/// goes away. The fused kernel reproduces the mv_q8_0 skeleton's lane arithmetic per (row, column),
/// so the bits are the dispatch's bit for bit. Off by default; the plain path is kept.
pub fn gdn_conv_ba() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("GDN_CONV_BA").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(v) => panic!("GDN_CONV_BA = {v}"),
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeltaWinArgs {
    pub(crate) s: u64,
    pub(crate) step: u64,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) st_qkv: u64,
    pub(crate) st_ba: u64,
    pub(crate) dt_bias: u64,
    pub(crate) a: u64,
    pub(crate) o: u64,
    pub(crate) cols: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for DeltaWinArgs {}

/// Per-layer inputs of the last verify window (TODO 6.4), kept so that the next window can commit the
/// accepted prefix into the state: raw conv inputs f32[4][8192], conv outputs q | k | v f32[4][8192],
/// beta / alpha logits f32[4][64].
#[derive(Clone, Copy, Debug)]
pub struct GdnStore {
    pub raw: u64,
    pub qkv: u64,
    pub ba: u64,
}

impl GdnStore {
    pub const BYTES: [u64; 3] = [4 * 8192 * 4, 4 * 8192 * 4, 4 * 64 * 4];
    /// The `qwen35` dense store (TODO AR3): 10240 conv channels, 96 beta / alpha logits.
    pub const BYTES35: [u64; 3] = [4 * 10_240 * 4, 4 * 10_240 * 4, 4 * 96 * 4];
    /// The store bytes of a path.
    pub fn bytes(q35d: bool) -> [u64; 3] {
        if q35d { Self::BYTES35 } else { Self::BYTES }
    }
}

/// The q35d window store copy's arguments (`gdn_store_win35.comp`, TODO AR3).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StoreWin35Args {
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) st_qkv: u64,
    pub(crate) st_ba: u64,
    pub(crate) cols: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for StoreWin35Args {}

/// Step-buffer word that holds the number of columns of the previous window to commit.
pub const STEP_COMMIT_WORD: u64 = 2;
unsafe impl Args for NormArgs {}

/// Device addresses and types of one GDN layer's weights.
#[derive(Clone, Copy, Debug)]
pub struct GdnW {
    pub qkvz_ty: GgmlType,
    /// 12288 × 2048 (`attn_qkv_gate`).
    pub qkvz: u64,
    /// Bytes of one qkvz row (AQ-aware).
    pub qkvz_rb: u64,
    pub ba_ty: GgmlType,
    /// 64 × 2048 (`ssm_beta_alpha`).
    pub ba: u64,
    /// Bytes of one ba row (AQ-aware).
    pub ba_rb: u64,
    /// f32 [4 × 8192].
    pub conv: u64,
    /// f32 [32].
    pub dt_bias: u64,
    /// f32 [32] (= −exp(A_log)).
    pub a: u64,
    /// f32 [128].
    pub norm: u64,
    pub out_ty: GgmlType,
    /// 2048 × 4096 (`ssm_out`).
    pub out: u64,
    /// Bytes of one out row (AQ-aware).
    pub out_rb: u64,
    /// The `ssm_out` adapter matrix, if the loaded LoRA has one.
    pub out_lora: Option<crate::lora::LoraMat>,
    /// The type of the `z` gate (TODO AR2): the dense file's `attn_gate` is Q8_0 while `attn_qkv`
    /// is Q6_K, so the projection needs its own type, not [`GdnW::qkvz_ty`].
    pub z_ty: GgmlType,
    /// `qwen35moe` (TODO QM3): the qkv, the z gate, beta and alpha are separate tensors
    /// ([`GdnW::from_q35`]); the scratch layout the kernels read is the fused one either way.
    pub q35: bool,
    /// `qwen35` dense (AREX-2, TODO AR2): the separate tensors of [`GdnW::from_q35`] at the wide
    /// geometry (qkv 10240, z 6144, rank 48, out [6144, 5120]).
    pub q35d: bool,
    /// 4096 × 2048 (`attn_gate`), 0 unless [`GdnW::q35`].
    pub z: u64,
    /// Bytes of one z row (AQ-aware).
    pub z_rb: u64,
    /// 32 × 2048 (`ssm_alpha`), 0 unless [`GdnW::q35`].
    pub alpha: u64,
    /// Bytes of one alpha row (AQ-aware).
    pub alpha_rb: u64,
}

impl GdnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> GdnW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("blk.{il}.{s}"))
                .unwrap_or_else(|| panic!("blk.{il}.{s}"));
            assert_eq!(t.dims, dims, "blk.{il}.{s}");
            t
        };
        let f32t = |s: &str, dims: &[u64]| {
            let t = get(s, dims);
            assert_eq!(t.ty, GgmlType::F32, "blk.{il}.{s}");
            t.addr
        };
        if w.q35d {
            return GdnW::from_q35d(w, il);
        }
        if w.q35 {
            return GdnW::from_q35(w, il);
        }
        let qkvz = get("attn_qkv_gate.weight", &[2048, 12288]);
        let ba = get("ssm_beta_alpha.weight", &[2048, 64]);
        let out = get("ssm_out.weight", &[4096, 2048]);
        GdnW {
            qkvz_ty: qkvz.ty,
            qkvz: qkvz.addr,
            qkvz_rb: qkvz.bytes / qkvz.dims[1],
            ba_ty: ba.ty,
            ba: ba.addr,
            ba_rb: ba.bytes / ba.dims[1],
            conv: f32t("ssm_conv1d.weight", &[4, 8192]),
            dt_bias: f32t("ssm_dt.bias", &[32]),
            a: f32t("ssm_a", &[32]),
            norm: f32t("ssm_norm.weight", &[128]),
            out_ty: out.ty,
            out: out.addr,
            out_rb: out.bytes / out.dims[1],
            out_lora: crate::lora::dense(w, &format!("blk.{il}.ssm_out.weight"), 4096, 2048),
            z_ty: GgmlType::F32,
            q35: false,
            q35d: false,
            z: 0,
            z_rb: 0,
            alpha: 0,
            alpha_rb: 0,
        }
    }
}

/// Recurrent state of one GDN layer: `S` (f32 [32 × 128 × 128], `S[i + 128 r + 16384 j] = S_j[i][r]`)
/// followed by the conv window (f32 [3 × 8192], time-major, oldest first). Zero = empty sequence.
pub struct GdnState;

/// The state / scratch geometry of a path's GDN: `qwen35moe` (the constants below) or the
/// `qwen35` dense AREX-2 ([`GdnGeom::q35d`], TODO AR2) with its 48 value heads and 10240 conv
/// channels. The kernels read the same layout at either size; the grids and strides differ.
#[derive(Clone, Copy, Debug)]
pub struct GdnGeom {
    /// f32 values of `S` (`heads × 128 × 128`).
    pub s_floats: u64,
    /// f32 values of the conv window (`3 × channels`).
    pub win_floats: u64,
    /// Value heads (`inner / 128`).
    pub heads: u32,
    /// Conv channels (`2 · key_dim + inner`).
    pub ch: u32,
    /// GDN scratch bytes in [`GdnScratch`] field order.
    pub scratch: [u64; 5],
}

impl GdnGeom {
    /// The `qwen35moe` / `qwen4exp` geometry: rank 32, inner 4096, 8192 conv channels.
    pub const Q35: GdnGeom = GdnGeom {
        s_floats: 32 * 128 * 128,
        win_floats: 3 * 8192,
        heads: 32,
        ch: 8192,
        scratch: [12288 * 4, 64 * 4, 8192 * 4, 4096 * 4, 4096 * 4],
    };

    /// The `qwen35` dense geometry (AREX-2): rank 48, inner 6144, 10240 conv channels.
    pub const Q35D: GdnGeom = GdnGeom {
        s_floats: 48 * 128 * 128,
        win_floats: 3 * 10_240,
        heads: 48,
        ch: 10_240,
        scratch: [16_384 * 4, 96 * 4, 10_240 * 4, 6144 * 4, 6144 * 4],
    };

    pub fn bytes(self) -> u64 {
        (self.s_floats + self.win_floats) * 4
    }

    /// Address of the conv window inside a state block at `base`.
    pub fn win(self, base: u64) -> u64 {
        base + self.s_floats * 4
    }
}

impl GdnState {
    pub const S_FLOATS: u64 = 32 * 128 * 128;
    pub const WIN_FLOATS: u64 = 3 * 8192;
    pub const BYTES: u64 = (Self::S_FLOATS + Self::WIN_FLOATS) * 4;
    /// Address of the conv window inside a state block at `base`.
    pub fn win(base: u64) -> u64 {
        base + Self::S_FLOATS * 4
    }
}

/// Scratch for one GDN evaluation (device addresses, 16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct GdnScratch {
    /// f32[12288] q | k | v | z projections
    pub qkvz: u64,
    /// f32[64]
    pub ba: u64,
    /// f32[8192] conv output: normed q | normed k | v
    pub qkv: u64,
    /// f32[4096] delta-rule output
    pub o: u64,
    /// f32[4096] gated norm output
    pub y: u64,
}

impl GdnScratch {
    pub const BYTES: [u64; 5] = [12288 * 4, 64 * 4, 8192 * 4, 4096 * 4, 4096 * 4];
}
