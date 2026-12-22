//! The teacher MTP sidecar of the `qwen35` dense path (AREX-2, TODO AR3): a standalone GGUF with
//! the nextn block of the trunk (one `blk.64.*` layer plus `token_embd` / `output` / `output_norm`)
//! that drafts the tokens after the last one. The block is pure attention + dense SwiGLU FFN at the
//! trunk's geometry (24 q / 4 kv heads × 256, 17408 FFN) — no GDN, no hyper-connections — with its
//! own Q5_K embedding, Q4_0 block and Q6_K head, so the drafts condition on the teacher's own
//! embedding of the draft tokens.
//!
//! [`load_mtp_sidecar`] places the file in its own device arenas (never mixed with the target's);
//! [`MtpW35d::from_sidecar`] reads the weight views; [`Sidecar35`] adds the runtime: an untiered
//! F16 attention cache of 4 kv heads and the scratch the draft and prefill-fill recordings read.

use crate::attn::{AttnCache, AttnW, Mat};
use crate::q35::DffnW;
use crate::weights::{DeviceWeights, LoadReport};
use gguf::{GgmlType, Model};
use gpu::{Buffer, Gpu, Heap, Result};

pub use crate::weights::load_mtp_sidecar;

/// The sidecar file's tensors: (name, type, dims). [`MtpW35d::from_sidecar`] and the loader both
/// check against this list.
pub const TENSORS: &[(&str, GgmlType, &[u64])] = &[
    ("token_embd.weight", GgmlType::Q5_K, &[5120, 248_320]),
    ("output.weight", GgmlType::Q6_K, &[5120, 248_320]),
    ("output_norm.weight", GgmlType::F32, &[5120]),
    (
        "blk.64.nextn.eh_proj.weight",
        GgmlType::Q4_0,
        &[10_240, 5120],
    ),
    ("blk.64.nextn.enorm.weight", GgmlType::F32, &[5120]),
    ("blk.64.nextn.hnorm.weight", GgmlType::F32, &[5120]),
    (
        "blk.64.nextn.shared_head_norm.weight",
        GgmlType::F32,
        &[5120],
    ),
    ("blk.64.attn_q.weight", GgmlType::Q4_0, &[5120, 12_288]),
    ("blk.64.attn_k.weight", GgmlType::Q4_0, &[5120, 1024]),
    ("blk.64.attn_v.weight", GgmlType::Q4_0, &[5120, 1024]),
    ("blk.64.attn_output.weight", GgmlType::Q4_0, &[6144, 5120]),
    ("blk.64.attn_q_norm.weight", GgmlType::F32, &[256]),
    ("blk.64.attn_k_norm.weight", GgmlType::F32, &[256]),
    ("blk.64.attn_norm.weight", GgmlType::F32, &[5120]),
    ("blk.64.post_attention_norm.weight", GgmlType::F32, &[5120]),
    ("blk.64.ffn_gate.weight", GgmlType::Q4_0, &[5120, 17_408]),
    ("blk.64.ffn_up.weight", GgmlType::Q4_0, &[5120, 17_408]),
    ("blk.64.ffn_down.weight", GgmlType::Q4_0, &[17_408, 5120]),
];

/// The weight views of the teacher nextn block, read from a [`load_mtp_sidecar`] result.
pub struct MtpW35d {
    /// Q5_K [5120, 248320]: the drafter embeds its own draft tokens with this.
    pub emb: u64,
    pub emb_ty: GgmlType,
    pub emb_rb: u64,
    /// Q4_0 [10240, 5120]: `eh_proj · cat(enorm ⊙ rms(e), hnorm ⊙ rms(h))`.
    pub eh: u64,
    pub eh_ty: GgmlType,
    pub eh_rb: u64,
    pub enorm: u64,
    pub hnorm: u64,
    /// The block's input norm (attn_norm) and the post-attention norm.
    pub attn_norm: u64,
    pub post_norm: u64,
    /// The block's attention at the trunk's dense geometry (24 / 4 × 256, fused q | gate).
    pub attn: AttnW,
    /// The block's dense SwiGLU FFN (17408).
    pub ffn: DffnW,
    /// `shared_head_norm` and the Q6_K head over the teacher's embedding rows.
    pub head_norm: u64,
    pub head: u64,
    pub head_ty: GgmlType,
    pub head_rb: u64,
}

impl MtpW35d {
    /// Reads the views, checking every tensor's type and dims against [`TENSORS`].
    pub fn from_sidecar(w: &DeviceWeights) -> MtpW35d {
        let get = |name: &str, ty: GgmlType, dims: &[u64]| {
            let t = w.get(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((t.ty, t.dims.clone()), (ty, dims.to_vec()), "{name}");
            t
        };
        let mat = |name: &str, ty: GgmlType, dims: &[u64]| {
            let t = get(name, ty, dims);
            Mat {
                ty,
                addr: t.addr,
                rb: t.bytes / t.dims[1..].iter().product::<u64>().max(1),
            }
        };
        let f32v = |name: &str, n: u64| get(name, GgmlType::F32, &[n]).addr;
        let emb = get("token_embd.weight", GgmlType::Q5_K, &[5120, 248_320]);
        let head = get("output.weight", GgmlType::Q6_K, &[5120, 248_320]);
        let eh = get(
            "blk.64.nextn.eh_proj.weight",
            GgmlType::Q4_0,
            &[10_240, 5120],
        );
        let f32t = |name: &str, dims: &[u64]| {
            let t = w.get(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(
                (t.ty, t.dims.clone()),
                (GgmlType::F32, dims.to_vec()),
                "{name}"
            );
            t.addr
        };
        MtpW35d {
            emb: emb.addr,
            emb_ty: emb.ty,
            emb_rb: emb.bytes / emb.dims[1],
            eh: eh.addr,
            eh_ty: eh.ty,
            eh_rb: eh.bytes / eh.dims[1],
            enorm: f32v("blk.64.nextn.enorm.weight", 5120),
            hnorm: f32v("blk.64.nextn.hnorm.weight", 5120),
            attn_norm: f32v("blk.64.attn_norm.weight", 5120),
            post_norm: f32v("blk.64.post_attention_norm.weight", 5120),
            attn: AttnW {
                q: mat("blk.64.attn_q.weight", GgmlType::Q4_0, &[5120, 12_288]),
                k: mat("blk.64.attn_k.weight", GgmlType::Q4_0, &[5120, 1024]),
                v: mat("blk.64.attn_v.weight", GgmlType::Q4_0, &[5120, 1024]),
                out: mat("blk.64.attn_output.weight", GgmlType::Q4_0, &[6144, 5120]),
                out_lora: None,
                q_lora: None,
                k_lora: None,
                v_lora: None,
                iq: Mat {
                    ty: GgmlType::F32,
                    addr: 0,
                    rb: 0,
                },
                ik: Mat {
                    ty: GgmlType::F32,
                    addr: 0,
                    rb: 0,
                },
                q_norm: f32t("blk.64.attn_q_norm.weight", &[256]),
                k_norm: f32t("blk.64.attn_k_norm.weight", &[256]),
                iq_norm: 0,
                ik_norm: 0,
                dense: true,
            },
            ffn: DffnW {
                gate: mat("blk.64.ffn_gate.weight", GgmlType::Q4_0, &[5120, 17_408]),
                up: mat("blk.64.ffn_up.weight", GgmlType::Q4_0, &[5120, 17_408]),
                down: mat("blk.64.ffn_down.weight", GgmlType::Q4_0, &[17_408, 5120]),
                down_lora: None,
            },
            head_norm: f32v("blk.64.nextn.shared_head_norm.weight", 5120),
            head: head.addr,
            head_ty: head.ty,
            head_rb: head.bytes / head.dims[1],
        }
    }
}

/// The sidecar's runtime state: the weight views, its own untiered F16 cache (4 kv heads × 256,
/// `mtp_kv35` and the dense kernels append F16 cells whatever the trunk's KV format) and the
/// scratch the recordings share.
pub struct Sidecar35 {
    pub w: MtpW35d,
    pub cache: AttnCache,
    cache_buf: Buffer,
    scratch: Buffer,
    /// f32[10240]: `mtp_in35`'s output (the eh_proj input).
    pub cat: u64,
    /// f32[1024] × 2: the raw k / v projections the cell kernels read.
    pub kf: u64,
    pub vf: u64,
    /// f32[5120]: the zero hidden row of position 0.
    pub h_zero: u64,
    /// f32[5120]: the device-side target of the `MTP_H_NORM` experiment — the hidden row after the
    /// trunk's `output_norm`, the quantity llama.cpp feeds the sidecar as h (`t_h_nextn`).
    pub h_norm: u64,
    /// Host-mapped u32[POS35_CAP]: the per-token positions `mtp_kv35` reads during the fill.
    pub pos35: Buffer,
}

/// Tokens of positions the fill can write at once (a prefill chunk never exceeds `pf_max`).
pub const POS35_CAP: usize = 16_384;

const SCRATCH_FLOATS: u64 = 10_240 + 1024 + 1024 + 5120 + 5120;

impl Sidecar35 {
    pub fn new(gpu: &Gpu, w: &DeviceWeights, ctx: u32) -> Result<Sidecar35> {
        let weights = MtpW35d::from_sidecar(w);
        let cache_buf = gpu.buffer(Heap::Device, AttnCache::bytes_hot_n(ctx, false, ctx, 4))?;
        let scratch = gpu.buffer(Heap::Device, SCRATCH_FLOATS * 4)?;
        let pos35 = gpu.buffer(Heap::Bar, POS35_CAP as u64 * 4)?;
        // the zero hidden row (and a clean scratch): a fresh buffer is not zeroed
        gpu.once(|r| r.fill(&scratch, 0, SCRATCH_FLOATS * 4, 0))?;
        let a = scratch.addr;
        Ok(Sidecar35 {
            w: weights,
            cache: AttnCache {
                ctx,
                base: cache_buf.addr,
                q8: false,
                nkv: 4,
                hot: ctx,
                host: 0,
                slots: 0,
                slot: 0,
            },
            cache_buf,
            scratch,
            cat: a,
            kf: a + 10_240 * 4,
            vf: a + (10_240 + 1024) * 4,
            h_zero: a + (10_240 + 2048) * 4,
            h_norm: a + (10_240 + 2048 + 5120) * 4,
            pos35,
        })
    }

    /// Debug / test: the cache buffer, so a test can download cells with [`gpu::Gpu::download`].
    pub fn cache_buf(&self) -> &Buffer {
        &self.cache_buf
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.free(self.cache_buf);
        gpu.free(self.scratch);
        gpu.free(self.pos35);
    }
}

/// The sidecar file's architecture marker (the teacher carries the trunk's `qwen35` arch).
pub fn is_sidecar(model: &Model) -> bool {
    model.kv_str("general.architecture").unwrap_or_default() == "qwen35"
        && model.tensor("blk.64.nextn.eh_proj.weight").is_some()
}

/// Re-exported so callers can name the report type without the weights module.
pub type SidecarLoad = (DeviceWeights, LoadReport);
