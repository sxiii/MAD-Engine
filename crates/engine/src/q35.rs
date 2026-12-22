//! The `qwen35moe` (Qwen3.6-35B-A3B) weight views of the engine path (TODO QM3).
//!
//! The architecture discriminator is [`DeviceWeights::q35`], read from the file's
//! `general.architecture`; every `from_weights` consults it and lands here instead of forking the
//! engine. What differs from `qwen4exp`: no hyper-connections (a plain 2048 residual), no PLE, no
//! indexer (dense attention every 4th layer), no MTP block, the GDN's qkv / z gate / beta / alpha are
//! separate tensors, and the GDN output gate is `silu(z)`. The MoE and the head weights are identical.
//!
//! The `qwen35` dense family (BAAI AREX-2 27B, TODO AR2, [`DeviceWeights::q35d`]) runs the same
//! path at a wider geometry: 5120 hidden, 64 layers, GDN key 2048 / inner 6144 / rank 48, a dense
//! SwiGLU FFN at 17408 instead of the MoE, attention 24 q / 4 kv heads × 256 with a sigmoid output
//! gate, and an IQ4_XS token embedding.

use crate::attn::{AttnW, Mat};
use crate::gdn::GdnW;
use crate::hc::MixerW;
use crate::ple::PleW;
use crate::weights::DeviceWeights;
use gguf::GgmlType;

/// A mixer with no weights: never recorded on the `qwen35moe` path (the residual is plain), it only
/// keeps the [`Decoder`](crate::decode::Decoder) layer type whole.
impl MixerW {
    pub fn absent() -> MixerW {
        MixerW {
            norm: 0,
            down_ty: GgmlType::F32,
            down: 0,
            n_inj: 0,
            up_ty: GgmlType::F32,
            up: 0,
            down_rb: 0,
            up_rb: 0,
        }
    }
}

/// The embedding-only weight set of the `qwen35moe` path: [`PleKernels::record_embed`] runs on it
/// (the token embedding exists, the layer-1 PLE weights do not).
impl PleW {
    pub fn embed_only(w: &DeviceWeights) -> PleW {
        let t = w.get("token_embd.weight").expect("token_embd.weight");
        let ok = if w.q35d {
            // the dense 27B embeds with IQ4_XS at 5120 (`embed_iq4_xs.comp`)
            t.ty == GgmlType::IQ4_XS && t.dims == vec![5120, 248_320]
        } else {
            matches!(
                t.ty,
                GgmlType::Q5_K | GgmlType::AQ4 | GgmlType::AQ8 | GgmlType::Q4_K
            ) && t.dims == vec![2048, 248_320]
        };
        assert!(ok, "token_embd: {} {:?}", t.ty, t.dims);
        PleW {
            emb: t.addr,
            emb_ty: t.ty,
            emb_rb: t.bytes / t.dims[1],
            key_ty: GgmlType::F32,
            key: 0,
            key_rb: 0,
            value_ty: GgmlType::F32,
            value: 0,
            value_rb: 0,
            nk: 0,
            nq: 0,
            nc: 0,
            conv: 0,
        }
    }
}

impl GdnW {
    /// The `qwen35` dense GDN (AREX-2): qkv [5120, 10240] = q 2048 | k 2048 | v 6144, z
    /// [5120, 6144], beta / alpha [5120, 48], conv [4, 10240], dt bias / a [48], out [5120, 6144].
    pub fn from_q35d(w: &DeviceWeights, il: usize) -> GdnW {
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
        let qkv = get("attn_qkv.weight", &[5120, 10_240]);
        let z = get("attn_gate.weight", &[5120, 6144]);
        let beta = get("ssm_beta.weight", &[5120, 48]);
        let alpha = get("ssm_alpha.weight", &[5120, 48]);
        let out = get("ssm_out.weight", &[6144, 5120]);
        GdnW {
            qkvz_ty: qkv.ty,
            qkvz: qkv.addr,
            qkvz_rb: qkv.bytes / qkv.dims[1],
            ba_ty: beta.ty,
            ba: beta.addr,
            ba_rb: beta.bytes / beta.dims[1],
            conv: f32t("ssm_conv1d.weight", &[4, 10_240]),
            dt_bias: f32t("ssm_dt.bias", &[48]),
            a: f32t("ssm_a", &[48]),
            norm: f32t("ssm_norm.weight", &[128]),
            out_ty: out.ty,
            out: out.addr,
            out_rb: out.bytes / out.dims[1],
            out_lora: crate::lora::dense(w, &format!("blk.{il}.ssm_out.weight"), 6144, 5120),
            q35: true,
            q35d: true,
            z_ty: z.ty,
            z: z.addr,
            z_rb: z.bytes / z.dims[1],
            alpha: alpha.addr,
            alpha_rb: alpha.bytes / alpha.dims[1],
        }
    }

    /// `blk.{il}.attn_qkv` [8192] | `attn_gate` [4096] | `ssm_beta` [32] | `ssm_alpha` [32], the
    /// shared `ssm_*` tensors and `ssm_out` as on `qwen4exp`.
    pub fn from_q35(w: &DeviceWeights, il: usize) -> GdnW {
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
        let qkv = get("attn_qkv.weight", &[2048, 8192]);
        let z = get("attn_gate.weight", &[2048, 4096]);
        let beta = get("ssm_beta.weight", &[2048, 32]);
        let alpha = get("ssm_alpha.weight", &[2048, 32]);
        let out = get("ssm_out.weight", &[4096, 2048]);
        GdnW {
            qkvz_ty: qkv.ty,
            qkvz: qkv.addr,
            qkvz_rb: qkv.bytes / qkv.dims[1],
            ba_ty: beta.ty,
            ba: beta.addr,
            ba_rb: beta.bytes / beta.dims[1],
            conv: f32t("ssm_conv1d.weight", &[4, 8192]),
            dt_bias: f32t("ssm_dt.bias", &[32]),
            a: f32t("ssm_a", &[32]),
            norm: f32t("ssm_norm.weight", &[128]),
            out_ty: out.ty,
            out: out.addr,
            out_rb: out.bytes / out.dims[1],
            out_lora: crate::lora::dense(w, &format!("blk.{il}.ssm_out.weight"), 4096, 2048),
            q35: true,
            q35d: false,
            z_ty: z.ty,
            z: z.addr,
            z_rb: z.bytes / z.dims[1],
            alpha: alpha.addr,
            alpha_rb: alpha.bytes / alpha.dims[1],
        }
    }
}

impl AttnW {
    /// Zero weights for the absent MTP block of the `qwen35moe` path (never recorded).
    pub fn absent() -> AttnW {
        let z = Mat {
            ty: GgmlType::F32,
            addr: 0,
            rb: 0,
        };
        AttnW {
            q: z,
            k: z,
            v: z,
            out: z,
            out_lora: None,
            q_lora: None,
            k_lora: None,
            v_lora: None,
            iq: z,
            ik: z,
            q_norm: 0,
            k_norm: 0,
            iq_norm: 0,
            ik_norm: 0,
            dense: true,
        }
    }
}

impl AttnW {
    /// The `qwen35` dense attention layer (AREX-2): `attn_q` [5120, 12288] (q | gate interleaved
    /// per head, 24 heads), `attn_k` / `attn_v` [5120, 1024] (4 heads), `attn_output` [6144, 5120]
    /// and the two 256-wide norms; no indexer tensors.
    pub fn from_q35d(w: &DeviceWeights, il: usize) -> AttnW {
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
            q: mat("attn_q.weight", &[5120, 12_288]),
            k: mat("attn_k.weight", &[5120, 1024]),
            v: mat("attn_v.weight", &[5120, 1024]),
            out: mat("attn_output.weight", &[6144, 5120]),
            out_lora: crate::lora::dense(w, &format!("blk.{il}.attn_output.weight"), 6144, 5120),
            q_lora: crate::lora::dense(w, &format!("blk.{il}.attn_q.weight"), 5120, 12_288),
            k_lora: crate::lora::dense(w, &format!("blk.{il}.attn_k.weight"), 5120, 1024),
            v_lora: crate::lora::dense(w, &format!("blk.{il}.attn_v.weight"), 5120, 1024),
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
            q_norm: f32t("attn_q_norm.weight", 256),
            k_norm: f32t("attn_k_norm.weight", 256),
            iq_norm: 0,
            ik_norm: 0,
            dense: true,
        }
    }
}

/// The dense SwiGLU FFN of the `qwen35` dense path (AREX-2): `ffn_gate` / `ffn_up` [5120, 17408],
/// `ffn_down` [17408, 5120].
pub struct DffnW {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    pub down_lora: Option<crate::lora::LoraMat>,
}

impl DffnW {
    /// Zero weights for the paths that run a MoE instead (never recorded).
    pub fn absent() -> DffnW {
        let z = Mat {
            ty: GgmlType::F32,
            addr: 0,
            rb: 0,
        };
        DffnW {
            gate: z,
            up: z,
            down: z,
            down_lora: None,
        }
    }

    pub fn from_weights(w: &DeviceWeights, il: usize) -> DffnW {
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
        DffnW {
            gate: mat("ffn_gate.weight", &[5120, 17_408]),
            up: mat("ffn_up.weight", &[5120, 17_408]),
            down: mat("ffn_down.weight", &[17_408, 5120]),
            down_lora: crate::lora::dense(w, &format!("blk.{il}.ffn_down.weight"), 17_408, 5120),
        }
    }
}

impl crate::moe::MoeW {
    /// Zero weights for the absent MTP block of the `qwen35moe` path (never recorded).
    pub fn absent() -> crate::moe::MoeW {
        let z = crate::moe::Mat {
            ty: GgmlType::F32,
            addr: 0,
            stride: 0,
            rb: 0,
        };
        crate::moe::MoeW {
            router: z,
            gate: z,
            up: z,
            down: z,
            sh_gate_inp: z,
            sh_gate: z,
            sh_up: z,
            sh_down: z,
            down_lora: None,
            sh_lora: None,
            down_host: false,
            gu_host: false,
        }
    }
}

impl AttnW {
    /// The `qwen35moe` attention layer: `attn_q` (q | gate interleaved per head), `attn_k`, `attn_v`,
    /// `attn_output` and the two norms — and no indexer tensors, so `iq` / `ik` / `iq_norm` /
    /// `ik_norm` are zero and [`AttnW::dense`] is set.
    pub fn from_q35(w: &DeviceWeights, il: usize) -> AttnW {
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
            q_norm: f32t("attn_q_norm.weight", 256),
            k_norm: f32t("attn_k_norm.weight", 256),
            iq_norm: 0,
            ik_norm: 0,
            dense: true,
        }
    }
}
