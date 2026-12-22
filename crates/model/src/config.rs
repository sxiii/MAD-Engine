//! Hyperparameters read from the GGUF metadata.
//!
//! Four GGUF architectures are recognised, each with its own expected shape (the engine is not
//! general): `qwen4exp` (Qwen4-35B-A3B: hyper-connections, PLE, sparse-attention indexer, MTP
//! block), `qwen35moe` (Qwen3.6-35B-A3B: no hyper-connections, no PLE, no indexer, and the
//! UD-IQ4_XS file carries no MTP block), `qwen35` (AREX-2 dense) and `muse-glimmer`
//! (Muse Glimmer 1.5-30B: dense all-attention, SWA/global pattern, no GDN/MoE/PLE/indexer).
//! Anything else fails loudly.

use super::*;

/// The GGUF architectures this crate can read. The GPU engine currently serves only
/// [`Arch::Qwen4Exp`]; [`Arch::Qwen35Moe`], [`Arch::Qwen35Dense`] and [`Arch::MuseGlimmer`]
/// parse so the CLI and tooling can inspect them, and [`Weights::from_gguf`] refuses them until
/// their engine ports land (TODO QM / AR / MG sections).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    Qwen4Exp,
    Qwen35Moe,
    /// Dense Qwen3.8-27B family (`qwen35`): AREX-2 (BAAI) — GDN + full-attention hybrid with a
    /// dense FFN, no MoE, no PLE, no indexer, no hyper-connections, and no MTP block in the file.
    Qwen35Dense,
    /// Muse Glimmer 1.5-30B (`muse-glimmer`): dense all-attention, 52 layers, 3 local
    /// SWA-2048 + 1 global pattern, gated attention, QK-norm, RoPE on local layers only,
    /// SwiGLU FFN, logit softcap. No GDN, MoE, PLE, indexer, hyper-connections or MTP block.
    MuseGlimmer,
}

impl Arch {
    pub fn prefix(self) -> &'static str {
        match self {
            Arch::Qwen4Exp => "qwen4exp",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen35Dense => "qwen35",
            Arch::MuseGlimmer => "muse-glimmer",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub n_embd: usize,        // 2048
    pub n_layer: usize,       // 40 trunk layers
    pub n_layer_total: usize, // 41 incl. MTP block (qwen4exp); 40 without one (qwen35moe)
    pub n_head: usize,        // 16
    pub n_head_kv: usize,     // 2
    pub head_dim: usize,      // 256 (key and value length)
    pub val_dim: usize,       // value length (== head_dim for every arch parsed here)
    pub rope_dims: usize,     // 64
    pub rope_sections: [usize; 4],
    pub rope_freq_base: f64,
    pub rms_eps: f32,
    pub n_expert: usize,      // 256
    pub n_expert_used: usize, // 8
    pub expert_ff: usize,     // 512
    pub shared_ff: usize,     // 512
    /// Plain `feed_forward_length` (dense FFN width); 0 for the MoE files, 17408 for AREX-2.
    pub ffn: usize,
    pub ssm_conv_kernel: usize,     // 4
    pub ssm_state: usize,           // 128 (head dim of the delta net)
    pub ssm_groups: usize,          // 16 key heads
    pub ssm_dt_rank: usize,         // 32 value heads
    pub ssm_inner: usize,           // 4096
    pub hc: usize,                  // 4 hyper-connection streams (1 = none, qwen35moe)
    pub hc_rank: usize,             // 256 (0 when hc == 1)
    pub idx_heads: usize,           // 4 (0 = no sparse-attention indexer, qwen35moe)
    pub idx_head_dim: usize,        // 128
    pub idx_top_k: usize,           // 2048
    pub compress_ratio: usize,      // 4 (0 = no K/V compression)
    pub recurrent: Vec<bool>,       // per trunk layer
    pub ple_layer: usize,           // 1 (0 = no PLE)
    pub ple_ngram: usize,           // 3
    pub ple_heads_per_ngram: usize, // 8
    pub ple_conv_kernel: usize,     // 4
    pub ple_dim: usize,             // 128
    pub ple_eos: u32,
    pub ple_image: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab: Vec<u64>,
    /// MAD-FWSP: multiplicative scale of the LFO n-gram table (`ngram_embedding.
    /// weight_scale`, 1.875); 1.0 for every other layout. Applied after AQ decode.
    pub ple_global_scale: f32,
    pub vocab: usize, // 248320
    pub eos: u32,
    pub pad: u32,
    pub context_train: usize,
    // Muse Glimmer only (0 / empty / neutral defaults for the other arches):
    pub sliding_window: usize,   // 2048 (0 = no sliding window)
    pub swa_pattern: Vec<bool>,  // per trunk layer: true = local (SWA + RoPE), false = global
    pub rope_freq_base_swa: f64, // SWA-layer RoPE base (== rope_freq_base unless set)
    pub logit_softcap: f64,      // final-logit tanh softcap (0 = none)
    pub logit_scale: f64,        // output scale before the softcap (1.0 = none)
    pub post_norm_eps: f32,      // post-residual norm eps (1e-8; pre-norms use rms_eps)
}

impl Config {
    /// Hyper-connections (residual stream mixer) exist only on `qwen4exp`.
    pub fn has_hc(&self) -> bool {
        self.hc > 1
    }
    /// Per-layer embeddings / n-gram PLE exist only on `qwen4exp`.
    pub fn has_ple(&self) -> bool {
        self.ple_layer != 0
    }
    /// The sparse-attention indexer exists only on `qwen4exp`.
    pub fn has_indexer(&self) -> bool {
        self.idx_top_k != 0
    }
    /// A next-token (MTP) draft block exists only when the file carries one.
    pub fn has_mtp(&self) -> bool {
        self.n_layer_total != self.n_layer
    }
}

fn ints(m: &Model, k: &str) -> Result<Vec<u64>> {
    m.kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| Error(format!("{k}: non-integer"))))
        .collect()
}

impl Config {
    pub fn from_gguf(m: &Model) -> Result<Config> {
        let arch = match m.kv_str("general.architecture")? {
            "qwen4exp" => Arch::Qwen4Exp,
            "qwen35moe" => Arch::Qwen35Moe,
            "qwen35" => Arch::Qwen35Dense,
            "muse-glimmer" => Arch::MuseGlimmer,
            other => {
                return Err(Error(format!(
                    "architecture {other}, expected qwen4exp, qwen35moe, qwen35 or muse-glimmer"
                )));
            }
        };
        let p = arch.prefix();
        // Muse Glimmer has none of the qwen metadata this parser reads next
        // (no `rope.dimension_sections`, no expert / SSM / PLE keys, no `nextn`);
        // it gets its own parser so the qwen paths stay untouched.
        if arch == Arch::MuseGlimmer {
            return Config::from_gguf_glimmer(m, p);
        }
        let a = |k: &str| m.kv_u64(&format!("{p}.{k}"));
        let block_count = a("block_count")? as usize;
        // The UD files of qwen35moe carry no draft block; qwen4exp always has exactly one.
        let nextn = match a("nextn_predict_layers") {
            Ok(v) => v as usize,
            // The qwen35moe UD files and the AREX-2 release carry no draft block.
            Err(_) if matches!(arch, Arch::Qwen35Moe | Arch::Qwen35Dense) => 0,
            Err(e) => return Err(e.into()),
        };
        let n_layer_total = block_count;
        let rec = match m.kv(&format!("{p}.attention.recurrent_layers")) {
            Some(v) => v
                .as_array()
                .ok_or_else(|| Error("recurrent_layers is not an array".into()))?
                .iter()
                .map(|v| v.as_bool().unwrap_or(false))
                .collect::<Vec<bool>>(),
            None => {
                // qwen35moe has no bool array: the pattern comes from full_attention_interval.
                let interval = a("full_attention_interval")? as usize;
                if interval == 0 {
                    return Err(Error(
                        "missing recurrent_layers and full_attention_interval".into(),
                    ));
                }
                (0..n_layer_total)
                    .map(|il| (il + 1) % interval != 0)
                    .collect()
            }
        };
        let sec = ints(m, &format!("{p}.rope.dimension_sections"))?;
        let ple_layers: Vec<u64> = m
            .kv(&format!("{p}.ple.layers"))
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| {
                        v.as_u64()
                            .ok_or_else(|| Error("ple.layers: non-integer".into()))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let cr: Vec<u64> = m
            .kv(&format!("{p}.attention.compress_ratios"))
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .map(|v| {
                        v.as_u64()
                            .ok_or_else(|| Error("compress_ratios: non-integer".into()))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        if nextn > n_layer_total
            || rec.len() < n_layer_total - nextn
            || sec.len() != 4
            || (!ple_layers.is_empty() && ple_layers.len() != 1)
        {
            return Err(Error("invalid layer, RoPE or PLE metadata".into()));
        }
        // Optional-subsystem defaults: 0 / empty means "not in this file".
        let opt = |k: &str| a(k).map(|v| v as usize).unwrap_or(0);
        let opt_arr = |k: &str| -> Vec<u64> {
            m.kv(&format!("{p}.{k}"))
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
                .unwrap_or_default()
        };
        let c = Config {
            arch,
            n_embd: a("embedding_length")? as usize,
            n_layer: n_layer_total - nextn,
            n_layer_total,
            n_head: a("attention.head_count")? as usize,
            n_head_kv: a("attention.head_count_kv")? as usize,
            head_dim: a("attention.key_length")? as usize,
            val_dim: a("attention.key_length")? as usize,
            rope_dims: a("rope.dimension_count")? as usize,
            rope_sections: [
                sec[0] as usize,
                sec[1] as usize,
                sec[2] as usize,
                sec[3] as usize,
            ],
            rope_freq_base: m.kv_f64(&format!("{p}.rope.freq_base"))?,
            rms_eps: m.kv_f64(&format!("{p}.attention.layer_norm_rms_epsilon"))? as f32,
            // AREX-2 (`qwen35`) is dense: no expert keys in the file, its FFN width is the
            // plain `feed_forward_length`.
            n_expert: if arch == Arch::Qwen35Dense {
                0
            } else {
                a("expert_count")? as usize
            },
            n_expert_used: if arch == Arch::Qwen35Dense {
                0
            } else {
                a("expert_used_count")? as usize
            },
            expert_ff: if arch == Arch::Qwen35Dense {
                0
            } else {
                a("expert_feed_forward_length")? as usize
            },
            shared_ff: if arch == Arch::Qwen35Dense {
                0
            } else {
                a("expert_shared_feed_forward_length")? as usize
            },
            ffn: opt("feed_forward_length"),
            ssm_conv_kernel: opt("ssm.conv_kernel"),
            ssm_state: opt("ssm.state_size"),
            ssm_groups: opt("ssm.group_count"),
            ssm_dt_rank: opt("ssm.time_step_rank"),
            ssm_inner: opt("ssm.inner_size"),
            hc: opt("hyper_connection.count").max(
                if matches!(arch, Arch::Qwen35Moe | Arch::Qwen35Dense) {
                    1
                } else {
                    0
                },
            ),
            hc_rank: opt("hyper_connection.low_rank"),
            idx_heads: opt("attention.indexer.head_count"),
            idx_head_dim: opt("attention.indexer.key_length"),
            idx_top_k: opt("attention.indexer.top_k"),
            compress_ratio: cr.iter().copied().find(|&v| v != 0).unwrap_or(0) as usize,
            recurrent: rec[..n_layer_total - nextn].to_vec(),
            ple_layer: ple_layers.first().copied().unwrap_or(0) as usize,
            ple_ngram: opt("ple.ngram_size"),
            ple_heads_per_ngram: opt("ple.heads_per_ngram"),
            ple_conv_kernel: opt("ple.conv_kernel"),
            ple_dim: opt("embedding_length_per_layer_input"),
            ple_eos: opt("ple.eos_token_id") as u32,
            ple_image: opt("ple.image_token_id") as u32,
            ple_multipliers: opt_arr("ple.layer_multipliers"),
            ple_head_offsets: opt_arr("ple.head_offsets"),
            ple_head_vocab: opt_arr("ple.head_vocab_sizes"),
            ple_global_scale: m
                .kv("mad.ple.global_scale")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            vocab: m
                .kv("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            eos: m.kv_u64("tokenizer.ggml.eos_token_id")? as u32,
            pad: m.kv_u64("tokenizer.ggml.padding_token_id")? as u32,
            context_train: a("context_length")? as usize,
            sliding_window: 0,
            swa_pattern: Vec::new(),
            rope_freq_base_swa: m.kv_f64(&format!("{p}.rope.freq_base"))?,
            logit_softcap: 0.0,
            logit_scale: 1.0,
            post_norm_eps: 1e-8,
        };
        c.check()?;
        Ok(c)
    }

    /// `muse-glimmer` (Muse Glimmer 1.5-30B): dense all-attention, SWA/global pattern.
    /// MG0-verified header facts only; every qwen-only subsystem stays at its "absent" default.
    fn from_gguf_glimmer(m: &Model, p: &str) -> Result<Config> {
        let a = |k: &str| m.kv_u64(&format!("{p}.{k}"));
        let n_layer: usize = a("block_count")? as usize;
        let head_dim: usize = a("attention.key_length")? as usize;
        let val_dim: usize = a("attention.value_length")? as usize;
        if val_dim != head_dim {
            return Err(Error(format!(
                "muse-glimmer: value_length {val_dim} != key_length {head_dim}"
            )));
        }
        let pattern = m
            .kv(&format!("{p}.attention.sliding_window_pattern"))
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("muse-glimmer.attention.sliding_window_pattern missing".into()))?
            .iter()
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| Error("sliding_window_pattern: non-boolean".into()))
            })
            .collect::<Result<Vec<bool>>>()?;
        let c = Config {
            arch: Arch::MuseGlimmer,
            n_embd: a("embedding_length")? as usize,
            n_layer,
            n_layer_total: n_layer,
            n_head: a("attention.head_count")? as usize,
            n_head_kv: a("attention.head_count_kv")? as usize,
            head_dim,
            val_dim,
            rope_dims: a("rope.dimension_count")? as usize,
            rope_sections: [0, 0, 0, 0],
            rope_freq_base: m.kv_f64(&format!("{p}.rope.freq_base"))?,
            rms_eps: m.kv_f64(&format!("{p}.attention.layer_norm_rms_epsilon"))? as f32,
            n_expert: 0,
            n_expert_used: 0,
            expert_ff: 0,
            shared_ff: 0,
            ffn: a("feed_forward_length")? as usize,
            ssm_conv_kernel: 0,
            ssm_state: 0,
            ssm_groups: 0,
            ssm_dt_rank: 0,
            ssm_inner: 0,
            hc: 1,
            hc_rank: 0,
            idx_heads: 0,
            idx_head_dim: 0,
            idx_top_k: 0,
            compress_ratio: 0,
            recurrent: Vec::new(),
            ple_layer: 0,
            ple_ngram: 0,
            ple_heads_per_ngram: 0,
            ple_conv_kernel: 0,
            ple_dim: 0,
            ple_eos: 0,
            ple_image: 0,
            ple_multipliers: Vec::new(),
            ple_head_offsets: Vec::new(),
            ple_head_vocab: Vec::new(),
            ple_global_scale: 1.0,
            vocab: m
                .kv("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            eos: m.kv_u64("tokenizer.ggml.eos_token_id")? as u32,
            pad: m.kv_u64("tokenizer.ggml.padding_token_id")? as u32,
            context_train: a("context_length")? as usize,
            sliding_window: a("attention.sliding_window")? as usize,
            swa_pattern: pattern,
            rope_freq_base_swa: m
                .kv_f64(&format!("{p}.rope.freq_base_swa"))
                .unwrap_or_else(|_| m.kv_f64(&format!("{p}.rope.freq_base")).unwrap_or(0.0)),
            logit_softcap: m.kv_f64(&format!("{p}.final_logit_softcapping"))?,
            logit_scale: m.kv_f64(&format!("{p}.logit_scale"))?,
            post_norm_eps: 1e-8,
        };
        c.check()?;
        Ok(c)
    }

    /// Exactly one Glimmer shape. Fail loudly on anything else.
    fn check_glimmer(&self) -> Result<()> {
        let expect: Vec<(&str, usize, usize)> = vec![
            ("n_embd", self.n_embd, 6656),
            ("n_layer", self.n_layer, 52),
            ("n_layer_total", self.n_layer_total, 52),
            ("n_head", self.n_head, 32),
            ("n_head_kv", self.n_head_kv, 2),
            ("head_dim", self.head_dim, 128),
            ("val_dim", self.val_dim, 128),
            ("rope_dims", self.rope_dims, 128),
            ("ffn", self.ffn, 19968),
            ("vocab", self.vocab, 202048),
            ("sliding_window", self.sliding_window, 2048),
            ("context_train", self.context_train, 1048576),
        ];
        for (k, got, want) in expect {
            if got != want {
                return Err(Error(format!(
                    "unsupported model: {k} = {got}, this engine needs {want}"
                )));
            }
        }
        if self.swa_pattern.len() != self.n_layer {
            return Err(Error(format!(
                "sliding_window_pattern has {} entries for {} layers",
                self.swa_pattern.len(),
                self.n_layer
            )));
        }
        for (i, &local) in self.swa_pattern.iter().enumerate() {
            if local != ((i + 1) % 4 != 0) {
                return Err(Error(format!(
                    "unsupported layer pattern at layer {i} (want 3 local + 1 global)"
                )));
            }
        }
        if (self.rope_freq_base - 500_000.0).abs() > 1e-6
            || (self.rope_freq_base_swa - 500_000.0).abs() > 1e-6
        {
            return Err(Error(format!(
                "unsupported rope freq base {} / swa {}, want 500000",
                self.rope_freq_base, self.rope_freq_base_swa
            )));
        }
        if (self.rms_eps - 1e-5).abs() > 1e-7 || (self.post_norm_eps - 1e-8).abs() > 1e-12 {
            return Err(Error(format!(
                "unsupported norm eps {} / post {}, want 1e-5 / 1e-8",
                self.rms_eps, self.post_norm_eps
            )));
        }
        if self.logit_softcap != 20.0 || (self.logit_scale - 0.1961161345243454).abs() > 1e-6 {
            return Err(Error(format!(
                "unsupported logit softcap {} / scale {}, want 20.0 / 0.19611613",
                self.logit_softcap, self.logit_scale
            )));
        }
        Ok(())
    }

    /// Each architecture supports exactly one shape. Fail loudly on anything else.
    fn check(&self) -> Result<()> {
        if self.arch == Arch::MuseGlimmer {
            return self.check_glimmer();
        }
        let dense = self.arch == Arch::Qwen35Dense;
        let mut expect = vec![
            ("n_embd", self.n_embd, if dense { 5120 } else { 2048 }),
            ("n_layer", self.n_layer, if dense { 64 } else { 40 }),
            ("n_head", self.n_head, if dense { 24 } else { 16 }),
            ("n_head_kv", self.n_head_kv, if dense { 4 } else { 2 }),
            ("head_dim", self.head_dim, 256),
            ("rope_dims", self.rope_dims, 64),
            ("ssm_conv_kernel", self.ssm_conv_kernel, 4),
            ("ssm_state", self.ssm_state, 128),
            ("ssm_groups", self.ssm_groups, 16),
            ("ssm_dt_rank", self.ssm_dt_rank, if dense { 48 } else { 32 }),
            ("ssm_inner", self.ssm_inner, if dense { 6144 } else { 4096 }),
            ("vocab", self.vocab, 248320),
        ];
        if dense {
            // AREX-2: dense FFN, no MoE / PLE / indexer / hyper-connections / in-file MTP.
            // n_layer_total is not pinned: the release file carries 64 blocks, while the
            // community MTP sidecars (tieubaoca) ship the same 64 trunk + one `nextn` block.
            expect.extend_from_slice(&[
                ("ffn", self.ffn, 17408),
                ("hc", self.hc, 1),
                ("hc_rank", self.hc_rank, 0),
                ("idx_top_k", self.idx_top_k, 0),
                ("compress_ratio", self.compress_ratio, 0),
                ("ple_layer", self.ple_layer, 0),
            ]);
        } else {
            expect.extend_from_slice(&[
                ("n_expert", self.n_expert, 256),
                ("n_expert_used", self.n_expert_used, 8),
                ("expert_ff", self.expert_ff, 512),
                ("shared_ff", self.shared_ff, 512),
            ]);
        }
        if self.arch == Arch::Qwen4Exp {
            expect.extend_from_slice(&[
                ("n_layer_total", self.n_layer_total, 41),
                ("hc", self.hc, 4),
                ("hc_rank", self.hc_rank, 256),
                ("idx_heads", self.idx_heads, 4),
                ("idx_head_dim", self.idx_head_dim, 128),
                ("idx_top_k", self.idx_top_k, 2048),
                ("compress_ratio", self.compress_ratio, 4),
                ("ple_layer", self.ple_layer, 1),
                ("ple_ngram", self.ple_ngram, 3),
                ("ple_heads_per_ngram", self.ple_heads_per_ngram, 8),
                ("ple_dim", self.ple_dim, 128),
            ]);
        } else if self.arch == Arch::Qwen35Moe {
            // Qwen3.6-35B-A3B: the UD file has no MTP block; an MTP-GGUF file adds it back.
            expect.push(("n_layer_total", self.n_layer_total, 40));
            expect.push(("hc", self.hc, 1));
            expect.push(("hc_rank", self.hc_rank, 0));
            expect.push(("idx_top_k", self.idx_top_k, 0));
            expect.push(("compress_ratio", self.compress_ratio, 0));
            expect.push(("ple_layer", self.ple_layer, 0));
        }
        for (k, got, want) in expect {
            if got != want {
                return Err(Error(format!(
                    "unsupported model: {k} = {got}, this engine needs {want}"
                )));
            }
        }
        for (i, &r) in self.recurrent.iter().enumerate() {
            if r != ((i + 1) % 4 != 0) {
                return Err(Error(format!("unsupported layer pattern at layer {i}")));
            }
        }
        if self.has_ple()
            && (self.ple_head_offsets.len() != 16
                || self.ple_head_vocab.len() != 16
                || self.ple_multipliers.len() != 3
                || self
                    .ple_head_offsets
                    .iter()
                    .zip(&self.ple_head_vocab)
                    .any(|(&start, &len)| {
                        len == 0
                            || start
                                .checked_add(len)
                                .is_none_or(|end| end > crate::ngram::ROWS)
                    }))
        {
            return Err(Error("unexpected PLE table geometry".into()));
        }
        Ok(())
    }

    pub fn is_recurrent(&self, il: usize) -> bool {
        il < self.n_layer && self.recurrent[il]
    }
    /// Muse Glimmer: `true` when layer `il` is a local (SWA, RoPE) layer.
    pub fn is_swa(&self, il: usize) -> bool {
        self.arch == Arch::MuseGlimmer && self.swa_pattern.get(il).copied().unwrap_or(false)
    }
    /// Muse Glimmer: RoPE applies to local layers only; global layers are NoPE.
    pub fn use_rope(&self, il: usize) -> bool {
        self.is_swa(il)
    }
}
