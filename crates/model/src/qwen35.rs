//! Qwen3.6-35B-A3B (`qwen35moe`) weight views (TODO QM1, `research/13-qwen35moe-spec.md`).
//!
//! The same skeleton as `qwen4exp` minus hyper-connections, PLE and the indexer: a plain 2048-wide
//! residual, dense full attention, and no MTP block in the UD files. Kept as parallel types instead
//! of optionals on [`Weights`], so nothing the Qwen4 engine path compiles against changes.
//!
//! - `blk.N.attn_qkv.weight` [8192 rows] = q 0..2048 | k 2048..4096 | v 4096..8192 (GDN layers);
//!   `blk.N.attn_gate.weight` [4096 rows] is the GDN output gate (qwen4exp fuses both into
//!   `attn_qkv_gate` [12288]).
//! - `blk.N.ssm_alpha.weight` / `blk.N.ssm_beta.weight` are separate [32 rows] (qwen4exp fuses
//!   `ssm_beta_alpha` [64 rows]).
//! - Attention layers carry `attn_q.weight` [8192 rows], interleaved per head exactly like
//!   [`Attn::q_gate`] (`q` of head h = rows 512h..512h+256, gate = 512h+256..512h+512), plus
//!   separate `attn_k` / `attn_v` [512 rows]; no indexer tensors exist.

use super::*;
use crate::load::{get, moe};

#[derive(Debug, Clone)]
pub struct Q35Gdn {
    pub q: View,       // 2048 × 2048
    pub k: View,       // 2048 × 2048
    pub v: View,       // 4096 × 2048
    pub qkv: View,     // the three above, contiguous (8192 rows)
    pub z: View,       // 4096 × 2048 output gate
    pub beta: View,    // 32 × 2048
    pub alpha: View,   // 32 × 2048
    pub conv1d: View,  // [4, 8192]: w[k, ch] = flat[k + 4 ch]
    pub dt_bias: View, // [32]
    pub a: View,       // [32] = -exp(A_log)
    pub norm: View,    // [128]
    pub out: View,     // 2048 × 4096
}

#[derive(Debug, Clone)]
pub struct Q35Attn {
    pub q_gate: View, // 8192 × 2048, interleaved per head (see module doc)
    pub k: View,      // 512 × 2048
    pub v: View,      // 512 × 2048
    pub out: View,    // 2048 × 4096
    pub q_norm: View, // [256]
    pub k_norm: View, // [256]
}
impl Q35Attn {
    pub fn q_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h, 256)
    }
    pub fn gate_head(&self, h: u64) -> View {
        self.q_gate.sub(512 * h + 256, 256)
    }
}

// Built once per layer at load; the size difference never moves.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
pub enum Q35Mixer {
    Gdn(Q35Gdn),
    Attn(Q35Attn),
}

pub struct Q35Layer {
    pub il: usize,
    pub attn_norm: View, // [2048] input norm of the mixer
    pub post_norm: View, // [2048] norm between mixer and FFN (qwen4exp's HC norms replace this)
    pub mixer: Q35Mixer,
    pub moe: Moe,
}

pub struct Qwen35Weights {
    pub model: Model,
    pub cfg: Config,
    pub token_embd: View,
    pub output_norm: View,
    pub output: View,
    pub layers: Vec<Q35Layer>,
}

fn shape(v: &View, rows: u64, cols: u64, what: &str) -> Result<()> {
    if v.rows != rows || v.cols() != cols {
        return Err(Error(format!(
            "{what}: {rows}×{cols} expected, got {}×{}",
            v.rows,
            v.cols()
        )));
    }
    Ok(())
}

fn layer(m: &Model, cfg: &Config, il: usize) -> Result<Q35Layer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let mixer = if cfg.is_recurrent(il) {
        let qkv = get(m, &p("attn_qkv.weight"))?;
        shape(&qkv, 8192, 2048, &format!("blk.{il}.attn_qkv"))?;
        let z = get(m, &p("attn_gate.weight"))?;
        shape(&z, 4096, 2048, &format!("blk.{il}.attn_gate"))?;
        let beta = get(m, &p("ssm_beta.weight"))?;
        let alpha = get(m, &p("ssm_alpha.weight"))?;
        shape(&beta, 32, 2048, &format!("blk.{il}.ssm_beta"))?;
        shape(&alpha, 32, 2048, &format!("blk.{il}.ssm_alpha"))?;
        Q35Mixer::Gdn(Q35Gdn {
            q: qkv.sub(0, 2048),
            k: qkv.sub(2048, 2048),
            v: qkv.sub(4096, 4096),
            qkv,
            z,
            beta,
            alpha,
            conv1d: get(m, &p("ssm_conv1d.weight"))?,
            dt_bias: get(m, &p("ssm_dt.bias"))?,
            a: get(m, &p("ssm_a"))?,
            norm: get(m, &p("ssm_norm.weight"))?,
            out: get(m, &p("ssm_out.weight"))?,
        })
    } else {
        let a = |s: &str| get(m, &p(s));
        Q35Mixer::Attn(Q35Attn {
            q_gate: a("attn_q.weight")?,
            k: a("attn_k.weight")?,
            v: a("attn_v.weight")?,
            out: a("attn_output.weight")?,
            q_norm: a("attn_q_norm.weight")?,
            k_norm: a("attn_k_norm.weight")?,
        })
    };
    Ok(Q35Layer {
        il,
        attn_norm: get(m, &p("attn_norm.weight"))?,
        post_norm: get(m, &p("post_attention_norm.weight"))?,
        mixer,
        moe: moe(m, il)?,
    })
}

pub fn open(path: impl AsRef<std::path::Path>) -> Result<Qwen35Weights> {
    from_gguf(Model::open(path)?)
}

pub fn from_gguf(model: Model) -> Result<Qwen35Weights> {
    let cfg = Config::from_gguf(&model)?;
    if cfg.arch != Arch::Qwen35Moe {
        return Err(Error(format!(
            "expected qwen35moe, got {}",
            cfg.arch.prefix()
        )));
    }
    if cfg.has_mtp() {
        return Err(Error(
            "MTP blocks are not served yet (TODO QM4); use a UD file without nextn".into(),
        ));
    }
    let layers: Vec<Q35Layer> = (0..cfg.n_layer)
        .map(|il| layer(&model, &cfg, il))
        .collect::<Result<Vec<_>>>()?;
    let w = Qwen35Weights {
        token_embd: get(&model, "token_embd.weight")?,
        output_norm: get(&model, "output_norm.weight")?,
        output: get(&model, "output.weight")?,
        layers,
        cfg,
        model,
    };
    // every tensor in the file is referenced by some view, and nothing else
    let mut refd: std::collections::BTreeSet<String> = Default::default();
    for l in &w.layers {
        refd.insert(l.attn_norm.t.name.clone());
        refd.insert(l.post_norm.t.name.clone());
        match &l.mixer {
            Q35Mixer::Gdn(g) => {
                for v in [
                    &g.qkv, &g.z, &g.beta, &g.alpha, &g.conv1d, &g.dt_bias, &g.a, &g.norm, &g.out,
                ] {
                    refd.insert(v.t.name.clone());
                }
            }
            Q35Mixer::Attn(a) => {
                for v in [&a.q_gate, &a.k, &a.v, &a.out, &a.q_norm, &a.k_norm] {
                    refd.insert(v.t.name.clone());
                }
            }
        }
        for v in [
            &l.moe.router,
            &l.moe.sh_gate_inp,
            &l.moe.sh_gate,
            &l.moe.sh_up,
            &l.moe.sh_down,
        ] {
            refd.insert(v.t.name.clone());
        }
        for e in [&l.moe.gate, &l.moe.up, &l.moe.down] {
            refd.insert(e.t.name.clone());
        }
    }
    for v in [&w.token_embd, &w.output_norm, &w.output] {
        refd.insert(v.t.name.clone());
    }
    let all: std::collections::BTreeSet<String> =
        w.model.tensors().iter().map(|t| t.name.clone()).collect();
    let missing: Vec<_> = all.difference(&refd).collect();
    let extra: Vec<_> = refd.difference(&all).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error(format!(
            "tensor coverage: missing {missing:?}, extra {extra:?}"
        )));
    }
    Ok(w)
}

// ---- AREX-2 (`qwen35` dense, TODO AR) ----------------------------------------
//
// The same skeleton as `qwen35moe` minus MoE: the GDN and dense-attention view bundles are
// reused as-is (the per-head interleave of [`Q35Attn::q_head`] is 2 × 256 rows here too); the
// FFN is one dense SwiGLU stack per layer. Widths come from the config, not from constants:
// n_embd 5120, GDN key dim 16 × 128, inner 6144, rank 48, FF 17408, 24 ÷ 4 heads × 256.

pub struct Q35DFFN {
    pub gate: View, // 5120 × 17408
    pub up: View,   // 5120 × 17408
    pub down: View, // 17408 × 5120
}

pub struct Q35DLayer {
    pub il: usize,
    pub attn_norm: View, // [5120]
    pub post_norm: View, // [5120]
    pub mixer: Q35Mixer,
    pub ffn: Q35DFFN,
}

pub struct Qwen35DenseWeights {
    pub model: Model,
    pub cfg: Config,
    pub token_embd: View,
    pub output_norm: View,
    pub output: View,
    pub layers: Vec<Q35DLayer>,
}

fn dlayer(m: &Model, cfg: &Config, il: usize) -> Result<Q35DLayer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let d = cfg.n_embd as u64;
    let key_dim = (cfg.ssm_state * cfg.ssm_groups) as u64;
    let inner = cfg.ssm_inner as u64;
    let rank = cfg.ssm_dt_rank as u64;
    let ffn = cfg.ffn as u64;
    let nh = cfg.n_head as u64;
    let nkv = cfg.n_head_kv as u64;
    let hd = cfg.head_dim as u64;
    let mixer = if cfg.is_recurrent(il) {
        let qkv = get(m, &p("attn_qkv.weight"))?;
        shape(&qkv, 2 * key_dim + inner, d, &format!("blk.{il}.attn_qkv"))?;
        let z = get(m, &p("attn_gate.weight"))?;
        shape(&z, inner, d, &format!("blk.{il}.attn_gate"))?;
        let beta = get(m, &p("ssm_beta.weight"))?;
        let alpha = get(m, &p("ssm_alpha.weight"))?;
        shape(&beta, rank, d, &format!("blk.{il}.ssm_beta"))?;
        shape(&alpha, rank, d, &format!("blk.{il}.ssm_alpha"))?;
        Q35Mixer::Gdn(Q35Gdn {
            q: qkv.sub(0, key_dim),
            k: qkv.sub(key_dim, key_dim),
            v: qkv.sub(2 * key_dim, inner),
            qkv,
            z,
            beta,
            alpha,
            conv1d: get(m, &p("ssm_conv1d.weight"))?,
            dt_bias: get(m, &p("ssm_dt.bias"))?,
            a: get(m, &p("ssm_a"))?,
            norm: get(m, &p("ssm_norm.weight"))?,
            out: get(m, &p("ssm_out.weight"))?,
        })
    } else {
        let a = |s: &str| get(m, &p(s));
        let q_gate = a("attn_q.weight")?;
        shape(&q_gate, 2 * nh * hd, d, &format!("blk.{il}.attn_q"))?;
        let k = a("attn_k.weight")?;
        let v = a("attn_v.weight")?;
        shape(&k, nkv * hd, d, &format!("blk.{il}.attn_k"))?;
        shape(&v, nkv * hd, d, &format!("blk.{il}.attn_v"))?;
        Q35Mixer::Attn(Q35Attn {
            q_gate,
            k,
            v,
            out: a("attn_output.weight")?,
            q_norm: a("attn_q_norm.weight")?,
            k_norm: a("attn_k_norm.weight")?,
        })
    };
    Ok(Q35DLayer {
        il,
        attn_norm: get(m, &p("attn_norm.weight"))?,
        post_norm: get(m, &p("post_attention_norm.weight"))?,
        mixer,
        ffn: {
            let gate = get(m, &p("ffn_gate.weight"))?;
            let up = get(m, &p("ffn_up.weight"))?;
            let down = get(m, &p("ffn_down.weight"))?;
            shape(&gate, ffn, d, &format!("blk.{il}.ffn_gate"))?;
            shape(&up, ffn, d, &format!("blk.{il}.ffn_up"))?;
            shape(&down, d, ffn, &format!("blk.{il}.ffn_down"))?;
            Q35DFFN { gate, up, down }
        },
    })
}

pub fn open_dense(path: impl AsRef<std::path::Path>) -> Result<Qwen35DenseWeights> {
    dense_from_gguf(Model::open(path)?)
}

pub fn dense_from_gguf(model: Model) -> Result<Qwen35DenseWeights> {
    let cfg = Config::from_gguf(&model)?;
    if cfg.arch != Arch::Qwen35Dense {
        return Err(Error(format!("expected qwen35, got {}", cfg.arch.prefix())));
    }
    if cfg.has_mtp() {
        return Err(Error(
            "MTP sidecars are draft inputs (TODO AR3), not standalone dense weights".into(),
        ));
    }
    let layers: Vec<Q35DLayer> = (0..cfg.n_layer)
        .map(|il| dlayer(&model, &cfg, il))
        .collect::<Result<Vec<_>>>()?;
    let w = Qwen35DenseWeights {
        token_embd: get(&model, "token_embd.weight")?,
        output_norm: get(&model, "output_norm.weight")?,
        output: get(&model, "output.weight")?,
        layers,
        cfg,
        model,
    };
    // every tensor in the file is referenced by some view, and nothing else
    let mut refd: std::collections::BTreeSet<String> = Default::default();
    for l in &w.layers {
        refd.insert(l.attn_norm.t.name.clone());
        refd.insert(l.post_norm.t.name.clone());
        match &l.mixer {
            Q35Mixer::Gdn(g) => {
                for v in [
                    &g.qkv, &g.z, &g.beta, &g.alpha, &g.conv1d, &g.dt_bias, &g.a, &g.norm, &g.out,
                ] {
                    refd.insert(v.t.name.clone());
                }
            }
            Q35Mixer::Attn(a) => {
                for v in [&a.q_gate, &a.k, &a.v, &a.out, &a.q_norm, &a.k_norm] {
                    refd.insert(v.t.name.clone());
                }
            }
        }
        for v in [&l.ffn.gate, &l.ffn.up, &l.ffn.down] {
            refd.insert(v.t.name.clone());
        }
    }
    for v in [&w.token_embd, &w.output_norm, &w.output] {
        refd.insert(v.t.name.clone());
    }
    let all: std::collections::BTreeSet<String> =
        w.model.tensors().iter().map(|t| t.name.clone()).collect();
    let missing: Vec<_> = all.difference(&refd).collect();
    let extra: Vec<_> = refd.difference(&all).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(Error(format!(
            "tensor coverage: missing {missing:?}, extra {extra:?}"
        )));
    }
    Ok(w)
}
