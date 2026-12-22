//! Muse Glimmer 1.5-30B (`muse-glimmer`) weight views (MG1, `todo/2026-12-22-muse-glimmer.md`).
//!
//! A second architecture, parallel to `qwen35.rs`: a dense all-attention stack — no GDN, MoE,
//! PLE, indexer or hyper-connections. Inspection-only for now: `from_gguf` builds the view set
//! and proves tensor-coverage exactness, but no GPU path reads it yet (MG3+).
//!
//! Per block (14 tensors, MG0-verified): separate `attn_q` / `attn_k` / `attn_v` /
//! `attn_gate` / `attn_output` projections, per-head `attn_q_norm` / `attn_k_norm` (the
//! `qk_scale_factor` is absorbed into these vectors), the four RMS norms
//! (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`), and a dense SwiGLU FFN.
//! All quantized tensors are Q4_K, all norms F32; anything else is rejected.

use super::*;
use crate::load::get;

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

fn want_ty(v: &View, want: GgmlType, what: &str) -> Result<()> {
    if v.ty() != want {
        return Err(Error(format!(
            "{what}: {want:?} expected, got {:?}",
            v.ty()
        )));
    }
    Ok(())
}

pub struct GlimmerFfn {
    pub gate: View, // [ffn × n_embd]
    pub up: View,   // [ffn × n_embd]
    pub down: View, // [n_embd × ffn]
}

pub struct GlimmerLayer {
    pub il: usize,
    pub attn_norm: View,           // [n_embd], pre-attention, eps 1e-5
    pub post_attention_norm: View, // [n_embd], post-residual, eps 1e-8
    pub ffn_norm: View,            // [n_embd], pre-FFN, eps 1e-5
    pub post_ffw_norm: View,       // [n_embd], post-residual, eps 1e-8
    pub q: View,                   // [n_head × head_dim × n_embd]
    pub k: View,                   // [n_head_kv × head_dim × n_embd]
    pub v: View,                   // [n_head_kv × val_dim × n_embd]
    pub gate: View,                // [n_head × head_dim × n_embd], sigmoid before attn_output
    pub q_norm: View,              // [head_dim]
    pub k_norm: View,              // [head_dim]
    pub attn_output: View,         // [n_embd × n_head × head_dim]
    pub ffn: GlimmerFfn,
}

pub struct GlimmerWeights {
    pub model: Model,
    pub cfg: Config,
    pub token_embd: View,  // [vocab × n_embd]
    pub output_norm: View, // [n_embd]
    pub output: View,      // [vocab × n_embd], untied head
    pub layers: Vec<GlimmerLayer>,
}

fn glayer(m: &Model, cfg: &Config, il: usize) -> Result<GlimmerLayer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let d = cfg.n_embd as u64;
    let q_rows = cfg.n_head as u64 * cfg.head_dim as u64;
    let kv_rows = cfg.n_head_kv as u64 * cfg.head_dim as u64;
    let ffn = cfg.ffn as u64;

    let attn_norm = get(m, &p("attn_norm.weight"))?;
    shape(&attn_norm, 1, d, &format!("blk.{il}.attn_norm"))?;
    want_ty(&attn_norm, GgmlType::F32, &format!("blk.{il}.attn_norm"))?;
    let post_attention_norm = get(m, &p("post_attention_norm.weight"))?;
    shape(
        &post_attention_norm,
        1,
        d,
        &format!("blk.{il}.post_attention_norm"),
    )?;
    want_ty(
        &post_attention_norm,
        GgmlType::F32,
        &format!("blk.{il}.post_attention_norm"),
    )?;
    let ffn_norm = get(m, &p("ffn_norm.weight"))?;
    shape(&ffn_norm, 1, d, &format!("blk.{il}.ffn_norm"))?;
    want_ty(&ffn_norm, GgmlType::F32, &format!("blk.{il}.ffn_norm"))?;
    let post_ffw_norm = get(m, &p("post_ffw_norm.weight"))?;
    shape(&post_ffw_norm, 1, d, &format!("blk.{il}.post_ffw_norm"))?;
    want_ty(
        &post_ffw_norm,
        GgmlType::F32,
        &format!("blk.{il}.post_ffw_norm"),
    )?;

    let q = get(m, &p("attn_q.weight"))?;
    shape(&q, q_rows, d, &format!("blk.{il}.attn_q"))?;
    want_ty(&q, GgmlType::Q4_K, &format!("blk.{il}.attn_q"))?;
    let k = get(m, &p("attn_k.weight"))?;
    shape(&k, kv_rows, d, &format!("blk.{il}.attn_k"))?;
    want_ty(&k, GgmlType::Q4_K, &format!("blk.{il}.attn_k"))?;
    let v = get(m, &p("attn_v.weight"))?;
    shape(&v, kv_rows, d, &format!("blk.{il}.attn_v"))?;
    want_ty(&v, GgmlType::Q4_K, &format!("blk.{il}.attn_v"))?;
    let gate = get(m, &p("attn_gate.weight"))?;
    shape(&gate, q_rows, d, &format!("blk.{il}.attn_gate"))?;
    want_ty(&gate, GgmlType::Q4_K, &format!("blk.{il}.attn_gate"))?;
    let q_norm = get(m, &p("attn_q_norm.weight"))?;
    shape(
        &q_norm,
        1,
        cfg.head_dim as u64,
        &format!("blk.{il}.attn_q_norm"),
    )?;
    want_ty(&q_norm, GgmlType::F32, &format!("blk.{il}.attn_q_norm"))?;
    let k_norm = get(m, &p("attn_k_norm.weight"))?;
    shape(
        &k_norm,
        1,
        cfg.head_dim as u64,
        &format!("blk.{il}.attn_k_norm"),
    )?;
    want_ty(&k_norm, GgmlType::F32, &format!("blk.{il}.attn_k_norm"))?;
    let attn_output = get(m, &p("attn_output.weight"))?;
    shape(&attn_output, d, q_rows, &format!("blk.{il}.attn_output"))?;
    want_ty(
        &attn_output,
        GgmlType::Q4_K,
        &format!("blk.{il}.attn_output"),
    )?;

    let ff_gate = get(m, &p("ffn_gate.weight"))?;
    shape(&ff_gate, ffn, d, &format!("blk.{il}.ffn_gate"))?;
    want_ty(&ff_gate, GgmlType::Q4_K, &format!("blk.{il}.ffn_gate"))?;
    let ff_up = get(m, &p("ffn_up.weight"))?;
    shape(&ff_up, ffn, d, &format!("blk.{il}.ffn_up"))?;
    want_ty(&ff_up, GgmlType::Q4_K, &format!("blk.{il}.ffn_up"))?;
    let ff_down = get(m, &p("ffn_down.weight"))?;
    shape(&ff_down, d, ffn, &format!("blk.{il}.ffn_down"))?;
    want_ty(&ff_down, GgmlType::Q4_K, &format!("blk.{il}.ffn_down"))?;

    Ok(GlimmerLayer {
        il,
        attn_norm,
        post_attention_norm,
        ffn_norm,
        post_ffw_norm,
        q,
        k,
        v,
        gate,
        q_norm,
        k_norm,
        attn_output,
        ffn: GlimmerFfn {
            gate: ff_gate,
            up: ff_up,
            down: ff_down,
        },
    })
}

pub fn open(path: impl AsRef<std::path::Path>) -> Result<GlimmerWeights> {
    from_gguf(Model::open(path)?)
}

pub fn from_gguf(model: Model) -> Result<GlimmerWeights> {
    let cfg = Config::from_gguf(&model)?;
    if cfg.arch != Arch::MuseGlimmer {
        return Err(Error(format!(
            "expected muse-glimmer, got {}",
            cfg.arch.prefix()
        )));
    }
    if cfg.has_mtp() {
        return Err(Error(
            "muse-glimmer files carry no MTP block; unexpected nextn metadata".into(),
        ));
    }
    let layers: Vec<GlimmerLayer> = (0..cfg.n_layer)
        .map(|il| glayer(&model, &cfg, il))
        .collect::<Result<Vec<_>>>()?;

    let token_embd = get(&model, "token_embd.weight")?;
    shape(
        &token_embd,
        cfg.vocab as u64,
        cfg.n_embd as u64,
        "token_embd",
    )?;
    want_ty(&token_embd, GgmlType::Q4_K, "token_embd")?;
    let output_norm = get(&model, "output_norm.weight")?;
    shape(&output_norm, 1, cfg.n_embd as u64, "output_norm")?;
    want_ty(&output_norm, GgmlType::F32, "output_norm")?;
    let output = get(&model, "output.weight")?;
    shape(&output, cfg.vocab as u64, cfg.n_embd as u64, "output")?;
    want_ty(&output, GgmlType::Q4_K, "output")?;

    let w = GlimmerWeights {
        model,
        cfg,
        token_embd,
        output_norm,
        output,
        layers,
    };
    // every tensor in the file is referenced by some view, and nothing else
    let mut refd: std::collections::BTreeSet<String> = Default::default();
    for l in &w.layers {
        for v in [
            &l.attn_norm,
            &l.post_attention_norm,
            &l.ffn_norm,
            &l.post_ffw_norm,
            &l.q,
            &l.k,
            &l.v,
            &l.gate,
            &l.q_norm,
            &l.k_norm,
            &l.attn_output,
            &l.ffn.gate,
            &l.ffn.up,
            &l.ffn.down,
        ] {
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
