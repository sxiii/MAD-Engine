//! lora-conv — a PEFT safetensors LoRA adapter → a MAD-Engine adapter GGUF
//! (`adapter.type = "lora"`), the format `--lora FILE` loads.
//!
//! Reads `adapter_config.json` + `adapter_model.safetensors` (PEFT layout
//! `base_model.model.model.language_model.layers.{L}.self_attn.{q,k,v,o}_proj.lora_{A,B}.weight`),
//! converts the f32 A/B pairs to the f16 GGUF tensors the engine reads
//! (`blk.{L}.attn_{q,k,v,output}.weight.lora_a/b`; A `[k, rank]` k innermost,
//! B `[rank, rows]` rank innermost — PEFT stores `[rank, k]` / `[rows, rank]`,
//! row-major, so the engine's dims are the transpose and the bytes stay put).
//!
//! Row order: the HF checkpoint's q_proj holds the same fused per-head q|gate
//! layout as the engine's `attn_q.weight` (llama.cpp's conversion/qwen.py copies
//! the rows unchanged), so the adapter's B rows map 1:1 — no permutation.
//!
//! Run: lora-conv <dir-with-adapter-files> <out.gguf>

use anyhow::{Context, Result, bail};
use oqe_conv::Shard;
use serde_json::Value;
use std::io::Write;
use std::path::Path;

/// The engine's rank ceiling (`engine::lora`'s check).
const MAX_RANK: u64 = 32;

/// PEFT module suffix → (engine tensor stem, k, rows).
const TARGETS: &[(&str, &str, u64, u64)] = &[
    ("q_proj", "attn_q", 2048, 8192),
    ("k_proj", "attn_k", 2048, 512),
    ("v_proj", "attn_v", 2048, 512),
    ("o_proj", "attn_output", 4096, 2048),
];

/// f32 → f16 bits (round to nearest even; subnormals flush to zero), matching
/// the oracle in `crates/engine/tests/lora.rs`.
fn f16(v: f32) -> u16 {
    let b = v.to_bits();
    let (sign, exp, mant) = ((b >> 31) & 1, (b >> 23) & 0xff, b & 0x7f_ffff);
    let mut e = exp as i32 - 127;
    if e < -14 {
        return (sign as u16) << 15;
    }
    let mut m = (mant + 0x1000) >> 13;
    if m >= 0x400 {
        m = 0;
        e += 1;
    }
    ((sign << 15) | ((e as u32 + 15) << 10) | m) as u16
}

fn gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
    gguf_str(b, k);
    b.extend_from_slice(&8u32.to_le_bytes()); // STRING
    gguf_str(b, v);
}

fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
    gguf_str(b, k);
    b.extend_from_slice(&6u32.to_le_bytes()); // F32
    b.extend_from_slice(&v.to_le_bytes());
}

/// One output tensor: name, GGUF dims (dims[0] innermost), f16 bytes.
struct Out {
    name: String,
    dims: [u64; 2],
    data: Vec<u8>,
}

/// One base tensor's pair: name, A dims, B dims, A bytes, B bytes.
type Pair = (String, [u64; 2], [u64; 2], Vec<u8>, Vec<u8>);

/// The GGUF v3 directory record of one tensor at `off` bytes into the data section.
fn record(name: &str, dims: [u64; 2], off: u64) -> Vec<u8> {
    let mut b = Vec::new();
    gguf_str(&mut b, name);
    b.extend_from_slice(&2u32.to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&1u32.to_le_bytes()); // F16
    b.extend_from_slice(&off.to_le_bytes());
    b
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(dir), Some(out)) = (args.first(), args.get(1)) else {
        bail!("usage: lora-conv <adapter-dir> <out.gguf>");
    };
    let dir = Path::new(dir);
    let config: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("adapter_config.json"))?)
            .context("adapter_config.json")?;
    let r = config["r"].as_u64().context("adapter_config: r")?;
    let alpha = config["lora_alpha"]
        .as_f64()
        .context("adapter_config: lora_alpha")? as f32;
    if r == 0 || r > MAX_RANK {
        bail!("rank {r} outside 1..={MAX_RANK}");
    }
    let shard = Shard::open(&dir.join("adapter_model.safetensors"))?;
    let mut by_base: Vec<Pair> = Vec::new();
    for (key, e) in &shard.header {
        let Some(rest) = key
            .strip_prefix("base_model.model.model.language_model.layers.")
            .and_then(|s| s.split_once(".self_attn."))
        else {
            bail!("{key}: outside the trunk attention layers — refusing");
        };
        let (layer, module) = rest;
        let Some((proj, ab)) = module.split_once(".lora_") else {
            bail!("{key}: not a lora_A/lora_B tensor");
        };
        let Some(&(_, stem, k, rows)) = TARGETS.iter().find(|t| t.0 == proj) else {
            bail!("{key}: target {proj} is not one of q/k/v/o_proj");
        };
        let ab = match ab {
            "A.weight" => 'a',
            "B.weight" => 'b',
            other => bail!("{key}: suffix {other}"),
        };
        if e.dtype != "F32" && e.dtype != "BF16" {
            bail!("{key}: dtype {} (want F32 or BF16)", e.dtype);
        }
        let expect = if ab == 'a' {
            [r as usize, k as usize]
        } else {
            [rows as usize, r as usize]
        };
        if e.shape != expect {
            bail!("{key}: shape {:?}, expected {expect:?}", e.shape);
        }
        let raw = shard.tensor_bytes(key)?;
        // f32/bf16 → f16, element order unchanged (the engine's dims are the transpose)
        let mut data = Vec::with_capacity(raw.len() / 2);
        if e.dtype == "F32" {
            for c in raw.as_chunks::<4>().0 {
                data.extend_from_slice(&f16(f32::from_le_bytes(*c)).to_le_bytes());
            }
        } else {
            for c in raw.as_chunks::<2>().0 {
                let v = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
                data.extend_from_slice(&f16(v).to_le_bytes());
            }
        }
        let base = format!("blk.{layer}.{stem}.weight");
        // engine dims: A [k, rank], B [rank, rows] (dims[0] innermost)
        let dims = if ab == 'a' { [k, r] } else { [r, rows] };
        match by_base.iter_mut().find(|(b, ..)| *b == base) {
            Some(slot) if ab == 'a' => {
                slot.1 = dims;
                slot.3 = data;
            }
            Some(slot) => {
                slot.2 = dims;
                slot.4 = data;
            }
            None => {
                let (ad, a, b) = if ab == 'a' {
                    (dims, data, Vec::new())
                } else {
                    (dims, Vec::new(), data)
                };
                by_base.push((
                    base,
                    if ab == 'a' { ad } else { [0, 0] },
                    if ab == 'a' { [0, 0] } else { ad },
                    a,
                    b,
                ));
            }
        }
    }
    if by_base.is_empty() {
        bail!("no adapter tensors found");
    }
    let mut outs: Vec<Out> = Vec::new();
    for (base, ad, bd, a, b) in by_base {
        if a.is_empty() || b.is_empty() {
            bail!("{base}: incomplete A/B pair");
        }
        outs.push(Out {
            name: format!("{base}.lora_a"),
            dims: ad,
            data: a,
        });
        outs.push(Out {
            name: format!("{base}.lora_b"),
            dims: bd,
            data: b,
        });
    }
    outs.sort_by(|a, b| a.name.cmp(&b.name));

    // GGUF v3: magic, ver, counts, KV, directory, aligned data
    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "qwen4exp");
    kv_str(&mut kv, "general.name", "converted PEFT LoRA");
    kv_str(&mut kv, "general.type", "adapter");
    kv_str(&mut kv, "adapter.type", "lora");
    kv_f32(&mut kv, "adapter.lora.alpha", alpha);
    let n_kv = 5u64;
    let dir_size: usize = outs.iter().map(|t| record(&t.name, t.dims, 0).len()).sum();
    let head = 4 + 4 + 8 + 8 + kv.len() + dir_size;
    let alignment = 32usize;
    let pad = (alignment - head % alignment) % alignment;
    let data_start = head + pad;
    let mut f = std::fs::File::create(out)?;
    f.write_all(b"GGUF")?;
    f.write_all(&3u32.to_le_bytes())?;
    f.write_all(&(outs.len() as u64).to_le_bytes())?;
    f.write_all(&n_kv.to_le_bytes())?;
    f.write_all(&kv)?;
    let mut offset = data_start as u64;
    for t in &outs {
        f.write_all(&record(&t.name, t.dims, offset - data_start as u64))?;
        offset += t.data.len() as u64;
    }
    f.write_all(&vec![0u8; pad])?;
    for t in &outs {
        f.write_all(&t.data)?;
    }
    f.flush()?;
    println!(
        "wrote {out}: {} tensors, rank {r}, alpha {alpha}",
        outs.len()
    );
    Ok(())
}
