//! Loads the real LoRA adapter GGUF (`MAD_ENGINE_LORA`) into the GPU the way the server does and
//! runs every lookup the weight structs make. `cargo test -p engine --release --test lora_load_probe -- --ignored --nocapture`

/// The base-matrix stems an adapter may target (the engine's `lora::TARGETS`) and the
/// (k, rows) of each qwen4exp-geometry product the weight structs record it against.
const QWEN4_SHAPES: &[(&str, u64, u64)] = &[
    ("attn_q", 2048, 8192),
    ("attn_k", 2048, 512),
    ("attn_v", 2048, 512),
    ("attn_output", 4096, 2048),
    ("ssm_out", 4096, 2048),
    ("ffn_down_shexp", 512, 2048),
];

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_LORA"]
fn adapter_loads_and_lookups() {
    let Some(path) = std::env::var_os("MAD_ENGINE_LORA") else {
        eprintln!("MAD_ENGINE_LORA not set, skipping");
        return;
    };
    let m = gguf::Model::open(&path).unwrap();
    assert!(
        matches!(m.kv("adapter.type"), Some(gguf::Value::Str(s)) if s == "lora"),
        "not an adapter"
    );
    let g = gpu::Gpu::new().unwrap();
    let dw = engine::weights::load_adapter(&g, &m).unwrap();
    println!("alpha {}", dw.lora_alpha);
    let mut n = 0;
    for t in &dw.tensors {
        let Some(base) = t
            .name
            .strip_suffix(".lora_a")
            .or_else(|| t.name.strip_suffix(".lora_b"))
        else {
            continue;
        };
        let Some((block, _)) = base.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
            continue;
        };
        let _ = block;
        let ok = if base.ends_with(".ffn_down_exps.weight") {
            engine::lora::experts(&dw, base, 512, 2048, 256).is_some()
        } else if let Some((_, k, rows)) = QWEN4_SHAPES
            .iter()
            .find(|(stem, _, _)| base.ends_with(&format!(".{stem}.weight")))
        {
            engine::lora::dense(&dw, base, *k, *rows as u32).is_some()
        } else if base.ends_with(".ffn_down.weight") {
            // the qwen35 dense path's product (q35.rs); never present in a qwen4exp adapter
            engine::lora::dense(&dw, base, 17_408, 5120).is_some()
        } else {
            false
        };
        assert!(ok, "{base}");
        n += 1;
    }
    println!("{n} adapter matrices resolved");
    assert!(n > 0);
}
