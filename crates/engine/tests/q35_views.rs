//! Host check of the `qwen35moe` (Qwen3.6-35B-A3B) file against what the engine's weight views
//! read (TODO QM3). No GPU: the tensor directory, the placement plan and the shapes are all the
//! views consult before any device memory exists. Gated on `AMD_ENGINE_QWEN36=1` and the local
//! model file (override the path with `QWEN36_GGUF`); silently skipped otherwise.

use gguf::{GgmlType, Model};

const FILE: &str = "/home/sn/ai-models/qwen36/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf";

fn dims(m: &Model, name: &str) -> Vec<u64> {
    m.tensor(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
        .dims
        .clone()
}

fn ty(m: &Model, name: &str) -> GgmlType {
    m.tensor(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
        .ty
}

#[test]
fn q35_engine_views() {
    if !std::env::var("AMD_ENGINE_QWEN36").is_ok_and(|v| v == "1") {
        return;
    }
    let path = std::env::var("QWEN36_GGUF").unwrap_or_else(|_| FILE.into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("q35_views: {path} not present, skipped");
        return;
    }
    let m = Model::open(&path).expect("open the model");
    assert_eq!(m.kv_str("general.architecture").unwrap(), "qwen35moe");
    let n_layer: u64 = m.kv_u64("qwen35moe.block_count").unwrap();
    assert_eq!(n_layer, 40, "the engine runs 40 layers");
    // no MTP block (the engine's `Decoder` must see `blk.40` absent)
    assert!(
        m.tensor("blk.40.nextn.eh_proj.weight").is_none(),
        "no nextn in this file"
    );
    assert!(m.kv_u64("qwen35moe.nextn_predict_layers").unwrap_or(0) == 0);
    for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
        assert!(m.tensor(name).is_some(), "{name}");
    }
    assert_eq!(dims(&m, "token_embd.weight"), vec![2048, 248_320]);
    assert_eq!(dims(&m, "output.weight"), vec![2048, 248_320]);
    assert_eq!(ty(&m, "output_norm.weight"), GgmlType::F32);
    assert_eq!(dims(&m, "output_norm.weight"), vec![2048]);
    for il in 0..n_layer as usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        for (s, d) in [
            ("attn_norm.weight", vec![2048]),
            ("post_attention_norm.weight", vec![2048]),
        ] {
            assert_eq!(ty(&m, &p(s)), GgmlType::F32, "{s}");
            assert_eq!(dims(&m, &p(s)), d, "{s}");
        }
        if il % 4 == 3 {
            // attention layer: GQA, q | gate interleaved per head, no indexer tensors
            for (s, d) in [
                ("attn_q.weight", vec![2048, 8192]),
                ("attn_k.weight", vec![2048, 512]),
                ("attn_v.weight", vec![2048, 512]),
                ("attn_output.weight", vec![4096, 2048]),
                ("attn_q_norm.weight", vec![256]),
                ("attn_k_norm.weight", vec![256]),
            ] {
                assert_eq!(dims(&m, &p(s)), d, "{s}");
            }
            assert!(
                m.tensor(&p("indexer.q_proj.weight")).is_none(),
                "no indexer in this file"
            );
        } else {
            // GDN layer: separate qkv / z gate / beta / alpha (the fused qwen4exp names absent)
            for (s, d) in [
                ("attn_qkv.weight", vec![2048, 8192]),
                ("attn_gate.weight", vec![2048, 4096]),
                ("ssm_beta.weight", vec![2048, 32]),
                ("ssm_alpha.weight", vec![2048, 32]),
                ("ssm_conv1d.weight", vec![4, 8192]),
                ("ssm_dt.bias", vec![32]),
                ("ssm_a", vec![32]),
                ("ssm_norm.weight", vec![128]),
                ("ssm_out.weight", vec![4096, 2048]),
            ] {
                assert_eq!(dims(&m, &p(s)), d, "{s}");
            }
            assert!(
                m.tensor(&p("attn_qkv_gate.weight")).is_none(),
                "no fused qkvz in this file"
            );
        }
        // the MoE, identical names and shapes to qwen4exp
        for (s, d) in [
            ("ffn_gate_inp.weight", vec![2048, 256]),
            ("ffn_gate_exps.weight", vec![2048, 512, 256]),
            ("ffn_up_exps.weight", vec![2048, 512, 256]),
            ("ffn_down_exps.weight", vec![512, 2048, 256]),
            ("ffn_gate_inp_shexp.weight", vec![2048]),
            ("ffn_gate_shexp.weight", vec![2048, 512]),
            ("ffn_up_shexp.weight", vec![2048, 512]),
            ("ffn_down_shexp.weight", vec![512, 2048]),
        ] {
            assert_eq!(dims(&m, &p(s)), d, "{s}");
        }
    }
    // the placement plan is a pure function of the directory and must cover every shard-0 tensor
    let plan = engine::weights::plan(&m);
    let placed: std::collections::BTreeSet<String> = plan
        .placements
        .iter()
        .map(|pl| m.tensors()[pl.tensor].name.clone())
        .collect();
    assert!(!placed.is_empty());
    assert!(placed.contains("token_embd.weight"));
    for il in [0usize, 3, 39] {
        assert!(placed.contains(&format!("blk.{il}.ffn_down_exps.weight")));
    }
}
