//! Host check of the BAAI AREX-2 (`qwen35` dense 27B) file against what the engine's weight views
//! read (TODO AR2). No GPU: the tensor directory, the placement plan and the shapes are all the
//! views consult before any device memory exists. Gated on `MAD_ENGINE_AREX2=1` and the local
//! model file (override the path with `AREX2_GGUF`); silently skipped otherwise.

use gguf::{GgmlType, Model};

const FILE: &str = "/home/sn/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf";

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
fn arex2_engine_views() {
    if !std::env::var("MAD_ENGINE_AREX2").is_ok_and(|v| v == "1") {
        return;
    }
    let path = std::env::var("AREX2_GGUF").unwrap_or_else(|_| FILE.into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("arex2_views: {path} not present, skipped");
        return;
    }
    let m = Model::open(&path).expect("open the model");
    assert_eq!(m.kv_str("general.architecture").unwrap(), "qwen35");
    let n_layer: u64 = m.kv_u64("qwen35.block_count").unwrap();
    assert_eq!(n_layer, 64, "the engine runs 64 layers");
    // no MTP block in the trunk file (the sidecars are AR3 draft inputs)
    assert!(
        m.tensor("blk.64.nextn.eh_proj.weight").is_none(),
        "no nextn in this file"
    );
    for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
        assert!(m.tensor(name).is_some(), "{name}");
    }
    // the IQ4_XS embedding at 5120 (the `embed_iq4_xs.comp` row) and the Q6_K head
    assert_eq!(dims(&m, "token_embd.weight"), vec![5120, 248_320]);
    assert_eq!(ty(&m, "token_embd.weight"), GgmlType::IQ4_XS);
    assert_eq!(dims(&m, "output.weight"), vec![5120, 248_320]);
    assert_eq!(ty(&m, "output.weight"), GgmlType::Q6_K);
    assert_eq!(ty(&m, "output_norm.weight"), GgmlType::F32);
    assert_eq!(dims(&m, "output_norm.weight"), vec![5120]);
    for il in 0..n_layer as usize {
        let p = |s: &str| format!("blk.{il}.{s}");
        for (s, d) in [
            ("attn_norm.weight", vec![5120]),
            ("post_attention_norm.weight", vec![5120]),
        ] {
            assert_eq!(ty(&m, &p(s)), GgmlType::F32, "{s}");
            assert_eq!(dims(&m, &p(s)), d, "{s}");
        }
        // the dense SwiGLU FFN on every layer (no MoE tensors anywhere)
        for (s, d) in [
            ("ffn_gate.weight", vec![5120, 17_408]),
            ("ffn_up.weight", vec![5120, 17_408]),
            ("ffn_down.weight", vec![17_408, 5120]),
        ] {
            assert_eq!(dims(&m, &p(s)), d, "{s}");
        }
        for s in [
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_down_shexp.weight",
        ] {
            assert!(m.tensor(&p(s)).is_none(), "no MoE tensor {s}");
        }
        if il % 4 == 3 {
            // attention layer: 24 q / 4 kv heads × 256, q | gate interleaved, no indexer
            for (s, d) in [
                ("attn_q.weight", vec![5120, 12_288]),
                ("attn_k.weight", vec![5120, 1024]),
                ("attn_v.weight", vec![5120, 1024]),
                ("attn_output.weight", vec![6144, 5120]),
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
            // GDN layer: q 2048 | k 2048 | v 6144 in one qkv, rank 48, inner 6144
            for (s, d) in [
                ("attn_qkv.weight", vec![5120, 10_240]),
                ("attn_gate.weight", vec![5120, 6144]),
                ("ssm_beta.weight", vec![5120, 48]),
                ("ssm_alpha.weight", vec![5120, 48]),
                ("ssm_conv1d.weight", vec![4, 10_240]),
                ("ssm_dt.bias", vec![48]),
                ("ssm_a", vec![48]),
                ("ssm_norm.weight", vec![128]),
                ("ssm_out.weight", vec![6144, 5120]),
            ] {
                assert_eq!(dims(&m, &p(s)), d, "{s}");
            }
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
    for il in [0usize, 3, 63] {
        assert!(placed.contains(&format!("blk.{il}.ffn_down.weight")));
    }
}
