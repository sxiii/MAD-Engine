//! `qwen35moe` (Qwen3.6-35B-A3B) parsing and the engine guard (TODO QM). Point
//! `AMD_ENGINE_QWEN36` at a Qwen3.6 GGUF (any quant; only metadata is read, but `Model::open`
//! checks the tensor directory against the file size). Skipped when the file is absent.
use model::gguf::Model;

fn model() -> Option<Model> {
    let p = std::env::var("AMD_ENGINE_QWEN36").ok()?;
    let p = std::path::Path::new(&p);
    p.exists().then(|| Model::open(p).unwrap())
}

#[test]
fn config_parses_and_the_engine_guard_holds() {
    let Some(m) = model() else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let c = model::Config::from_gguf(&m).unwrap();
    assert_eq!(c.arch, model::Arch::Qwen35Moe);
    assert_eq!(c.n_embd, 2048);
    assert_eq!((c.n_layer, c.n_layer_total), (40, 40)); // no MTP block in the UD file
    assert!(!c.has_mtp() && !c.has_hc() && !c.has_ple() && !c.has_indexer());
    assert_eq!(c.recurrent.iter().filter(|&&r| r).count(), 30);
    assert_eq!(c.rope_sections, [11, 11, 10, 0]);
    assert_eq!(c.vocab, 248320);
    assert_eq!(c.context_train, 262144);
    let e = model::Weights::from_gguf(m, None, false)
        .err()
        .expect("the Qwen4 engine path must refuse qwen35moe until QM3");
    assert!(e.0.contains("TODO QM"), "guard message: {}", e.0);
}

#[test]
fn qwen35_weights_build_with_full_tensor_coverage() {
    let Some(m) = model() else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::from_gguf(m).expect("qwen35moe weights");
    assert_eq!(w.layers.len(), 40);
    // coverage (all tensors referenced, nothing extra) is asserted inside from_gguf
    let gdn = matches!(w.layers[0].mixer, model::qwen35::Q35Mixer::Gdn(_));
    let attn = matches!(w.layers[3].mixer, model::qwen35::Q35Mixer::Attn(_));
    assert!(gdn && attn, "layer pattern 3 GDN + 1 attention");
    assert_eq!(w.output_norm.t.dims, vec![2048]);
    assert_eq!(w.output.t.row_len(), 2048);
}
