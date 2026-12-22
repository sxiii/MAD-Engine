//! `muse-glimmer` (Muse Glimmer 1.5-30B) parsing and view-set inspection (MG1).
//! Point `MAD_ENGINE_GLIMMER` at a Glimmer GGUF (only metadata + norm vectors are read).
//! Skipped when the file is absent.
use model::gguf::Model;

fn model() -> Option<Model> {
    let p = std::env::var("MAD_ENGINE_GLIMMER").ok()?;
    let p = std::path::Path::new(&p);
    p.exists().then(|| Model::open(p).unwrap())
}

#[test]
fn config_parses_with_glimmer_shape_and_pattern() {
    let Some(m) = model() else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let c = model::Config::from_gguf(&m).unwrap();
    assert_eq!(c.arch, model::Arch::MuseGlimmer);
    assert_eq!((c.n_embd, c.n_layer, c.n_layer_total), (6656, 52, 52));
    assert_eq!(
        (c.n_head, c.n_head_kv, c.head_dim, c.val_dim),
        (32, 2, 128, 128)
    );
    assert_eq!(c.rope_dims, 128);
    assert_eq!(c.ffn, 19968);
    assert_eq!(c.vocab, 202048);
    assert_eq!(c.context_train, 1048576);
    assert_eq!(c.sliding_window, 2048);
    assert_eq!(c.swa_pattern.len(), 52);
    assert_eq!(c.swa_pattern.iter().filter(|&&local| local).count(), 39);
    assert_eq!(c.swa_pattern.iter().filter(|&&local| !local).count(), 13);
    for il in 0..52 {
        assert_eq!(c.is_swa(il), (il + 1) % 4 != 0, "layer {il}");
        assert_eq!(c.use_rope(il), c.is_swa(il), "layer {il}");
    }
    assert_eq!((c.eos, c.pad), (200001, 200018));
    assert!(!c.has_mtp() && !c.has_hc() && !c.has_ple() && !c.has_indexer());
    assert!((c.rope_freq_base - 500_000.0).abs() < 1e-6);
    assert_eq!(c.logit_softcap, 20.0);
    assert!((c.logit_scale - 0.1961161345243454).abs() < 1e-6);
    assert!((c.rms_eps - 1e-5).abs() < 1e-7);
    assert!((c.post_norm_eps - 1e-8).abs() < 1e-12);
}

#[test]
fn glimmer_weights_build_with_full_tensor_coverage() {
    let Some(m) = model() else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::from_gguf(m).expect("glimmer weights");
    assert_eq!(w.layers.len(), 52);
    assert_eq!(w.token_embd.rows, 202048);
    assert_eq!(w.output.rows, 202048);
    let l0 = &w.layers[0];
    assert_eq!((l0.q.rows, l0.q.cols()), (4096, 6656));
    assert_eq!((l0.k.rows, l0.k.cols()), (256, 6656));
    assert_eq!((l0.attn_output.rows, l0.attn_output.cols()), (6656, 4096));
    assert_eq!((l0.ffn.gate.rows, l0.ffn.gate.cols()), (19968, 6656));
    assert_eq!((l0.ffn.down.rows, l0.ffn.down.cols()), (6656, 19968));
    assert_eq!(l0.q_norm.t.dims, vec![128]);
    assert_eq!(l0.attn_norm.t.dims, vec![6656]);
}

#[test]
fn qk_norm_vectors_are_the_absorbed_constants() {
    let Some(m) = model() else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::from_gguf(m).expect("glimmer weights");
    // F32 norm vectors, read straight from the mmap (no dequant involved).
    let read_f32 = |v: &model::View| -> Vec<f32> {
        v.bytes(&w.model)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    for l in [&w.layers[0], &w.layers[51]] {
        let qn = read_f32(&l.q_norm);
        let kn = read_f32(&l.k_norm);
        assert_eq!(qn.len(), 128);
        assert!(qn.iter().all(|&x| x == 3.87), "attn_q_norm constant");
        assert!(kn.iter().all(|&x| x == 1.0), "attn_k_norm identity");
    }
}

#[test]
fn the_qwen4_engine_path_refuses_muse_glimmer() {
    let Some(m) = model() else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let e = model::Weights::from_gguf(m, None, false)
        .err()
        .expect("model::Weights must refuse muse-glimmer until MG3");
    assert!(
        e.0.contains("not served by `model::Weights`"),
        "guard: {}",
        e.0
    );
}
