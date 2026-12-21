//! Shape smoke test for the AREX-2 (`qwen35` dense) reference (TODO AR1). Point
//! `MAD_ENGINE_AREX2` at the AREX-2 GGUF (bartowski IQ4_XS, `~/ai-models/arex2/`); without it the
//! test skips. Parity against llama.cpp is the `qwen35dense_parity.rs` companion.
use reference::qwen35dense::{Q35DOpts, Q35DReference, Q35DState};

#[test]
fn forward_walks_every_layer() {
    let Ok(p) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let w = model::qwen35::open_dense(&p).expect("qwen35 dense weights");
    let r = Q35DReference::new(&w, Q35DOpts::default());
    let mut st = Q35DState::new(&w);
    let toks = vec![148489u32, 26125, 7921, 11];
    let logits = r.logits(&mut st, &toks);
    assert_eq!(logits.len(), w.cfg.vocab);
    assert!(logits.iter().any(|v| v.is_finite()));
    assert_eq!(st.n_past(), 4);
    // a second call extends the cache and keeps the shapes
    let logits2 = r.logits(&mut st, &[150914]);
    assert_eq!(logits2.len(), w.cfg.vocab);
    assert_eq!(st.n_past(), 5);
}
