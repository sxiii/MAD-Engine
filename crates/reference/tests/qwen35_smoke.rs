//! Shape smoke test for the `qwen35moe` reference (TODO QM2). Point `MAD_ENGINE_QWEN36` at a
//! Qwen3.6 GGUF; with a metadata-only (zero-weight) file it still walks every layer and asserts
//! the shapes and state updates, without asserting values. Parity against llama.cpp is QM5.
use reference::qwen35::{Q35Opts, Q35Reference, Q35State};

#[test]
fn forward_walks_every_layer() {
    let Ok(p) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&p).expect("qwen35moe weights");
    let r = Q35Reference::new(&w, Q35Opts::default());
    let mut st = Q35State::new(&w);
    let toks = vec![148489u32, 26125, 7921, 11];
    let logits = r.logits(&mut st, &toks);
    assert_eq!(logits.len(), w.cfg.vocab);
    assert_eq!(st.n_past(), 4);
    // a second call extends the cache and keeps the shapes
    let logits2 = r.logits(&mut st, &[150914]);
    assert_eq!(logits2.len(), w.cfg.vocab);
    assert_eq!(st.n_past(), 5);
}
