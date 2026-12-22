//! Shape smoke test for the Muse Glimmer CPU reference (MG2). Point
//! `MAD_ENGINE_GLIMMER` at the `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`; without it the test
//! skips. Parity against llama.cpp is the `glimmer_parity.rs` companion.
use reference::glimmer::{GlimmerOpts, GlimmerReference, GlimmerState};

#[test]
fn forward_walks_every_layer() {
    let Ok(p) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&p).expect("glimmer weights");
    let r = GlimmerReference::new(&w, GlimmerOpts::default());
    let mut st = GlimmerState::new(&w);
    // < |begin_of_text|> The capital of France is
    let toks = vec![200000u32, 954, 7963, 323, 11698, 373];
    let t0 = std::time::Instant::now();
    let logits = r.logits(&mut st, &toks);
    eprintln!("prompt forward: {:.1} s", t0.elapsed().as_secs_f64());
    assert_eq!(logits.len(), w.cfg.vocab);
    assert!(logits.iter().any(|v| v.is_finite()));
    assert_eq!(st.n_past(), 6);
    // a second call extends the cache and keeps the shapes
    let t0 = std::time::Instant::now();
    let logits2 = r.logits(&mut st, &[3817]);
    eprintln!("single-token forward: {:.1} s", t0.elapsed().as_secs_f64());
    assert_eq!(logits2.len(), w.cfg.vocab);
    assert_eq!(st.n_past(), 7);
    assert_eq!(st.kv.len(), 52);
    // local (SWA) layer 0 caches all 7 cells; its window only bites past 2048
    assert_eq!(st.kv[0].as_ref().unwrap().0.len(), 7 * 2 * 128);
    // global layer 3 uses the same cache shape
    assert_eq!(st.kv[3].as_ref().unwrap().0.len(), 7 * 2 * 128);
}
