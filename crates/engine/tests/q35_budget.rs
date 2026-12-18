//! QM3 262144 budget: does the qwen35moe decoder fit the 24 GB card at the full context?
//!
//! q35 reads untiered caches only (`decode/build.rs`), so all 8 dense layers' K/V planes live on the
//! device: ~4.1 GiB of f16 cache at 262144 on top of the 18.2 GiB of weights — the margin is what
//! the GDN states, the window scratch and the prefill plan leave. This test builds the decoder at
//! 262144 (a `OutOfBudget` here is the answer: it does not fit), prints the memory report, and
//! checks that the prefill plan at the full context still allocates.
//!
//! `AMD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_budget -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 262144;

#[test]
#[ignore = "needs the GPU and AMD_ENGINE_QWEN36"]
fn budget_262144() {
    let Ok(mp) = std::env::var("AMD_ENGINE_QWEN36") else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    // Decoder::new tiers the cache above 131072 (a hot ring); q35 reads untiered caches only,
    // so the budget question is exactly: does the FULL f16 cache fit?
    let mut dec = Decoder::with_tier(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        false,
        CTX,
    )
    .unwrap();
    let rep = dec.memory_report(&dw);
    for l in rep.lines() {
        println!("{l}");
    }
    // the real test of the budget: the prefill scratch on top of everything else
    dec.prefill_alloc().unwrap();
    println!(
        "prefill plan at {CTX}: {:.1} MiB (allocated)",
        dec.prefill_bytes() as f64 / (1 << 20) as f64
    );
    let rep2 = dec.memory_report(&dw);
    println!(
        "device total with prefill: {:.1} MiB",
        rep2.sum(gpu::Heap::Device) as f64 / (1 << 20) as f64
    );
    let held = rep.held[0].1.bytes;
    println!("process holds {held} bytes on the device heap");
    dec.destroy();
    dw.free(&g);
}
