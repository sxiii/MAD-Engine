//! QM3 262144 budget: does the qwen35moe decoder fit the 24 GB card at the full context?
//!
//! q35 reads untiered caches only (`decode/build.rs`), so all 10 dense layers' K/V planes live on
//! the device beside the 18.2 GiB of weights. `BUDGET_Q8=1` measures the Q8_0 cache instead of the
//! F16 one. A decoder that runs out of budget prints the `OutOfBudget` and the test still passes —
//! the measurement is the point. Run one configuration per process: radv does not hand freed VRAM
//! back to the pool within a process, so a failed F16 attempt would poison a Q8 retry.
//!
//! `AMD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_budget -- --ignored --nocapture`  (BUDGET_Q8=1 for the Q8_0 cache)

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
    let q8 = std::env::var("BUDGET_Q8").is_ok_and(|v| v == "1");
    let w = model::qwen35::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    // Decoder::new tiers the cache above 131072 (a hot ring); q35 reads untiered caches only,
    // so the budget question is exactly: does the FULL cache fit?
    let mut dec = match Decoder::with_tier(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        q8,
        CTX,
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(&g);
            println!(
                "the {} KV decoder at {CTX} does NOT fit: {e}",
                if q8 { "Q8_0" } else { "F16" }
            );
            return;
        }
    };
    let rep = dec.memory_report(&dw);
    for l in rep.lines() {
        println!("{l}");
    }
    // the real test of the budget: the prefill scratch on top of everything else
    match dec.prefill_alloc() {
        Ok(()) => println!(
            "prefill plan at {CTX}: {:.1} MiB (allocated)",
            dec.prefill_bytes() as f64 / (1 << 20) as f64
        ),
        Err(e) => println!("the prefill plan at {CTX} does NOT fit: {e}"),
    }
    let held = rep.held[0].1.bytes;
    println!("process holds {held} bytes on the device heap");
    dec.destroy();
    dw.free(&g);
}
