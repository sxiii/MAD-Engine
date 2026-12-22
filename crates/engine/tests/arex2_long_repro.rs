//! AR4 blocker repro (TODO AR4): the chunked prefill of a ~19.5K-token prompt at the SERVER's
//! context, with per-chunk progress on stderr. The server (ctx 131072) loses the GPU on prompts
//! over ~19.4K tokens in most runs (ring timeout -> VK_ERROR_DEVICE_LOST) while the AR2 gates only
//! ever ran at CTX 8192; this test runs the same `prefill35d` path in-process at a configurable
//! context, chunk size and prompt length, so the hung chunk is the last line before the hang and
//! the bisection env (`PF_LAYERS`, `PF_GDN_STAGE`, `PF_MIX_BREAK`, `PF_UNTIL_GDN`) applies.
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf cargo test -p engine --release
//! --test arex2_long_repro -- --ignored --nocapture`
//! (PF_PROMPT default: the whole bench/workloads/long.txt; PF_CHUNK default 2048; PF_CTX default
//! 131072 — the server's; PF_PROMPT truncates or wraps the prompt to that many tokens.)

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::time::Instant;

/// Live residual columns of the dense path (the prefill's PLE slot width; ignored by q35d but the
/// length is asserted).
const D: usize = 5120;

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn long_prefill_repro() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let np_env: Option<usize> = std::env::var("PF_PROMPT").ok().map(|v| v.parse().unwrap());
    let chunk: usize = std::env::var("PF_CHUNK")
        .ok()
        .map_or(2048, |v| v.parse().unwrap());
    let ctx: u32 = std::env::var("PF_CTX")
        .ok()
        .map_or(131072, |v| v.parse().unwrap());
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../bench/workloads/long.txt"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let mut ids = tok.encode(&text, true);
    eprintln!("long.txt encodes to {} tokens", ids.len());
    if let Some(np) = np_env {
        if ids.len() > np {
            ids.truncate(np);
        } else {
            // wrap: repeat the prompt so short probes still exercise the tail positions
            let mut i = 0;
            while ids.len() < np {
                ids.push(ids[i % ids.len()]);
                i += 1;
            }
        }
    }
    let np = ids.len();
    assert!(
        (64..=2048).contains(&chunk) && chunk.is_multiple_of(64),
        "PF_CHUNK = {chunk}"
    );
    // the server reserves its chunk at load (2048 on the XTX at f16); a standalone decoder keeps a
    // 1024 baseline, so name the chunk the way --prefill-chunk / PF_MAX_TOK would
    #[allow(deprecated)]
    unsafe {
        std::env::set_var("PF_MAX_TOK", chunk.to_string());
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let zero = vec![0f32; chunk * D]; // no PLE on this path; the length is asserted only
    dec.reset().unwrap();
    let t_all = Instant::now();
    let mut p = 0usize;
    let mut nch = 0usize;
    while p < np {
        let hi = (p + chunk).min(np);
        let nr = hi - p;
        eprintln!("chunk {nch}: pos={p} nr={nr} — start");
        let t0 = Instant::now();
        dec.prefill(&ids[p..hi], p as u32, &zero[..nr * D], false)
            .unwrap();
        eprintln!(
            "chunk {nch}: pos={p} nr={nr} — done in {:.2} s",
            t0.elapsed().as_secs_f64()
        );
        p = hi;
        nch += 1;
    }
    eprintln!(
        "prefill of {np} tokens in {nch} chunks of {chunk} took {:.2} s",
        t_all.elapsed().as_secs_f64()
    );
    // one decode step at the tail position: the state must be usable, the logits finite
    let (o, _) = dec
        .step(
            ids[0],
            np as u32,
            &vec![0f32; 2048],
            &SampleParams::greedy(),
        )
        .unwrap();
    let lb = dec.logits().unwrap();
    let finite = lb.iter().all(|x| x.is_finite());
    eprintln!("tail step: token {}, logits finite: {finite}", o.token);
    assert!(finite, "non-finite logits after the long prefill");
}
