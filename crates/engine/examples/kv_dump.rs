//! K/V cells for the ResidualKV probe (TODO RK0): prefill a prompt into an F16 cache and read the
//! K and V planes of the 10 trunk attention layers back to the host.
//!
//!   cargo run -p engine --release --example kv_dump -- [--tokens 8192] [--ctx 65536]
//!       [--prompt bench/workloads/long128k.txt] [--out bench/results/RK0-<stamp>]
//!
//! The F16 configuration (not Q8_0) is the ground truth for the residual statistics; the probe
//! simulates quantisation on the host (`tools/kv_residual_probe.py`). Plain steps are not needed:
//! the prompt's own cells are the sample.
//!
//! `<out>/meta.json`: prompt, tokens, ctx, cell format, layer map (index i = trunk layer 3 + 4·i).
//! `<out>/kv-<i>.bin`: K plane then V plane, cells 0..tokens, F16 LE `[cell][2][256]`
//! (1,024 B per cell per plane, ggml-free — raw f16 as the cache stores it).

use engine::decode::Decoder;
use engine::weights::load;
use gpu::Gpu;
use serde_json::json;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

const LAYERS: usize = 10;
/// F16 plane cell: `[2][256]` f16.
const CELL: usize = 1024;

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ctx: u32 = arg(&a, "--ctx", "65536").parse().unwrap();
    let tokens: usize = arg(&a, "--tokens", "8192").parse().unwrap();
    let prompt = arg(&a, "--prompt", "bench/workloads/long128k.txt");
    let out = PathBuf::from(arg(
        &a,
        "--out",
        &format!("bench/results/RK0-{}", benchrun::stamp()),
    ));
    std::fs::create_dir_all(&out).unwrap();
    assert!(
        tokens <= ctx as usize,
        "{tokens} tokens do not fit the {ctx} cache"
    );
    let model_path = benchrun::default_model();
    let w = model::Weights::open(&model_path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(&std::fs::read_to_string(&prompt).unwrap(), true);
    assert!(
        ids.len() >= tokens,
        "{prompt}: {} tokens, need {tokens}",
        ids.len()
    );
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |p: usize, n: usize| -> Vec<f32> {
        rows[p..p + n]
            .iter()
            .flat_map(|r| model::ple::embedding(&w, r))
            .collect()
    };

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let t0 = Instant::now();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        false, // F16 cache: the probe needs the un-quantised cells
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    let mut pos = 0usize;
    while pos < tokens {
        let n = (tokens - pos).min(engine::decode::pf_max() as usize);
        dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), false)
            .unwrap();
        pos += n;
    }
    let pf_s = t0.elapsed().as_secs_f64();
    println!("# RK0 dump | ctx {ctx} F16 | {prompt}: {tokens} tokens | prefill {pf_s:.1} s");

    // Untiered F16 cache: the K plane sits at the block start, the V plane behind `ctx` cells.
    let v_off = ctx as u64 * CELL as u64;
    for i in 0..LAYERS {
        let t = Instant::now();
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(out.join(format!("kv-{i}.bin"))).unwrap(),
        );
        let k = dec.cache_read(i, 0, tokens * CELL).unwrap();
        let v = dec.cache_read(i, v_off, tokens * CELL).unwrap();
        assert_eq!(k.len(), tokens * CELL);
        assert_eq!(v.len(), tokens * CELL);
        f.write_all(&k).unwrap();
        f.write_all(&v).unwrap();
        f.flush().unwrap();
        println!(
            "layer {i} (trunk {}): {} MiB, {:.1} s",
            3 + 4 * i,
            (2 * tokens * CELL) >> 20,
            t.elapsed().as_secs_f64()
        );
    }
    std::fs::write(
        out.join("meta.json"),
        serde_json::to_string_pretty(&json!({
            "runner": "examples/kv_dump", "prompt": prompt, "tokens": tokens, "ctx": ctx,
            "cache": "f16", "cell_bytes": CELL, "planes": "K then V, [cell][2][256] f16 LE",
            "layers": (0..LAYERS).map(|i| 3 + 4 * i).collect::<Vec<_>>(), "prefill_s": pf_s,
        }))
        .unwrap(),
    )
    .unwrap();
    dec.destroy();
    dw.free(&g);
    println!("done: {}", out.display());
}
