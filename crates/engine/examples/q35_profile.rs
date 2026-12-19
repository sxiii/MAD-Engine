//! Profile of one qwen35moe decode step at populated depth (QM3 grid retune, step 1: measure).
//!
//!   cargo run -p engine --release --example q35_profile -- [--steps 48] [--depth 1024] [--reps 8] [--abl 0]
//!
//! The prompt (`bench/workloads/copy.txt`) is fed through prefill up to `--depth` tokens, then `--steps`
//! greedy steps are timed per kernel family (`Decoder::set_timed`, `families` of the record35 sections:
//! embed, norms, GDN, attention, residual, MoE, head, sampler). `--abl 1` also ablates: each family out
//! of one recording, family cost = full − without (`Decoder::set_skip`), median over `--reps` steps.
//! Needs a free card and `MAD_ENGINE_QWEN36` (tools/q35-test.sh exports it).

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::time::Instant;

const CTX: u32 = 8192;

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let steps: usize = arg(&a, "--steps", "48").parse().unwrap();
    let depth: usize = arg(&a, "--depth", "1024").parse().unwrap();
    let reps: usize = arg(&a, "--reps", "8").parse().unwrap();
    let abl: bool = arg(&a, "--abl", "0") == "1";
    let mp = std::env::var("MAD_ENGINE_QWEN36").expect("MAD_ENGINE_QWEN36 absent");
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = std::fs::read_to_string("bench/workloads/copy.txt").unwrap();
    let ids = tok.encode(&text, true);
    assert!(
        ids.len() > depth + steps,
        "prompt shorter than {depth}+{steps}"
    );
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let zero = vec![0f32; 2048]; // q35 has no PLE; the slot stays zero
    let ples = vec![0f32; depth * 2048];
    dec.prefill(&ids[..depth], 0, &ples, false).unwrap();
    let mut pos = depth;
    let greedy = SampleParams::greedy();

    // family table over `steps` timed steps
    dec.set_timed(true).unwrap();
    let mut fam: Vec<(&'static str, f64, usize)> = Vec::new();
    let mut wall = 0f64;
    for _ in 0..steps {
        let t0 = Instant::now();
        let (_, t) = dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
        wall += t0.elapsed().as_secs_f64();
        pos += 1;
        for (name, us, n) in dec.families(&t.unwrap()) {
            match fam.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += us;
                    e.2 += n;
                }
                None => fam.push((name, us, n)),
            }
        }
    }
    println!("q35 step profile: {depth} tokens of context, {steps} steps");
    println!("wall {:.3} ms/step", wall / steps as f64 * 1e3);
    let tot: f64 = fam.iter().map(|e| e.1).sum();
    for (name, us, n) in &fam {
        println!(
            "  {name:<22} {:>8.1} µs/step {:>5.1} %  {} dispatches/step",
            us / steps as f64,
            us / tot * 100.0,
            n / steps
        );
    }

    {
        // span timings (start + end only): per-dispatch timestamps serialize the pipeline and
        // inflate the wall (920 dispatches × the barrier after each), the family table above is
        // relative attribution, this gives honest totals — the tune sweep compares these
        dec.set_timed(false).unwrap();
        dec.set_span(true).unwrap();
        dec.set_skip("").unwrap();
        let base: Vec<f64> = (0..reps)
            .map(|_| {
                let (_, t) = dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
                pos += 1;
                t.unwrap().total_us
            })
            .collect();
        println!("baseline {:.0} µs", median(base.clone()));
        if !abl {
            dec.destroy();
            dw.free(&g);
            return;
        }
        println!("ablation:");
        for f in ["gdn", "attn", "routed", "shared", "head", "sampler"] {
            dec.set_skip(f).unwrap();
            let v: Vec<f64> = (0..reps)
                .map(|_| {
                    let (_, t) = dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
                    pos += 1;
                    t.unwrap().total_us
                })
                .collect();
            println!(
                "  without {f:<8} {:>8.0} µs  (−{:>7.0})",
                median(v.clone()),
                median(base.clone()) - median(v)
            );
        }
        dec.set_skip("").unwrap();
    }
    dec.destroy();
    dw.free(&g);
}
