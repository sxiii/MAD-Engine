//! Free-running greedy generation of Muse Glimmer against a `tensor-dump-glimmer --gen`
//! dump (MG2 gate: identical first 128 tokens). Each step feeds *our own* argmax back, so a
//! divergence cascades — the gate is exact token-for-token, unlike the teacher-forced
//! `examples/generate.rs`.
//!   glimmer_generate DIR ID,ID,... [--n N] [--llama-cpu]
//! DIR holds `gen.txt` from `tensor-dump-glimmer -m MODEL -o DIR -t IDS --gen N`.
use reference::dump;
use reference::glimmer::{GlimmerOpts, GlimmerReference, GlimmerState};
use reference::ops::Act;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let prompt: Vec<u32> = a[1].split(',').map(|s| s.parse().unwrap()).collect();
    let n: usize = a
        .iter()
        .position(|x| x == "--n")
        .map(|i| a[i + 1].parse().unwrap())
        .unwrap_or(128);
    let mp = std::env::var("MAD_ENGINE_GLIMMER").expect("MAD_ENGINE_GLIMMER");
    let w = model::glimmer::open(&mp).unwrap();
    let r = GlimmerReference::new(
        &w,
        GlimmerOpts {
            act: if a.iter().any(|x| x == "--llama-cpu") {
                Act::LlamaCpu
            } else {
                Act::F32
            },
        },
    );
    let steps: Vec<u32> = std::fs::read_to_string(dir.join("gen.txt"))
        .unwrap()
        .lines()
        .take(n)
        .map(|l| l.split_whitespace().next().unwrap().parse().unwrap())
        .collect();
    assert_eq!(steps.len(), n, "gen.txt shorter than --n");

    let mut st = GlimmerState::new(&w);
    let t0 = std::time::Instant::now();
    let mut logits = r.logits(&mut st, &prompt);
    eprintln!("prompt forward: {:.1} s", t0.elapsed().as_secs_f64());
    let (mut first_miss, mut misses) = (None, 0);
    let t1 = std::time::Instant::now();
    for (i, &expected) in steps.iter().enumerate() {
        let ours = dump::argmax(&logits) as u32;
        if ours != expected {
            misses += 1;
            first_miss.get_or_insert(i);
            eprintln!(
                "step {i:3}: ours {ours} ({:.3})  llama {expected}",
                logits[ours as usize]
            );
        }
        logits = r.logits(&mut st, &[ours]);
    }
    eprintln!(
        "{n} free-running steps in {:.1} s; disagreements {misses}/{n}, first at {:?}",
        t1.elapsed().as_secs_f64(),
        first_miss
    );
}
