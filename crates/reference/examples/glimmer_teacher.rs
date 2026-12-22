//! Teacher-forced check of Muse Glimmer greedy generation against a
//! `tensor-dump-glimmer --gen` dump (MG2). Unlike `glimmer_generate` (free-running, where the
//! first numeric flip cascades), this feeds llama.cpp's own tokens back, so each step's
//! distribution is compared on the *same* prefix as llama's. `gen.txt` carries llama's
//! top-1/top-2 ids and logits per step; a step counts as a hard miss only when our top-1
//! differs from llama's top-1 while llama's top-1/top-2 margin is >= 0.25 (well above the
//! LlamaCpu emulation noise seen in `tests/glimmer_parity.rs`); a flip inside a near-tie
//! (our top-1 == llama's top-2) is numeric, not a spec error.
//!   glimmer_teacher DIR ID,ID,... [--n N] [--llama-cpu]
use reference::glimmer::{GlimmerOpts, GlimmerReference, GlimmerState};
use reference::ops::Act;

fn top2(logits: &[f32]) -> [(usize, f32); 2] {
    let (mut a, mut b) = (0usize, 1usize);
    for i in 2..logits.len() {
        if logits[i] > logits[a] {
            b = a;
            a = i;
        } else if logits[i] > logits[b] {
            b = i;
        }
    }
    [(a, logits[a]), (b, logits[b])]
}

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
    // gen.txt: "id top1_logit top2_id top2_logit"
    let steps: Vec<(u32, f32, u32, f32)> = std::fs::read_to_string(dir.join("gen.txt"))
        .unwrap()
        .lines()
        .take(n)
        .map(|l| {
            let f: Vec<f32> = l.split_whitespace().map(|s| s.parse().unwrap()).collect();
            (f[0] as u32, f[1], f[2] as u32, f[3])
        })
        .collect();
    assert_eq!(steps.len(), n, "gen.txt shorter than --n");

    let mut st = GlimmerState::new(&w);
    let t0 = std::time::Instant::now();
    let mut logits = r.logits(&mut st, &prompt);
    eprintln!("prompt forward: {:.1} s", t0.elapsed().as_secs_f64());
    let (mut exact, mut near_ties, mut hard) = (0u32, 0u32, 0u32);
    for (i, &(exp1, exp1_l, exp2, exp2_l)) in steps.iter().enumerate() {
        let [o1, o2] = top2(&logits);
        let margin = exp1_l - exp2_l;
        if o1.0 as u32 == exp1 {
            exact += 1;
        } else if o1.0 as u32 == exp2 && margin < 0.25 {
            near_ties += 1;
            eprintln!(
                "step {i:3}: NEAR-TIE ours {} ({:.3}) / {} ({:.3})  llama {} ({:.3}) / {} ({:.3}) margin {:.3}",
                o1.0, o1.1, o2.0, o2.1, exp1, exp1_l, exp2, exp2_l, margin
            );
        } else {
            hard += 1;
            eprintln!(
                "step {i:3}: HARD ours {} ({:.3}) / {} ({:.3})  llama {} ({:.3}) / {} ({:.3}) margin {:.3}",
                o1.0, o1.1, o2.0, o2.1, exp1, exp1_l, exp2, exp2_l, margin
            );
        }
        logits = r.logits(&mut st, &[exp1]); // teacher-forced: llama's token, not ours
    }
    eprintln!(
        "{n} teacher-forced steps in {:.1} s; exact {exact}, near-tie flips {near_ties}, hard misses {hard}",
        t0.elapsed().as_secs_f64()
    );
}
