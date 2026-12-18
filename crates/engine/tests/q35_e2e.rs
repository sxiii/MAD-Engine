//! QM3 card smoke: the qwen35moe GPU decode step (record35: plain residual, dense attention, silu
//! GDN) generates greedily; the QM2 CPU reference (`reference::qwen35`) is then run teacher-forced on
//! the same tokens and every step is compared: argmax, KL(p_cpu ‖ p_gpu), logits rel-L2. A step where
//! the oracle would have picked another token counts as wrong only past its margin (near-tie), the
//! same gate as `e2e.rs`. The prompt is fed one token at a time (the q35 prefill graph is QM4).
//!
//! `AMD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_e2e -- --ignored --nocapture`  (E2E_Q35_N = generated tokens, default 32)

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::qwen35::{Q35Opts, Q35Reference, Q35State};
use std::time::Instant;

/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie
/// (same calibration as `e2e.rs`).
const TIE: f32 = 0.5;
const CTX: u32 = 8192;

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|v| (*v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b.max(1e-300)).ln())
        .sum()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n).sqrt()
}
fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for i in 1..v.len() {
        if v[i] > v[m] {
            m = i;
        }
    }
    m
}

#[test]
#[ignore = "needs the GPU and AMD_ENGINE_QWEN36"]
fn greedy_vs_q35_reference() {
    let Ok(mp) = std::env::var("AMD_ENGINE_QWEN36") else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let n_gen: usize = std::env::var("E2E_Q35_N").map_or(32, |s| s.parse().unwrap());
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        (
            "fact",
            tok.encode("The capital of France is", true),
        ),
        ("ru", tok.encode("Столица России —", true)),
    ];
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
    let (nd, nb) = dec.launches();
    println!("q35 decode step: {nd} dispatches, {nb} barriers");
    let zero = vec![0f32; 2048]; // q35 has no PLE; the step buffer slot stays zero
    let r = Q35Reference::new(&w, Q35Opts::default());
    let mut bad = 0usize;
    for (name, ids) in &prompts {
        dec.reset().unwrap();
        let np = ids.len();
        let mut seq = ids.clone();
        let mut gl: Vec<Vec<f32>> = Vec::new();
        let mut pos = 0usize;
        let t0 = Instant::now();
        while gl.len() < n_gen {
            let (o, _) = dec.step(seq[pos], pos as u32, &zero, &SampleParams::greedy()).unwrap();
            if pos + 1 >= np {
                gl.push(dec.logits().unwrap());
                seq.push(o.token);
            }
            pos += 1;
        }
        let dt = t0.elapsed().as_secs_f64();
        // oracle, teacher-forced on the GPU's tokens
        let mut st = Q35State::new(&w);
        let (mut same, mut ties, mut wkl, mut wl2) = (0usize, 0usize, 0f64, 0f64);
        let mut lg = r.logits(&mut st, &ids);
        for (i, g) in gl.iter().enumerate() {
            assert!(
                g.iter().all(|x| x.is_finite()),
                "{name} step {i}: non-finite GPU logits"
            );
            wkl = wkl.max(kl(&softmax(&lg), &softmax(g)));
            wl2 = wl2.max(rel_l2(g, &lg));
            let gt = seq[np + i] as usize;
            let ct = argmax(&lg);
            if ct == gt {
                same += 1;
            } else {
                let m = lg[ct] - lg[gt];
                println!("  {name} step {i}: GPU {gt}, oracle {ct}, margin {m:.4}");
                if m > TIE {
                    bad += 1;
                } else {
                    ties += 1;
                }
            }
            let t = seq[np + i];
            lg = r.logits(&mut st, &[t]);
        }
        let text = String::from_utf8_lossy(&tok.decode(&seq[np..])).into_owned();
        println!(
            "{name}: {np} prompt + {n_gen} gen in {dt:.1} s ({ms:.2} ms/token): argmax equal {same}, \
             near-ties {ties}, wrong {bad}; worst KL {wkl:.1e}, rel-L2 {wl2:.1e}; {tail}",
            ms = 1e3 * dt / (np + n_gen) as f64,
            tail = text.chars().take(200).collect::<String>()
        );
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0, "GPU decode diverged from the QM2 reference");
}