//! AR2 card smoke: the `qwen35` dense (BAAI AREX-2 27B) GPU decode step (record35: plain residual,
//! dense attention 24 / 4 × 256, silu GDN at inner 6144 / rank 48, dense FFN at 17408) generates
//! greedily; the CPU reference (`reference::qwen35dense`) is then run teacher-forced on the same
//! tokens and every step is compared: argmax, KL(p_cpu ‖ p_gpu), logits rel-L2 — the same gates as
//! `q35_e2e.rs`. The prompt is fed one token at a time (the dense prefill graph is TODO AR2).
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf cargo test -p engine --release
//! --test arex2_e2e -- --ignored --nocapture`  (E2E_AREX2_N = generated tokens, default 32)

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::qwen35dense::{Q35DOpts, Q35DReference, Q35DState};
use std::time::Instant;

/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie
/// (same calibration as `q35_e2e.rs`).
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
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn greedy_vs_q35d_reference() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let n_gen: usize = std::env::var("E2E_AREX2_N").map_or(32, |s| s.parse().unwrap());
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("fact", tok.encode("The capital of France is", true)),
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
    println!("arex2 decode step: {nd} dispatches, {nb} barriers");
    let zero = vec![0f32; 2048]; // no PLE; the step buffer slot stays zero
    let r = Q35DReference::new(&w, Q35DOpts::default());
    let mut bad = 0usize;
    for (name, ids) in &prompts {
        dec.reset().unwrap();
        let np = ids.len();
        let mut seq = ids.clone();
        let mut gl: Vec<Vec<f32>> = Vec::new();
        let mut pos = 0usize;
        let t0 = Instant::now();
        while gl.len() < n_gen {
            let (o, _) = dec
                .step(seq[pos], pos as u32, &zero, &SampleParams::greedy())
                .unwrap();
            if pos + 1 >= np {
                gl.push(dec.logits().unwrap());
                seq.push(o.token);
            }
            pos += 1;
        }
        let dt = t0.elapsed().as_secs_f64();
        // oracle, teacher-forced on the GPU's tokens
        let mut st = Q35DState::new(&w);
        let (mut same, mut ties, mut wkl, mut wl2) = (0usize, 0usize, 0f64, 0f64);
        let mut lg = r.logits(&mut st, ids);
        for (i, g) in gl.iter().enumerate() {
            assert!(
                g.iter().all(|x| x.is_finite()),
                "{name} step {i}: non-finite GPU logits"
            );
            let (ki, li) = (kl(&softmax(&lg), &softmax(g)), rel_l2(g, &lg));
            if ki > 2.5e-2 {
                println!("  {name} step {i}: KL {ki:.3e}, rel-L2 {li:.3e}");
            }
            wkl = wkl.max(ki);
            wl2 = wl2.max(li);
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
            lg = r.logits(&mut st, &seq[np + i..np + i + 1]);
        }
        let toks = ids.len() + n_gen;
        println!(
            "{name}: {same}/{n_gen} greedy agree ({ties} near-ties), max KL {:.2e}, rel-L2 {:.2e}, {:.1} tok/s",
            wkl,
            wl2,
            toks as f64 / dt
        );
        // Free-running gates: the greedy agreement is the signal (QM3's `q35_e2e` asserts only
        // that). KL and rel-L2 drift up over the steps — rounding in the GDN state and the f16
        // K/V cache compounds; the calibration for the qwen4exp e2e has the oracle against
        // itself at rel-L2 8.5e-2 / KL 0.37 over 3000 tokens. The strict one-step parity gate
        // (KL 2.5e-2) lives in the AR1 reference parity and the `arex2_bisect` prefixes.
        assert!(wkl < 0.25, "{name}: KL {wkl:.2e} past the drift gate");
        assert!(wl2 < 0.15, "{name}: rel-L2 {wl2:.2e} past the drift gate");
        assert_eq!(bad, 0, "{name}: {bad} steps past the greedy margin");
    }
}
