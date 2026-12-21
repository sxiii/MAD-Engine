//! AR2 card gate: the `qwen35` dense prefill chunk (TODO AR2) against token-by-token steps and
//! against the CPU reference.
//!
//! `prefill_vs_steps`: the reference pass feeds the prompt with quiet steps and scores its last
//! `PF_SCORE` tokens; the prefill pass resets, runs the same prompt through prefill chunks
//! (`PF_CHUNK`, several sizes in one load), then scores the very same tokens, so every position
//! saw the same input and only the state's path differs. The prefill GEMMs round their operands
//! to f16, so nothing is bit-identical: the gates are the finite logits (hard), the argmax tally
//! past the tie margin and a worst-KL drift band (the `arex2_e2e` calibration).
//!
//! `prefill_layers35d`: the structural bisection — the residual of every chunk token after L
//! layers, prefill vs steps: a structural bug shows as O(1) on every token, f16 GEMM noise as
//! ~1e-3 and less (`prefill_layers35`'s gate).
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf cargo test -p engine --release
//! --test arex2_prefill -- --ignored --nocapture`  (PF_PROMPT / PF_SCORE / PF_CHUNK as in
//! `q35_prefill.rs`)

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::qwen35dense::{Q35DOpts, Q35DReference, Q35DState};
use std::time::Instant;

/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie
/// (same calibration as `arex2_e2e.rs`).
const TIE: f32 = 0.5;
const CTX: u32 = 8192;
/// Live residual columns of the dense path.
const D: usize = 5120;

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

/// A prompt of at least `np + ns` tokens: a paragraph repeated with a growing list of cities.
fn prompt_ids(tok: &tokenizer::Tokenizer, np: usize, ns: usize) -> Vec<u32> {
    let mut text = String::new();
    while tok.encode(&text, true).len() < np + ns + 2 {
        text.push_str(&format!(
            "The capital of France is Paris, a city renowned for the Eiffel Tower and the Louvre. \
             Столица России — Москва, город на реке Москве. Cities: {text_len}.\n",
            text_len = text.len()
        ));
    }
    tok.encode(&text, true).into_iter().take(np + ns).collect()
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn prefill_vs_steps() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 512), env("PF_SCORE", 16));
    assert!(np.is_multiple_of(64) && np < CTX as usize);
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = prompt_ids(&tok, np, ns);
    assert_eq!(ids.len(), np + ns, "prompt too short");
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
    let zero = vec![0f32; 2048]; // no PLE; the step buffer slot stays zero
    let greedy = SampleParams::greedy();

    // the reference: quiet steps over the prompt, then scored steps over its last `ns` tokens —
    // both passes consume the very same token sequence, so a KL or an argmax past the gates is a
    // prefill bug, not trajectory chaos (the `q35_prefill` free-run comparison is informational)
    dec.reset().unwrap();
    for pos in 0..np {
        dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
    }
    let t0 = Instant::now();
    let mut la: Vec<Vec<f32>> = Vec::new();
    for pos in np..np + ns {
        dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
        la.push(dec.logits().unwrap().to_vec());
    }
    let step_s = t0.elapsed().as_secs_f64();

    // the prefill passes: chunks of each size, then the reference's tokens teacher-forced
    let mut chunks: Vec<usize> = env_list("PF_CHUNK", &[64, 256, 512])
        .into_iter()
        .filter(|c| *c <= engine::decode::pf_max() as usize)
        .collect();
    chunks.sort();
    let mut bad_all = 0usize;
    let mut fails: Vec<String> = Vec::new();
    for chunk in chunks.drain(..) {
        dec.reset().unwrap();
        let t0 = Instant::now();
        let mut p = 0usize;
        let mut nch = 0usize;
        while p < np {
            let hi = (p + chunk).min(np);
            let ples = vec![0f32; (hi - p) * D];
            dec.prefill(&ids[p..hi], p as u32, &ples, false).unwrap();
            p = hi;
            nch += 1;
        }
        let pf_s = t0.elapsed().as_secs_f64();
        let (mut same, mut ties, mut sum, mut worst, mut wl2, mut bad) =
            (0usize, 0usize, 0f64, 0f64, 0f64, 0usize);
        for i in 0..ns {
            dec.step(ids[np + i], (np + i) as u32, &zero, &greedy)
                .unwrap();
            let lb = dec.logits().unwrap();
            if !lb.iter().all(|x| x.is_finite()) {
                fails.push(format!("chunk {chunk} step {i}: non-finite logits"));
                break;
            }
            let k = kl(&softmax(&la[i]), &softmax(&lb));
            sum += k;
            worst = worst.max(k);
            wl2 = wl2.max(rel_l2(&lb, &la[i]));
            let (ct, gt) = (argmax(&lb), argmax(&la[i]));
            if ct == gt {
                same += 1;
            } else {
                let m = (la[i][gt] - la[i][ct]) as f64;
                println!("  chunk {chunk} step {i}: steps {gt}, prefill {ct}, margin {m:.4}");
                if m > TIE as f64 {
                    bad += 1;
                } else {
                    ties += 1;
                }
            }
        }
        bad_all += bad;
        let mean = sum / ns as f64;
        println!(
            "chunk {chunk:>4} ({nch} chunks, prompt in {pf_s:.2} s vs {step_s:.2} s for steps): \
             argmax equal {same}/{ns}, near-ties {ties}, wrong {bad}; mean KL {mean:.1e}, worst KL \
             {worst:.1e}, rel-L2 {wl2:.1e}"
        );
        // the gates: no argmax past the tie margin, and the logits stay inside the e2e's drift
        // band over the scored steps (the prefill's f16 GEMM noise compounds over the steps)
        if bad != 0 {
            fails.push(format!("chunk {chunk}: {bad} steps past the greedy margin"));
        }
        if worst >= 0.25 {
            fails.push(format!("chunk {chunk}: worst KL {worst:.2e}"));
        }
    }
    // free before the gates: a failed gate must not leak the model into the next test
    dec.destroy();
    dw.free(&g);
    assert!(fails.is_empty(), "{}", fails.join("; "));
    assert_eq!(bad_all, 0);
}

/// The prompt through prefill, one scored step, against the CPU reference's logits on the same
/// prompt — the prefill's own parity (not the step path's): a KL past the band or an argmax past
/// the tie margin is a prefill bug.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn prefill_vs_reference() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let np: usize = std::env::var("PF_PROMPT")
        .ok()
        .map_or(256, |v| v.parse().unwrap());
    assert!(np.is_multiple_of(64) && np < CTX as usize);
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = prompt_ids(&tok, np, 2);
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
    dec.reset().unwrap();
    let t0 = Instant::now();
    let mut p = 0usize;
    while p < np {
        let hi = (p + 512).min(np);
        dec.prefill(&ids[p..hi], p as u32, &vec![0f32; (hi - p) * D], false)
            .unwrap();
        p = hi;
    }
    let (o, _) = dec
        .step(
            ids[np],
            np as u32,
            &vec![0f32; 2048],
            &SampleParams::greedy(),
        )
        .unwrap();
    let lb = dec.logits().unwrap();
    let dt = t0.elapsed().as_secs_f64();
    let finite = lb.iter().all(|x| x.is_finite());
    let r = Q35DReference::new(&w, Q35DOpts::default());
    let mut st = Q35DState::new(&w);
    // the GPU consumed `ids[0..=np]` (the prefill's prompt + the scored step's token); the
    // reference must consume exactly those to predict the same next token
    let lg = r.logits(&mut st, &ids[..np + 1]);
    let (k, l2) = (kl(&softmax(&lg), &softmax(&lb)), rel_l2(&lb, &lg));
    let (ct, gt) = (argmax(&lb), argmax(&lg));
    let margin = lg[ct] - lg[gt];
    println!(
        "prefill {np} + 1 step in {dt:.2} s: argmax prefill {ct}, reference {gt} (margin \
         {margin:.4}), KL {k:.2e}, rel-L2 {l2:.2e}"
    );
    let _ = o;
    // free before the gates: a failed gate must not leak the model into the next test
    dec.destroy();
    dw.free(&g);
    // the prefill's f16 GEMM noise is a magnitude looser than the decode step's 2.5e-2 parity
    // gate (AR1); the argmax is the signal
    assert!(finite, "non-finite logits");
    assert!(k < 0.1, "prefill KL {k:.2e} past the gate");
    assert!(
        margin <= TIE,
        "prefill argmax {ct} != reference {gt} (margin {margin:.4})"
    );
}

/// Residual of every chunk token after L layers, prefill vs steps (the structural bisection):
/// `PF_LAYERS` cuts the prefill trunk, the steps run whole and their per-layer snapshots are the
/// ground truth. A structural bug shows as O(1) on every token, f16 GEMM noise as ~1e-3 and less.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn prefill_layers35d() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let (p0, n) = (env("PF_P0", 64), env("PF_NL", 64));
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let mut ids = prompt_ids(&tok, p0 + n, 0);
    ids.truncate(p0 + n);
    // PF_UNI=1: every chunk token is the same id — a divergence that survives uniform input is
    // structural (layout, strides, the sequential parts)
    if std::env::var("PF_UNI").is_ok_and(|v| v == "1") {
        let t = ids[p0];
        for v in ids[p0..].iter_mut() {
            *v = t;
        }
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        8192,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let zero = vec![0f32; 2048];
    dec.enable_snapshots().unwrap();
    // reference: the residual after every layer of every chunk token, fed step by step
    dec.reset().unwrap();
    let mut want: Vec<Vec<Vec<f32>>> = Vec::new();
    for pos in 0..p0 + n {
        dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
        if pos >= p0 {
            want.push(dec.snapshots().unwrap().res.clone());
        }
    }
    // the L = 0 expectation: the CPU dequant of each chunk token's embedding row
    let m = gguf::Model::open(&mp).unwrap();
    let et = m.tensor("token_embd.weight").unwrap();
    let payload = m.data(et);
    let rb = et.row_byte_len() as usize;
    let embeds: Vec<Vec<f32>> = ids[p0..p0 + n]
        .iter()
        .map(|&tok| {
            let mut v = vec![0f32; D];
            quant::deq_iq4_xs(&payload[tok as usize * rb..(tok as usize + 1) * rb], &mut v);
            v
        })
        .collect();
    let mut worst_all = 0f64;
    let mut med_all = 0f64;
    for layers in env_list(
        "PF_LLAYERS",
        &[0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64],
    ) {
        // SAFETY: single-threaded test
        unsafe { std::env::set_var("PF_LAYERS", layers.to_string()) };
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
        }
        let ples = vec![0f32; n * D];
        dec.prefill(&ids[p0..p0 + n], p0 as u32, &ples, false)
            .unwrap();
        let mut e: Vec<(f64, usize)> = (0..n)
            .map(|t| {
                let got = dec.prefill_residual(t as u32).unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "layer {layers} token {t}: not finite"
                );
                let want_row: &[f32] = if layers == 0 {
                    &embeds[t]
                } else {
                    &want[t][layers - 1][..D]
                };
                (rel_l2(&got[..D], want_row), t)
            })
            .collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "  L {layers:>2}: {:.2e} / {:.2e} (token {})",
            e[n / 2].0,
            e[n - 1].0,
            e[n - 1].1
        );
        worst_all = worst_all.max(e[n - 1].0);
        med_all = med_all.max(e[n / 2].0);
    }
    unsafe { std::env::remove_var("PF_LAYERS") };
    println!(
        "prefill scratch: {:.1} MiB",
        dec.prefill_bytes() as f64 / (1 << 20) as f64
    );
    // free before the gate: a failed gate must not leak the model into the next test
    dec.destroy();
    dw.free(&g);
    // the hard gate is the MEDIAN (the `q35_prefill` calibration): a structural bug breaks every
    // token at O(1); the f16 GEMM noise of a correct prefill sits at ~1e-4
    println!("gate: median {:.2e} worst {:.2e}", med_all, worst_all);
    assert!(med_all < 1e-3, "median residual distance {med_all:e}");
}

/// A comma-separated list, or the defaults.
fn env_list(key: &str, defaults: &[usize]) -> Vec<usize> {
    match std::env::var(key) {
        Ok(v) => v
            .split(',')
            .map(|s| s.trim().parse().expect("number"))
            .collect(),
        Err(_) => defaults.to_vec(),
    }
}
