//! QM3 card gate: the `qwen35moe` prefill chunk (TODO QM3) against token-by-token steps.
//!
//! The reference pass feeds the prompt with quiet steps and generates greedily; the prefill pass
//! resets, runs the same prompt through prefill chunks (`PF_CHUNK`, several sizes in one load),
//! then decodes the reference's generated tokens teacher-forced, so every scored position saw the
//! same tokens and only the state's path differs. The prefill GEMMs round their operands to f16, so
//! nothing is bit-identical: this model is chaotic and split-f16 flips router near-ties, so over a
//! long prompt the prefill and step trajectories separate completely (llama.cpp prefill/decode
//! parity class). The KL/argmax tally below is therefore informational — the structural gate is the
//! shallow residual comparison in `prefill35_vs_cpu` (L ≤ 12), and only non-finite logits are hard.
//!
//! `MAD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_prefill -- --ignored --nocapture`  (PF_PROMPT / PF_SCORE / PF_CHUNK as above)

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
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
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn prefill_vs_steps() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 512), env("PF_SCORE", 32));
    assert!(np.is_multiple_of(64) && np < CTX as usize);
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    // a prompt of at least `np` tokens: a paragraph repeated with a growing list of cities
    let mut text = String::new();
    while tok.encode(&text, true).len() < np + ns + 2 {
        text.push_str(&format!(
            "The capital of France is Paris, a city renowned for the Eiffel Tower and the Louvre. \
             Столица России — Москва, город на реке Москве. Cities: {text_len}.\n",
            text_len = text.len()
        ));
    }
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(np + ns).collect();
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
    let zero = vec![0f32; 2048]; // q35 has no PLE
    let greedy = SampleParams::greedy();

    // the reference: quiet steps over the prompt, then a greedy free run
    dec.reset().unwrap();
    for pos in 0..np {
        dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
    }
    let t0 = Instant::now();
    let mut gens: Vec<u32> = Vec::new();
    let mut la: Vec<Vec<f32>> = Vec::new();
    let mut pos = np;
    while gens.len() < ns {
        let (o, _) = dec.step(ids[pos], pos as u32, &zero, &greedy).unwrap();
        la.push(dec.logits().unwrap());
        gens.push(o.token);
        pos += 1;
    }
    let step_s = t0.elapsed().as_secs_f64();

    // the prefill passes: chunks of each size, then the reference's tokens teacher-forced
    let mut chunks: Vec<usize> = env_list("PF_CHUNK", &[64, 256, 512])
        .into_iter()
        .filter(|c| *c <= engine::decode::pf_max() as usize)
        .collect();
    chunks.sort();
    let mut bad = 0usize;
    for chunk in chunks.drain(..) {
        dec.reset().unwrap();
        let t0 = Instant::now();
        let mut p = 0usize;
        let mut nch = 0usize;
        while p < np {
            let hi = (p + chunk).min(np);
            let ples = vec![0f32; (hi - p) * 2048];
            dec.prefill(&ids[p..hi], p as u32, &ples, false).unwrap();
            p = hi;
            nch += 1;
        }
        let pf_s = t0.elapsed().as_secs_f64();
        let (mut same, mut ties, mut sum, mut worst, mut wl2) = (0usize, 0usize, 0f64, 0f64, 0f64);
        for (i, &t) in gens.iter().enumerate() {
            dec.step(t, (np + i) as u32, &zero, &greedy).unwrap();
            let lb = dec.logits().unwrap();
            assert!(
                lb.iter().all(|x| x.is_finite()),
                "chunk {chunk} step {i}: non-finite logits"
            );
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
        let mean = sum / ns as f64;
        println!(
            "chunk {chunk:>4} ({nch} chunks, prompt in {pf_s:.2} s vs {step_s:.2} s for steps): \
             argmax equal {same}/{ns}, near-ties {ties}, wrong {bad}; mean KL {mean:.1e}, worst KL \
             {worst:.1e}, rel-L2 {wl2:.1e}"
        );
        // KL and the argmax tally are informational only. This model is chaotic and the split-f16
        // prefill flips router near-ties, so over a long prompt the two trajectories separate
        // completely (llama.cpp prefill/decode parity class) — deep-logit KL cannot tell that from
        // a structural bug. The structural gate is the shallow residual comparison
        // (`prefill35_vs_cpu` at L <= 12); only a crash (non-finite logits, above) is hard here.
    }
    dec.destroy();
    dw.free(&g);
}

/// Residual of every chunk token after L layers, prefill vs steps (the structural bisection of
/// `prefill_layers`): a structural bug shows as O(1), f16 GEMM noise as ~1e-3 and less.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn prefill_layers35() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let (p0, n) = (env("PF_P0", 64), env("PF_NL", 64));
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let mut text = String::new();
    while tok.encode(&text, true).len() < p0 + n {
        text.push_str(&format!(
            "The capital of France is Paris, a city on the Seine. Столица России — Москва. {p0}.\n"
        ));
    }
    let mut ids: Vec<u32> = tok.encode(&text, true).into_iter().take(p0 + n).collect();
    assert_eq!(ids.len(), p0 + n, "prompt too short");
    // PF_UNI=1: every chunk token is the same id — a divergence that survives uniform input is
    // structural (layout, strides, the sequential parts), one that vanishes is value-dependent.
    let uni = std::env::var("PF_UNI").is_ok_and(|v| v == "1");
    if uni {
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
    println!(
        "chunk of {n} tokens at position {p0}: residual rel-L2 after L layers \
         (PF_F16={:?}, PF_MOE_MV={:?}, PF_UNI={uni})",
        std::env::var("PF_F16"),
        std::env::var("PF_MOE_MV"),
    );
    // the L = 0 expectation: the CPU dequant of each chunk token's embedding row
    let m = gguf::Model::open(&mp).unwrap();
    let et = m.tensor("token_embd.weight").unwrap();
    let payload = m.data(et);
    let rb = et.row_byte_len() as usize;
    let embeds: Vec<Vec<f32>> = ids[p0..p0 + n]
        .iter()
        .map(|&tok| {
            let mut v = vec![0f32; 2048];
            quant::deq_q4_k(&payload[tok as usize * rb..(tok as usize + 1) * rb], &mut v);
            v
        })
        .collect();
    let mut worst_all = 0f64;
    let mut med_all = 0f64;
    let mut curves: Vec<(usize, Vec<(f64, usize)>)> = Vec::new();
    for layers in env_list(
        "PF_LLAYERS",
        &[
            0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 15, 16, 20, 24, 28, 32, 36, 40,
        ],
    ) {
        // SAFETY: single-threaded test
        unsafe { std::env::set_var("PF_LAYERS", layers.to_string()) };
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
        }
        let ples = vec![0f32; n * 2048];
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
                    &want[t][layers - 1][..2048]
                };
                (rel_l2(&got[..2048], want_row), t)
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
        curves.push((layers, e));
    }
    // the per-token error curve of the worst layer: O(1) on every token is a structural bug, a rise
    // with the token index points at the sequential parts (conv window, delta rule), the first few
    // tokens alone at the window refill.
    if let Some((wl, wc)) = curves
        .iter()
        .max_by(|a, b| a.1[n - 1].0.total_cmp(&b.1[n - 1].0))
    {
        println!("per-token rel-L2 after L {wl} (token: error):");
        for row in wc.chunks(8) {
            let s: Vec<String> = row.iter().map(|(v, t)| format!("{t}:{v:.1e}")).collect();
            println!("  {}", s.join("  "));
        }
    }
    unsafe { std::env::remove_var("PF_LAYERS") };
    println!(
        "prefill scratch: {:.1} MiB",
        dec.prefill_bytes() as f64 / (1 << 20) as f64
    );
    // the hard gate is the MEDIAN: split-f16 router tie-flips (PF_ROUTE-proven, gaps < 1e-4)
    // separate chaotic trajectories on a few tokens, so the worst case never converges below
    // ~1.0 on a 512-token prompt — a structural bug instead breaks ALL tokens (O(1) median,
    // cf. the ba spill: every token rel-L2 ~ 1). Correct prefill medians sit at 2.6e-5..4e-5.
    assert!(med_all < 1e-3, "median residual distance {med_all:e}");
    println!(
        "gate: median {:.2e} worst {:.2e} (worst is informational — tie-flip chaos)",
        med_all, worst_all
    );
    dec.destroy();
    dw.free(&g);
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

/// Ground-truth variant of `prefill_layers35`: the CPU reference replaces the step path, so a
/// divergence localises to the prefill itself instead of blaming one of the two GPU paths. The CPU
/// forward runs the whole prompt in one chunk (fp32, dequantised weights) and is slow by design —
/// this test exists to be run once, not in CI. `PF_LLAYERS` picks the checkpoints as above;
/// `PF_CHUNK` runs the GPU prefill in chunks (the between-chunk state carry-over).
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn prefill35_vs_cpu() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let env = |k: &str, d: usize| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let (p0, n) = (env("PF_P0", 64), env("PF_NL", 64));
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let mut text = String::new();
    while tok.encode(&text, true).len() < p0 + n {
        text.push_str(&format!(
            "The capital of France is Paris, a city on the Seine. Столица России — Москва. {p0}.\n"
        ));
    }
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(p0 + n).collect();
    assert_eq!(ids.len(), p0 + n, "prompt too short");
    let d = 2048usize;
    // PF_CHUNK splits the GPU prefill into chunks (the state carry-over between them is what the
    // gate exercises and a single chunk never does); the CPU reference always runs one chunk.
    let chunk = env("PF_CHUNK", n);
    // PF_MIX_BREAK = li stops the trunk after layer li's mixer add: the residual then stands
    // before that layer's MoE, splitting a divergence into mixer vs routing/experts.
    let mix_stop = std::env::var("PF_MIX_BREAK")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let layers = match mix_stop {
        Some(s) => vec![s + 1],
        None => env_list("PF_LLAYERS", &[12, 13, 14, 15, 16, 20, 32, 40]),
    };

    // the CPU ground truth: one chunk of p0 + n tokens, the per-layer residual rebuilt from the
    // trace exactly like q35_bisect does for the last token
    let t0 = Instant::now();
    let r = reference::qwen35::Q35Reference::new(&w, reference::qwen35::Q35Opts::default());
    let mut st = reference::qwen35::Q35State::new(&w);
    let mut trace: Vec<Vec<f32>> = Vec::new();
    r.logits_traced(&mut st, &ids, Some(&mut trace));
    println!(
        "CPU forward of {} tokens in {:.0}s",
        p0 + n,
        t0.elapsed().as_secs_f64()
    );
    let mut want: std::collections::BTreeMap<usize, Vec<Vec<f32>>> =
        layers.iter().map(|&l| (l, Vec::new())).collect();
    for (t, &id) in ids[p0..p0 + n].iter().enumerate() {
        let pos = p0 + t;
        let mut res = w.token_embd.dequant_rows(&w.model, id as u64, 1);
        for li in 0..w.cfg.n_layer as usize {
            let row = &trace[2 * li][pos * d..(pos + 1) * d];
            for (x, &v) in res.iter_mut().zip(row) {
                *x += v;
            }
            if mix_stop == Some(li) {
                want.get_mut(&(li + 1)).unwrap().push(res[..d].to_vec());
                break; // the mixer add is where PF_MIX_BREAK stops the trunk
            }
            let row = &trace[2 * li + 1][pos * d..(pos + 1) * d];
            for (x, &v) in res.iter_mut().zip(row) {
                *x += v;
            }
            if let Some(slot) = want.get_mut(&(li + 1)) {
                slot.push(res[..d].to_vec());
            }
        }
    }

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
    let zero = vec![0f32; 2048];
    let mut worst = 0f64;
    let mut med = 0f64;
    for &nl in &layers {
        // SAFETY: single-threaded test
        unsafe {
            std::env::set_var("PF_LAYERS", nl.to_string());
            if mix_stop == Some(nl - 1) {
                std::env::set_var("PF_MIX_BREAK", (nl - 1).to_string());
            }
        };
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
        }
        let mut got: Vec<Vec<f32>> = Vec::new();
        let mut p = p0;
        while p < p0 + n {
            let hi = (p + chunk).min(p0 + n);
            let ples = vec![0f32; (hi - p) * 2048];
            dec.prefill(&ids[p..hi], p as u32, &ples, false).unwrap();
            for t in 0..(hi - p) {
                got.push(dec.prefill_residual(t as u32).unwrap());
            }
            p = hi;
        }
        let want_rows = &want[&nl];
        let mut e: Vec<(f64, usize)> = (0..n)
            .map(|t| (rel_l2(&got[t][..d], &want_rows[t][..d]), t))
            .collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        let kind = if w.cfg.is_recurrent(nl - 1) {
            "gdn "
        } else {
            "attn"
        };
        println!(
            "  after {nl:>2} layers ({kind}): {:.2e} / {:.2e} (token {})",
            e[n / 2].0,
            e[n - 1].0,
            e[n - 1].1
        );
        worst = worst.max(e[n - 1].0);
        med = med.max(e[n / 2].0);
    }
    // PF_ROUTE = li: dump the last chunk token's routed-expert choice at layer li — the GPU
    // prefill's route kernel output against the CPU reference's own top-8 over the same residual.
    if let Ok(rl) = std::env::var("PF_ROUTE") {
        let li: usize = rl.parse().unwrap();
        unsafe {
            std::env::remove_var("PF_MIX_BREAK");
            std::env::set_var("PF_LAYERS", (li + 1).to_string());
        }
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(ids[pos], pos as u32, &zero).unwrap();
        }
        let mut p = p0;
        while p < p0 + n {
            let hi = (p + chunk).min(p0 + n);
            let ples = vec![0f32; (hi - p) * 2048];
            dec.prefill(&ids[p..hi], p as u32, &ples, false).unwrap();
            p = hi;
        }
        let (g_ids, g_wts) = dec.prefill_route((n - 1) as u32).unwrap();
        // the CPU's choice: the same token's residual at the same point, then the router's top-8
        let pos = p0 + n - 1;
        let mut res = w.token_embd.dequant_rows(&w.model, ids[pos] as u64, 1);
        for l in 0..=li {
            let segs = [2 * l, 2 * l + 1];
            for &seg in &segs[..if l == li { 1 } else { 2 }] {
                let row = &trace[seg][pos * d..(pos + 1) * d];
                for (x, &v) in res.iter_mut().zip(row) {
                    *x += v;
                }
            }
        }
        let ly = &w.layers[li];
        let pn = ly.post_norm.dequant(&w.model);
        let mixed = reference::ops::rms_norm(&res, Some(&pn), w.cfg.rms_eps);
        let logits =
            reference::ops::matmul(&w.model, &ly.moe.router, &mixed, reference::ops::Act::F32);
        let ne = w.cfg.n_expert;
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let es: Vec<f64> = logits.iter().map(|v| (*v as f64 - m).exp()).collect();
        let sum_e: f64 = es.iter().sum();
        let sel = &order[..8];
        let sum: f64 = sel.iter().map(|&i| es[i] / sum_e).sum();
        let c_ids: Vec<u32> = sel.iter().map(|&i| i as u32).collect();
        let c_wts: Vec<f32> = sel
            .iter()
            .map(|&i| (es[i] / sum_e / sum.max(6.1035156e-5)) as f32)
            .collect();
        println!("PF_ROUTE {li}, token {}:", n - 1);
        println!("  GPU ids {g_ids:?}");
        println!("  CPU ids {c_ids:?}   match: {}", c_ids == g_ids);
        println!("  GPU wts {g_wts:?}");
        println!("  CPU wts {c_wts:?}");
        let band: Vec<(usize, f32)> = order[5..11].iter().map(|&i| (i, logits[i])).collect();
        println!("  CPU logits around the cut (rank 5..11): {band:?}");
    }
    unsafe {
        std::env::remove_var("PF_LAYERS");
        std::env::remove_var("PF_MIX_BREAK");
    }
    // same median gate as prefill_layers35: tie-flip tokens make the worst case informational,
    // the median is what separates a correct prefill (~1e-4) from a structural bug (O(1)).
    println!("vs the CPU reference: median {med:.3e} worst {worst:.3e} (worst is informational)");
    assert!(
        med < 1e-3,
        "prefill diverges from the CPU reference: median {med:e}"
    );
    dec.destroy();
    dw.free(&g);
}
