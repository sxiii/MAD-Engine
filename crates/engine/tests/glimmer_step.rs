//! MG3 card smoke: the `muse-glimmer` plain step (52 attention-only layers, SWA/global
//! pattern) generates greedily; the MG2 CPU reference (`reference::glimmer`, `Act::F32`
//! oracle) is then run teacher-forced on the same tokens and every generated position is
//! compared: KL, rel-L2, argmax. A different greedy pick counts as wrong only past its
//! margin (`TIE`, same calibration as `e2e.rs` / `q35_e2e.rs`). The prompt is fed one
//! token at a time (prefill is MG5). Needs a free card:
//!
//! `MAD_ENGINE_GLIMMER=… cargo test -p engine --release --test glimmer_step -- --ignored --nocapture`
//! (`E2E_GLIMMER_N` = generated tokens, default 8)

use engine::glimmer::GlimmerStep;
use engine::weights::load;
use gpu::Gpu;
use reference::glimmer::{GlimmerOpts, GlimmerReference, GlimmerState};
use reference::ops::Act;
use std::time::Instant;

const TIE: f32 = 0.5;
const CAP: u32 = 4096;

// Token ids decoded from the pinned GGUF's byte-level vocab (see reference/tests/glimmer_smoke.rs).
const PROMPTS: &[(&str, &[u32])] = &[
    ("hello", &[200000, 19873, 3817]),
    ("capital", &[200000, 954, 7963, 323, 11698, 373]),
    ("code", &[200000, 14899, 3081, 504, 367, 105]),
];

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

/// Layer bisection for the plain step: run the GPU with the trunk cut to `n` layers
/// and compare against the reference's `logits_upto` on a fresh state; report the first
/// `n` whose GPU logits are non-finite or whose KL exceeds the gate. Debug aid for MG3.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_step_bisect_layers() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let r = GlimmerReference::new(&w, GlimmerOpts { act: Act::F32 });
    for n in 0..=w.cfg.n_layer {
        // three identical runs of the same n: exposes non-determinism
        let mut gpu_logits: Vec<f32> = Vec::new();
        for rep in 0..3 {
            let mut rec = g.record_span().unwrap();
            step.record_step_n(&mut rec, 200000, 0, n);
            let cmds = rec.finish().unwrap();
            g.run(&cmds).unwrap();
            let mut bytes = vec![0u8; step.logits_buffer().size as usize];
            g.download(step.logits_buffer(), 0, &mut bytes).unwrap();
            let lg: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            println!(
                "layers={n} rep {rep}: first 4 {:?} argmax {} finite {}",
                &lg[..4],
                argmax(&lg),
                lg.iter().all(|x| x.is_finite())
            );
            if rep == 0 {
                gpu_logits = lg;
            }
        }
        let gpu_logits = gpu_logits;
        if !gpu_logits.iter().all(|x| x.is_finite()) {
            println!("layers={n}: NON-FINITE GPU logits");
            break;
        }
        let mut st = GlimmerState::new(&w);
        let ref_logits = r.logits_upto(&mut st, &[200000], n);
        let k = kl(&softmax(&ref_logits), &softmax(&gpu_logits));
        let l2 = rel_l2(&gpu_logits, &ref_logits);
        println!("layers={n}: kl {k:.3e} rel-L2 {l2:.3e} argmax_gpu {} argmax_ref {}", argmax(&gpu_logits), argmax(&ref_logits));
        if k >= 2.5e-2 {
            println!("layers={n}: FIRST KL ABOVE GATE");
            break;
        }
    }
    step.destroy(&g);
    dw.free(&g);
}

/// Embed-only debug: GPU embedding gather + unit-weight RMS norm vs the CPU dequant
/// (`model::View::dequant_rows` + `reference::ops::rms_norm`) for the BOS token.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_embed_debug() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let mut rec = g.record_span().unwrap();
    step.record_embed_raw(&mut rec, 200000);
    let cmds = rec.finish().unwrap();
    g.run(&cmds).unwrap();
    let mut bytes = vec![0u8; step.res_buffer().size as usize];
    g.download(step.res_buffer(), 0, &mut bytes).unwrap();
    let gpu_raw: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let cpu_raw = w.token_embd.dequant_rows(&w.model, 200000, 1);
    println!(
        "raw embed vs CPU: max_abs_diff {:.3e}, first 4 gpu {:?} cpu {:?}",
        gpu_raw
            .iter()
            .zip(&cpu_raw)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max),
        &gpu_raw[..4],
        &cpu_raw[..4]
    );
    let mut ones_bytes = vec![0u8; 16 * 4];
    g.download(step.ones_buffer(), 0, &mut ones_bytes).unwrap();
    println!(
        "ones first 16: {:?}",
        ones_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect::<Vec<_>>()
    );
    for b in 0..26 {
        let mut bad_subs = String::new();
        for s in 0..8 {
            let d = gpu_raw[b * 256 + s * 32..b * 256 + (s + 1) * 32]
                .iter()
                .zip(&cpu_raw[b * 256 + s * 32..b * 256 + (s + 1) * 32])
                .map(|(a, e)| (a - e).abs())
                .fold(0.0f32, f32::max);
            if d > 1e-4 {
                bad_subs.push_str(&format!(" sub{s}:{d:.3}"));
            }
        }
        if !bad_subs.is_empty() {
            println!("raw block {b}: bad{bad_subs}");
        }
    }
    let mut rec = g.record_span().unwrap();
    step.record_head_norm_only(&mut rec, 200000);
    let cmds = rec.finish().unwrap();
    g.run(&cmds).unwrap();
    let mut bytes = vec![0u8; step.fin_buffer().size as usize];
    g.download(step.fin_buffer(), 0, &mut bytes).unwrap();
    let fin: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    println!(
        "fin: finite {} max_abs {} first 4 {:?}",
        fin.iter().all(|x| x.is_finite()),
        fin.iter().map(|x| x.abs()).fold(0.0f32, f32::max),
        &fin[..4]
    );
    let mut rec = g.record_span().unwrap();
    step.record_head_matvec_only(&mut rec, 200000);
    let cmds = rec.finish().unwrap();
    g.run(&cmds).unwrap();
    let mut bytes = vec![0u8; step.logits_buffer().size as usize];
    g.download(step.logits_buffer(), 0, &mut bytes).unwrap();
    let raw_logits: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n_bad = raw_logits.iter().filter(|x| !x.is_finite()).count();
    println!(
        "pre-head logits: finite {} n_bad {n_bad} max_abs {}",
        raw_logits.iter().all(|x| x.is_finite()),
        raw_logits.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
    );
    // CPU counterparts for the head: fin and the raw output matvec (pre scale/softcap).
    let onorm = w.output_norm.dequant(&w.model);
    let cpu_fin = reference::ops::rms_norm(&cpu_raw, Some(&onorm), w.cfg.rms_eps);
    println!(
        "fin vs CPU: max_abs_diff {:.3e} cpu max_abs {}",
        fin.iter()
            .zip(&cpu_fin)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max),
        cpu_fin.iter().map(|x| x.abs()).fold(0.0f32, f32::max)
    );
    let cpu_raw_logits = reference::ops::matmul(
        &w.model,
        &w.output,
        &cpu_fin,
        reference::ops::Act::F32,
    );
    println!(
        "pre-head logits vs CPU: max_abs_diff {:.3e} cpu max_abs {} gpu first 4 {:?} cpu first 4 {:?}",
        raw_logits
            .iter()
            .zip(&cpu_raw_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max),
        cpu_raw_logits.iter().map(|x| x.abs()).fold(0.0f32, f32::max),
        &raw_logits[..4],
        &cpu_raw_logits[..4]
    );
    // Head in isolation: post-head logits vs the CPU reference (n=0 trunk) and vs the
    // manual tanh transform of the GPU pre-head logits.
    let mut rec = g.record_span().unwrap();
    step.record_head_only(&mut rec);
    let cmds = rec.finish().unwrap();
    g.run(&cmds).unwrap();
    let mut bytes = vec![0u8; step.logits_buffer().size as usize];
    g.download(step.logits_buffer(), 0, &mut bytes).unwrap();
    let post_head: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let manual: Vec<f32> = raw_logits
        .iter()
        .map(|x| ((x * w.cfg.logit_scale as f32) / w.cfg.logit_softcap as f32).tanh()
            * w.cfg.logit_softcap as f32)
        .collect();
    println!(
        "post-head vs manual: max_abs_diff {:.3e}",
        post_head
            .iter()
            .zip(&manual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    );
    println!(
        "post-head first 4 {:?} manual first 4 {:?} pre-head first 4 {:?}",
        &post_head[..4],
        &manual[..4],
        &raw_logits[..4]
    );
    let mut st = GlimmerState::new(&w);
    let ref0 = GlimmerReference::new(&w, GlimmerOpts { act: Act::F32 }).logits_upto(&mut st, &[200000], 0);
    println!(
        "post-head vs reference logits_upto(0): max_abs_diff {:.3e} argmax_gpu {} argmax_ref {}",
        post_head
            .iter()
            .zip(&ref0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max),
        argmax(&post_head),
        argmax(&ref0)
    );
    let mut rec = g.record_span().unwrap();
    step.record_embed_only(&mut rec, 200000);
    let cmds = rec.finish().unwrap();
    g.run(&cmds).unwrap();
    let mut bytes = vec![0u8; step.res_buffer().size as usize];
    g.download(step.res_buffer(), 0, &mut bytes).unwrap();
    let gpu_res: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    println!("gpu_res len {} finite {} max_abs {}", gpu_res.len(), gpu_res.iter().all(|x| x.is_finite()), gpu_res.iter().map(|x| x.abs()).fold(0.0f32, f32::max));
    let raw = w.token_embd.dequant_rows(&w.model, 200000, 1);
    let expect = reference::ops::rms_norm(&raw, None, w.cfg.rms_eps);
    let dmax = gpu_res
        .iter()
        .zip(&expect)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("embed vs CPU: max_abs_diff {dmax:.3e} (raw max_abs {})", raw.iter().map(|x| x.abs()).fold(0.0f32, f32::max));
    println!("first 8 gpu: {:?}", &gpu_res[..8]);
    println!("first 8 expect: {:?}", &expect[..8]);
    let mean_sq = |x: &[f32]| x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / x.len() as f64;
    println!(
        "mean_sq raw[0..2048] {:.6} raw full {:.6} ratio {:.4} sqrt {:.4}",
        mean_sq(&raw[..2048]),
        mean_sq(&raw),
        mean_sq(&raw[..2048]) / mean_sq(&raw),
        (mean_sq(&raw[..2048]) / mean_sq(&raw)).sqrt()
    );
    println!(
        "at 2048: gpu {:.6} raw {:.6} expect {:.6}; at 2049: gpu {:.6} raw {:.6} expect {:.6}",
        gpu_res[2048], raw[2048], expect[2048], gpu_res[2049], raw[2049], expect[2049]
    );
    let tail_vs_raw = gpu_res[2048..]
        .iter()
        .zip(&raw[2048..])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("gpu[2048..] vs raw: max_abs_diff {tail_vs_raw:.3e} (0 => only first 2048 normalised)");
    for b in 0..26 {
        let bd = gpu_res[b * 256..(b + 1) * 256]
            .iter()
            .zip(&expect[b * 256..(b + 1) * 256])
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        println!("block {b}: max_abs_diff {bd:.3e}");
    }
    step.destroy(&g);
    dw.free(&g);
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_plain_step_matches_reference() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let n_gen: usize = std::env::var("E2E_GLIMMER_N").map_or(8, |s| s.parse().unwrap());
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let r = GlimmerReference::new(&w, GlimmerOpts { act: Act::F32 });
    let (mut bad, mut worst_kl) = (0usize, 0f64);
    for (name, ids) in PROMPTS {
        // GPU: prompt one token at a time, then free-running greedy
        let mut seq = ids.to_vec();
        let mut gl: Vec<Vec<f32>> = Vec::new();
        let t0 = Instant::now();
        for pos in 0..ids.len() + n_gen {
            let tok = seq[pos];
            let mut rec = g.record_span().unwrap();
            step.record_step(&mut rec, tok, pos as u32);
            let cmds = rec.finish().unwrap();
            g.run(&cmds).unwrap();
            let mut bytes = vec![0u8; step.logits_buffer().size as usize];
            g.download(step.logits_buffer(), 0, &mut bytes).unwrap();
            let logits: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            assert!(
                logits.iter().all(|x| x.is_finite()),
                "{name} pos {pos}: non-finite GPU logits"
            );
            if pos + 1 >= ids.len() {
                let next = argmax(&logits) as u32;
                gl.push(logits);
                seq.push(next);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        // oracle, teacher-forced on the GPU's tokens
        let mut st = GlimmerState::new(&w);
        let (mut same, mut ties, mut wkl, mut wl2) = (0usize, 0usize, 0f64, 0f64);
        let mut lg = r.logits(&mut st, ids);
        for (i, gpu_logits) in gl.iter().enumerate() {
            wkl = wkl.max(kl(&softmax(&lg), &softmax(gpu_logits)));
            worst_kl = worst_kl.max(wkl);
            wl2 = wl2.max(rel_l2(gpu_logits, &lg));
            let gt = seq[ids.len() + i] as usize;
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
            lg = r.logits(&mut st, &[gt as u32]);
        }
        println!(
            "{name}: {} prompt + {n_gen} gen in {dt:.1} s ({ms:.1} ms/token): argmax equal {same}, \
             near-ties {ties}, wrong {bad}; worst KL {wkl:.1e}, rel-L2 {wl2:.1e}",
            ids.len(),
            ms = 1e3 * dt / (ids.len() + n_gen) as f64
        );
    }
    step.destroy(&g);
    dw.free(&g);
    assert_eq!(bad, 0, "GPU plain step diverged from the MG2 reference");
    assert!(
        worst_kl < 2.5e-2,
        "worst KL {worst_kl:.3e} vs MG2 reference, gate 2.5e-2"
    );
}

/// Layer-0 stage bisection: run `record_layer0_upto` stage by stage, dump the
/// stage's key buffer (finite / max_abs / first 4), then the head from `res`.
/// Stops at the first non-finite intermediate.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_layer0_stages() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let dl = |buf: &gpu::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        g.download(buf, 0, &mut bytes).unwrap();
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let show = |name: &str, v: &[f32]| {
        println!(
            "  {name}: finite {} max_abs {:.6} first4 {:?}",
            v.iter().all(|x| x.is_finite()),
            v.iter().map(|x| x.abs()).fold(0.0f32, f32::max),
            &v[..4.min(v.len())]
        );
        v.iter().all(|x| x.is_finite())
    };
    for stage in 0..=7u32 {
        let mut rec = g.record_span().unwrap();
        step.record_layer0_upto(&mut rec, 200000, stage);
        let cmds = rec.finish().unwrap();
        g.run(&cmds).unwrap();
        let mut ok = true;
        match stage {
            0 => {
                ok = show("res", &dl(step.res_buffer(), 6656));
            }
            1 => {
                ok &= show("xn", &dl(step.xn_buffer(), 6656));
                ok &= show("q_raw", &dl(step.q_raw_buffer(), 4096));
                ok &= show("k_raw", &dl(step.k_raw_buffer(), 256));
                ok &= show("v_raw", &dl(step.v_raw_buffer(), 256));
                ok &= show("gate", &dl(step.gate_buffer(), 4096));
            }
            2 => {
                ok &= show("q", &dl(step.q_buffer(), 4096));
                ok &= show("k_cache[0]", &dl(step.k_cache_buffer(0), 256));
                ok &= show("v_cache[0]", &dl(step.v_cache_buffer(0), 256));
            }
            3 => {
                ok = show("o", &dl(step.o_buffer(), 4096));
            }
            4 => {
                ok = show("xn", &dl(step.xn_buffer(), 6656));
            }
            5 | 7 => {
                ok = show("res", &dl(step.res_buffer(), 6656));
            }
            6 => {
                ok = show("ffn_out", &dl(step.ffn_out_buffer(), 6656));
            }
            _ => unreachable!(),
        }
        let mut rec = g.record_span().unwrap();
        step.record_head_from_res(&mut rec);
        let cmds = rec.finish().unwrap();
        g.run(&cmds).unwrap();
        let lg = dl(step.logits_buffer(), 202048);
        show("fin", &dl(step.fin_buffer(), 6656));
        let n_bad = lg.iter().filter(|x| !x.is_finite()).count();
        let first_bad = lg.iter().position(|x| !x.is_finite());
        println!(
            "stage {stage}: head logits finite {} argmax {} n_nonfinite {n_bad} first_bad {first_bad:?} first8 {:?}",
            lg.iter().all(|x| x.is_finite()),
            argmax(&lg),
            &lg[..8]
        );
        if !ok {
            println!("stage {stage}: FIRST NON-FINITE INTERMEDIATE");
            break;
        }
    }
    step.destroy(&g);
    dw.free(&g);
}

/// Position sweep with the *same* token sequence on both sides: the reference's argmax is
/// fed to the GPU too, so a KL growth is GPU-vs-CPU divergence and not a diverging history.
/// Prints per-position KL / rel-L2 / argmax / margin, repeats the first position over the
/// gate (determinism check), then diffs every layer's K/V cache against the reference's —
/// that separates "the cache is wrong" from "the step is wrong".
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_step_positions() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let n_gen: usize = std::env::var("E2E_GLIMMER_N").map_or(4, |s| s.parse().unwrap());
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let r = GlimmerReference::new(&w, GlimmerOpts { act: Act::F32 });
    let dl = |buf: &gpu::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        g.download(buf, 0, &mut bytes).unwrap();
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let gpu_logits = |tok: u32, pos: u32| -> Vec<f32> {
        let mut rec = g.record_span().unwrap();
        step.record_step(&mut rec, tok, pos);
        let cmds = rec.finish().unwrap();
        g.run(&cmds).unwrap();
        dl(step.logits_buffer(), w.cfg.vocab)
    };
    for (name, ids) in PROMPTS {
        let mut st = GlimmerState::new(&w);
        let mut lg: Vec<f32> = Vec::new();
        let (mut worst_kl, mut worst_pos) = (0f64, usize::MAX);
        for pos in 0..ids.len() + n_gen {
            let tok = if pos < ids.len() {
                ids[pos]
            } else {
                argmax(&lg) as u32
            };
            let gl = gpu_logits(tok, pos as u32);
            assert!(
                gl.iter().all(|x| x.is_finite()),
                "{name} pos {pos}: non-finite GPU logits"
            );
            lg = r.logits(&mut st, &[tok]);
            let k = kl(&softmax(&lg), &softmax(&gl));
            let l2 = rel_l2(&gl, &lg);
            let (ct, gt) = (argmax(&lg), argmax(&gl));
            println!(
                "  {name} pos {pos} tok {tok}: kl {k:.3e} rel-L2 {l2:.3e} argmax gpu {gt} ref {ct} margin {:.4}",
                lg[ct] - lg[gt]
            );
            if k > worst_kl {
                worst_kl = k;
                worst_pos = pos;
            }
            if k >= 2.5e-2 && worst_pos == pos {
                // same token, same position again: a race shows up as a different answer
                let gl2 = gpu_logits(tok, pos as u32);
                let k2 = kl(&softmax(&lg), &softmax(&gl2));
                println!(
                    "  {name} pos {pos} repeat: kl {k2:.3e} argmax gpu {} (first run {gt})",
                    argmax(&gl2)
                );
            }
        }
        println!("{name}: worst KL {worst_kl:.3e} at pos {worst_pos}");
        // K/V cache diff against the reference's cells
        for il in 0..w.cfg.n_layer {
            let Some((kr, vr)) = &st.kv[il] else { continue };
            let gk = dl(step.k_cache_buffer(il), kr.len());
            let gv = dl(step.v_cache_buffer(il), vr.len());
            let md = |a: &[f32], b: &[f32]| -> (f32, usize) {
                let (mut m, mut at) = (0f32, usize::MAX);
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    let d = (x - y).abs();
                    if d > m {
                        m = d;
                        at = i;
                    }
                }
                (m, at)
            };
            let (kd, kat) = md(&gk[..kr.len()], kr);
            let (vd, vat) = md(&gv[..vr.len()], vr);
            if kd > 1e-4 || vd > 1e-4 {
                println!(
                    "  {name} blk.{il} ({}) cache K max {kd:.3e} at {kat} (cell {}, dim {}), V max {vd:.3e} at {vat} (dim {})",
                    if w.cfg.is_swa(il) { "local" } else { "global" },
                    kat / (w.cfg.n_head_kv * w.cfg.head_dim),
                    kat % (w.cfg.n_head_kv * w.cfg.head_dim),
                    vat % (w.cfg.n_head_kv * w.cfg.head_dim)
                );
            }
        }
    }
    step.destroy(&g);
    dw.free(&g);
}

/// MG5 gate: the chunked prefill against the plain step and the MG2 reference.
///
/// For every prompt: the plain step token by token, the prefill in one chunk, the prefill in
/// chunks of two (chunk boundaries), and the reference. The prefill's last-column logits must
/// match the plain step's (same f32 pipeline, four columns per dispatch) and the reference's
/// within the KL gate; then one plain step on top of the prefill's caches must match the
/// reference fed the same tokens — that is what proves the K/V cells the prefill wrote.
/// Finally a synthetic 512-token prompt is timed for prefill tok/s.
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_prefill_matches_step() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let mut pf = step.prefill_bufs(&g, 64).unwrap();
    let r = GlimmerReference::new(&w, GlimmerOpts { act: Act::F32 });
    let dl = |buf: &gpu::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        g.download(buf, 0, &mut bytes).unwrap();
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let run = |f: &mut dyn FnMut(&mut gpu::Recorder)| -> Vec<f32> {
        let mut rec = g.record_span().unwrap();
        f(&mut rec);
        let cmds = rec.finish().unwrap();
        g.run(&cmds).unwrap();
        dl(step.logits_buffer(), w.cfg.vocab)
    };
    let mut worst_ref = 0f64;
    let mut worst_step = 0f64;
    for (name, ids) in PROMPTS {
        // (a) the plain step, one token at a time
        let mut plain: Vec<f32> = Vec::new();
        for pos in 0..ids.len() {
            let p = pos as u32;
            let t = ids[pos];
            plain = run(&mut |r| {
                step.record_step(r, t, p);
            });
        }
        // (b) the prefill, once in a single chunk and once in chunks of two
        for (tag, chunk) in [("one chunk", ids.len()), ("chunks of 2", 2)] {
            let t0 = Instant::now();
            let mut pos = 0usize;
            let mut lg: Vec<f32> = Vec::new();
            while pos < ids.len() {
                let n = chunk.min(ids.len() - pos);
                let slice = &ids[pos..pos + n];
                let p = pos as u32;
                lg = run(&mut |r| {
                    step.record_prefill(r, &mut pf, slice, p).unwrap();
                });
                pos += n;
            }
            let dt = t0.elapsed().as_secs_f64();
            // (c) the reference
            let mut st = GlimmerState::new(&w);
            let rf = r.logits(&mut st, ids);
            let (k_step, l2_step) = (kl(&softmax(&plain), &softmax(&lg)), rel_l2(&lg, &plain));
            let (k_ref, l2_ref) = (kl(&softmax(&rf), &softmax(&lg)), rel_l2(&lg, &rf));
            worst_ref = worst_ref.max(k_ref);
            worst_step = worst_step.max(k_step);
            println!(
                "  {name} prefill {tag}: vs step kl {k_step:.3e} rel-L2 {l2_step:.3e} (argmax {} / {}), \
                 vs ref kl {k_ref:.3e} rel-L2 {l2_ref:.3e} (argmax {} / {}), {} tok in {:.3} s",
                argmax(&lg),
                argmax(&plain),
                argmax(&rf),
                argmax(&plain),
                ids.len(),
                dt
            );
            assert_eq!(
                argmax(&lg),
                argmax(&plain),
                "{name} {tag}: prefill and plain step disagree on the greedy pick"
            );
            assert!(
                l2_step < 1e-3,
                "{name} {tag}: prefill vs plain step rel-L2 {l2_step:.3e}"
            );
            // (d) one plain step on top of the prefill's caches vs the reference's next token
            let next = argmax(&lg) as u32;
            let cont = run(&mut |r| {
                step.record_step(r, next, ids.len() as u32);
            });
            let rf_next = r.logits(&mut st, &[next]);
            let (k_c, l2_c) = (kl(&softmax(&rf_next), &softmax(&cont)), rel_l2(&cont, &rf_next));
            println!(
                "  {name} {tag} + 1 step: vs ref kl {k_c:.3e} rel-L2 {l2_c:.3e} (argmax {} / {})",
                argmax(&cont),
                argmax(&rf_next)
            );
            assert!(
                k_c < 2.5e-2,
                "{name} {tag}: the cache the prefill wrote does not continue (KL {k_c:.3e})"
            );
        }
    }
    // throughput on a synthetic prompt (correctness is not the point here)
    let n = 512usize;
    let toks: Vec<u32> = (0..n).map(|i| (1000 + (i * 37) % 199_000) as u32).collect();
    let t0 = Instant::now();
    let mut pos = 0usize;
    while pos < n {
        let m = 64.min(n - pos);
        let slice = &toks[pos..pos + m];
        let p = pos as u32;
        run(&mut |r| {
            step.record_prefill(r, &mut pf, slice, p).unwrap();
        });
        pos += m;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("prefill throughput: {n} tok in {dt:.3} s = {:.1} tok/s", n as f64 / dt);
    println!("worst KL vs ref {worst_ref:.3e}, vs step {worst_step:.3e}");
    assert!(worst_ref < 2.5e-2, "worst prefill KL {worst_ref:.3e}");
    pf.destroy(&g);
    step.destroy(&g);
    dw.free(&g);
}

/// MG5 bisection: run the plain step and the prefill over the same tokens and compare the
/// prefill's last column against the step's buffers, stage by stage. The first buffer that
/// differs is where the prefill goes wrong.
/// MG5 bisection: cut the prefill at the embedding, at layer 0's attention output and at
/// layer 0's end, and compare every buffer of the last column against the plain step's
/// (`record_step_n(1)` leaves layer 0's q / o / k_raw / v_raw / res / xn in place).
#[test]
#[ignore = "needs the GPU and MAD_ENGINE_GLIMMER"]
fn glimmer_prefill_debug() {
    let Ok(mp) = std::env::var("MAD_ENGINE_GLIMMER") else {
        return eprintln!("MAD_ENGINE_GLIMMER absent, skipped");
    };
    let w = model::glimmer::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let step = GlimmerStep::new(&g, &dw, &w.cfg, CAP).unwrap();
    let mut pf = step.prefill_bufs(&g, 64).unwrap();
    let ids = PROMPTS[0].1; // hello, 3 tokens
    let d = (w.cfg.n_embd) as u64;
    let qd = (w.cfg.n_head * w.cfg.head_dim) as u64;
    let kd = (w.cfg.n_head_kv * w.cfg.head_dim) as u64;
    let col = |buf: &gpu::Buffer, c: u64, stride: u64, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        g.download(buf, c * stride * 4, &mut bytes).unwrap();
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    };
    let whole = |buf: &gpu::Buffer, n: usize| -> Vec<f32> { col(buf, 0, 0, n) };
    let show = |name: &str, a: &[f32], b: &[f32]| {
        let mut m = 0f32;
        for (x, y) in a.iter().zip(b) {
            m = m.max((x - y).abs());
        }
        let finite = a.iter().chain(b).all(|x| x.is_finite());
        println!(
            "  {name}: max_abs_diff {m:.3e} finite {finite} step[:4] {sa:?} prefill[:4] {sb:?}",
            sa = &a[..4.min(a.len())],
            sb = &b[..4.min(b.len())]
        );
        m
    };
    macro_rules! prefill {
        ($stop:expr, $n:expr) => {{
            let mut rec = g.record_span().unwrap();
            step.record_prefill_stop(&mut rec, &mut pf, &ids[..$n], 0, $stop)
                .unwrap();
            let cmds = rec.finish().unwrap();
            g.run(&cmds).unwrap();
        }};
    }
    for n in 1..=ids.len() {
        println!("== {n} token(s) ==");
        let c = (n - 1) as u64; // the prefill column of the last token
        // the reference embedding: the plain step's own embed + unit norm, last token alone
        {
            let mut rec = g.record_span().unwrap();
            step.record_embed_only(&mut rec, ids[n - 1]);
            let cmds = rec.finish().unwrap();
            g.run(&cmds).unwrap();
        }
        let s_emb = whole(step.res_buffer(), 16);
        // 1. embedding only
        prefill!(1u32, n);
        show("embed+norm", &s_emb, &col(pf.res_buffer(), c, d, 16));
        // 2. layer 0 of the plain step over all tokens (its buffers stay at layer 0)
        for pos in 0..n {
            let mut rec = g.record_span().unwrap();
            step.record_step_n(&mut rec, ids[pos], pos as u32, 1);
            let cmds = rec.finish().unwrap();
            g.run(&cmds).unwrap();
        }
        let (s_q, s_o) = (whole(step.q_buffer(), 16), whole(step.o_buffer(), 16));
        let (s_k, s_v) = (whole(step.k_raw_buffer(), 16), whole(step.v_raw_buffer(), 16));
        let (s_res, s_xn, s_ffn) = (
            whole(step.res_buffer(), 16),
            whole(step.xn_buffer(), 16),
            whole(step.ffn_out_buffer(), 16),
        );
        prefill!(2u32, n);
        show("embed again (stop 2)", &s_emb, &col(pf.res_buffer(), c, d, 16));
        show("layer0 q", &s_q, &col(pf.q_buffer(), c, qd, 16));
        show("layer0 k row", &s_k, &col(pf.k_buffer(), c, kd, 16));
        show("layer0 v row", &s_v, &col(pf.v_buffer(), c, kd, 16));
        show("layer0 o", &s_o, &col(pf.o_buffer(), c, qd, 16));
        prefill!(3u32, n);
        show("layer0 res", &s_res, &col(pf.res_buffer(), c, d, 16));
        show("layer0 xn", &s_xn, &col(pf.xn_buffer(), c, d, 16));
        show("layer0 ffn_out", &s_ffn, &col(pf.ffn_out_buffer(), c, d, 16));
    }
    pf.destroy(&g);
    step.destroy(&g);
    dw.free(&g);
}
