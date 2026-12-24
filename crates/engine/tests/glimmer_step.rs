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
        dl(&step.logits_buffer(), w.cfg.vocab)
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
