//! QM3 bisection inside the dense attention of the qwen35moe path: layer 3 of the IQ4_XS file, one
//! token at a time into an untiered F16 cache. The same input rows feed the GPU (`Dense::record`)
//! and a hand-rolled reference (the `reference::ops` primitives, the `qwen35.rs` order), and every
//! step's `out` is compared. The first diverging step localises the bug: step 0 = prep or the
//! single-cell attention, a later step = the cache append or the position.
//!
//! `MAD_ENGINE_QWEN36=... cargo test -p engine --release --lib attn3_vs_reference -- --ignored --nocapture`

use super::{AttnCache, AttnKernels, AttnScratch, AttnW};
use crate::dense::{Dense, dense_chunks, part_bytes};
use crate::matvec::MatVec;
use gpu::{Gpu, Heap};
use reference::ops::{mrope_cache, rms_norm, rope_apply, round_f16, sigmoid};

const N_TOK: usize = 5;
const CTX: u32 = 64;

fn stat(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut d, mut n, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let e = (*x as f64 - *y as f64).abs();
        d += e * e;
        n += (*y as f64).powi(2);
        mx = mx.max(e);
    }
    ((d / n.max(1e-30)).sqrt(), mx)
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn attn3_vs_reference() {
    let Ok(path) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The capital of France is", true);
    assert!(ids.len() >= N_TOK);
    let c = &w.cfg;
    let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let aw = AttnW::from_q35(&dw, 3);
    let ak = AttnKernels::new(&g).unwrap();
    let dk = Dense::new(&g, false).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let bar = |n: u64| -> gpu::Buffer {
        let b = g.buffer(Heap::Bar, n * 4).unwrap();
        unsafe { std::ptr::write_bytes(b.mapped().unwrap(), 0, (n * 4) as usize) };
        b
    };
    let f = |b: &gpu::Buffer, n: u64| unsafe {
        std::slice::from_raw_parts(b.mapped().unwrap() as *const f32, n as usize).to_vec()
    };

    // inputs: the embedding rows of the first tokens (any rows would do; both sides share them)
    let mut xs: Vec<Vec<f32>> = Vec::new();
    for t in 0..N_TOK {
        xs.push(w.token_embd.dequant_rows(&w.model, ids[t] as u64, 1));
    }

    // GPU side
    let xbuf = bar(2048);
    let out = bar(2048);
    let mut step = g.buffer(Heap::Bar, 16).unwrap();
    let cache_buf = bar(AttnCache::bytes(CTX, false) / 4);
    let cache = AttnCache::plain(CTX, cache_buf.addr, false);
    let mut sb = Vec::new();
    for &n in &AttnScratch::bytes(CTX) {
        let n = n.max(part_bytes(CTX));
        sb.push(bar(n / 4));
    }
    let s = AttnScratch {
        qf: sb[0].addr,
        kf: sb[1].addr,
        vf: sb[2].addr,
        ikf: sb[3].addr,
        iqf: sb[4].addr,
        q: sb[5].addr,
        iq: sb[6].addr,
        score: sb[7].addr,
        sel: sb[8].addr,
        part: sb[9].addr,
        o: sb[10].addr,
        // TODO R3: the tree's scratch slot (unused by this diagnostic).
        tkv: sb[11].addr,
    };
    let mut gpu_out: Vec<Vec<f32>> = Vec::new();
    let mut gpu_q: Vec<Vec<f32>> = Vec::new();
    let mut gpu_qf: Vec<Vec<f32>> = Vec::new();
    for t in 0..N_TOK {
        unsafe {
            std::ptr::copy_nonoverlapping(
                xs[t].as_ptr() as *const u8,
                xbuf.mapped().unwrap(),
                2048 * 4,
            );
            step.bytes_mut()[0..4].copy_from_slice(&(t as u32).to_le_bytes());
        }
        let mut r = g.record(true).unwrap();
        dk.record(
            &ak,
            &mut r,
            &mv,
            &aw,
            &s,
            &cache,
            c.rms_eps,
            c.rope_freq_base as f32,
            step.addr,
            xbuf.addr,
            out.addr,
        );
        r.barrier();
        g.run(&r.finish().unwrap()).unwrap();
        gpu_out.push(f(&out, 2048));
        gpu_q.push(f(&sb[5], 4096)); // normed, roped queries of this step
        gpu_qf.push(f(&sb[0], 8192)); // raw q | gate projection of this step
    }

    // hand-rolled reference in the qwen35.rs order (f16-rounded K/V, f64 softmax)
    let lay = match &w.layers[3].mixer {
        model::qwen35::Q35Mixer::Attn(a) => a,
        _ => unreachable!(),
    };
    let (qn, kn) = (lay.q_norm.dequant(&w.model), lay.k_norm.dequant(&w.model));
    let proj = |v: &model::View, x: &[f32]| -> Vec<f32> {
        let m = v.dequant(&w.model);
        let k = x.len();
        (0..m.len() / k)
            .map(|o| (0..k).map(|i| m[o * k + i] * x[i]).sum())
            .collect()
    };
    let scale = 1.0 / (hd as f32).sqrt();
    let mut kc: Vec<Vec<f32>> = Vec::new(); // per cell: [nkv * hd] f16-rounded
    let mut vc: Vec<Vec<f32>> = Vec::new();
    let mut ref_out: Vec<Vec<f32>> = Vec::new();
    let mut ref_q: Vec<Vec<f32>> = Vec::new();
    let mut ref_qg: Vec<Vec<f32>> = Vec::new();
    for t in 0..N_TOK {
        let x = &xs[t];
        let qg = proj(&lay.q_gate, x);
        ref_qg.push(qg.clone());
        let k0 = proj(&lay.k, x);
        let v0 = proj(&lay.v, x);
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        let cache_p = mrope_cache([t as u32; 3], c.rope_dims, c.rope_freq_base as f32);
        for h in 0..nh {
            // the hd-dim Q view only (llama.cpp normalizes per head; the gate stays raw)
            let qr = rms_norm(&qg[h * 2 * hd..h * 2 * hd + hd], Some(&qn), c.rms_eps);
            let mut qq = qr;
            rope_apply(&mut qq, &cache_p);
            q[h * hd..(h + 1) * hd].copy_from_slice(&qq);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
        }
        let mut k = vec![0f32; nkv * hd];
        for h in 0..nkv {
            let kr = rms_norm(&k0[h * hd..(h + 1) * hd], Some(&kn), c.rms_eps);
            let mut kr = kr;
            rope_apply(&mut kr, &cache_p);
            k[h * hd..(h + 1) * hd].copy_from_slice(&kr);
        }
        kc.push(k.iter().map(|&v| round_f16(v)).collect());
        vc.push(v0.iter().map(|&v| round_f16(v)).collect());
        ref_q.push(q.clone());
        // causal attention over the cells so far
        let mut o = vec![0f32; nh * hd];
        for h in 0..nh {
            let kh = (h / (nh / nkv)) * hd;
            let mut scores = Vec::with_capacity(t + 1);
            for cell in 0..=t {
                let sc: f32 = (0..hd)
                    .map(|i| q[h * hd + i] * kc[cell][kh + i])
                    .sum::<f32>()
                    * scale;
                scores.push(sc);
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f64> = scores.iter().map(|&v| ((v - mx) as f64).exp()).collect();
            let sum: f64 = e.iter().sum();
            for (cell, &ev) in e.iter().enumerate() {
                let p = (ev / sum) as f32;
                for i in 0..hd {
                    o[h * hd + i] += p * vc[cell][kh + i];
                }
            }
        }
        for i in 0..o.len() {
            o[i] *= sigmoid(gate[i]);
        }
        let out_w = proj(&lay.out, &o);
        assert_eq!(out_w.len(), 2048);
        ref_out.push(out_w);
    }

    // prep stage: the raw projection, the normed+roped queries and the f16 K/V cells
    for t in 0..N_TOK {
        let (rel, mx) = stat(&gpu_qf[t], &ref_qg[t]);
        println!("step {t}: qf   rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
        let (rel, mx) = stat(&gpu_q[t], &ref_q[t]);
        println!("step {t}: q    rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
        for h in 0..nh {
            let (rel, mx) = stat(
                &gpu_q[t][h * hd..(h + 1) * hd],
                &ref_q[t][h * hd..(h + 1) * hd],
            );
            if rel > 1e-3 {
                println!("    q head {h:2}: rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
            }
        }
    }
    let f16 = unsafe {
        std::slice::from_raw_parts(
            cache_buf.mapped().unwrap() as *const u16,
            (CTX * 2 * 512) as usize,
        )
    };
    for u in 0..N_TOK {
        for (name, want, off) in [("K", &kc[u], 0usize), ("V", &vc[u], (CTX * 512) as usize)] {
            let got: Vec<f32> = f16[off + u * 512..off + (u + 1) * 512]
                .iter()
                .map(|&h| quant::f16_to_f32(h))
                .collect();
            let (rel, mx) = stat(&got, want);
            println!("cell {u}: {name}    rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
        }
    }
    for t in 0..N_TOK {
        let (rel, mx) = stat(&gpu_out[t], &ref_out[t]);
        println!(
            "step {t}: rel-L2 {rel:.3e} max|Δ| {mx:.3e}{}",
            if rel > 2e-2 { "   <-- DIVERGES" } else { "" }
        );
        if t == 0 {
            println!(
                "  gpu: {:?}\n  ref: {:?}",
                &gpu_out[0][..6],
                &ref_out[0][..6]
            );
        }
        assert!(rel < 2e-2, "dense attention diverges at step {t}");
    }
    let _ = (dense_chunks(CTX), ak.mpos, &dk);
}
