//! The QM3 prefill bisection: the GDN mixer of layer 0 alone (PF_UNTIL_GDN) on a 64-token chunk
//! from a fresh reset — zero recurrent state, zero conv window, position 0 — against the same math
//! on the CPU (projections, conv + per-head q/k norm, the delta rule in sequence, the silu(z) gated
//! norm, the out projection). A structural bug shows as O(1); the split-GEMM format stays at 1e-4.
//!
//! `AMD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_gdn -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::weights::load;
use gpu::Gpu;

fn stat(gpu: &[f32], want: &[f32]) -> (f64, f64) {
    // (rel-L2, max |Δ|)
    let (mut d, mut n, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in gpu.iter().zip(want) {
        let e = (*x as f64 - *y as f64).abs();
        d += e * e;
        n += (*y as f64).powi(2);
        mx = mx.max(e);
    }
    ((d / n.max(1e-30)).sqrt(), mx)
}

fn scaled_stat(gpu: &[f32], want: &[f32], seg: usize) -> (f64, f64) {
    // rel-L2 after removing the best least-squares scale per `seg`-element segment, plus the mean
    // |scale - 1|. A near-zero first value with a non-zero second says `gpu` differs from `want`
    // only by a per-segment scale (which the gated RMS norm would absorb).
    let (mut d, mut n, mut csum, mut cnt) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in gpu.chunks(seg).zip(want.chunks(seg)) {
        let gw = g
            .iter()
            .zip(w)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum::<f64>();
        let ww = w.iter().map(|&y| y as f64 * y as f64).sum::<f64>();
        let c = if ww > 0.0 { gw / ww } else { 1.0 };
        csum += (c - 1.0).abs();
        cnt += 1.0;
        for (x, y) in g.iter().zip(w) {
            let e = *x as f64 * c - *y as f64;
            d += e * e;
            n += (*y as f64).powi(2);
        }
    }
    ((d / n.max(1e-30)).sqrt(), csum / cnt.max(1.0))
}

#[test]
#[ignore = "needs the GPU and AMD_ENGINE_QWEN36"]
fn gdn_chunk35() {
    let Ok(mp) = std::env::var("AMD_ENGINE_QWEN36") else {
        return eprintln!("AMD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let n = 64usize;
    let mut text = String::new();
    while tok.encode(&text, true).len() < n {
        text.push_str(
            "The capital of France is Paris, a city on the Seine. Столица России — Москва. ",
        );
    }
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(n).collect();
    assert_eq!(ids.len(), n, "prompt too short");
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
    // PF_GDN_STAGE = 0 projections | 1 conv | 2 delta | 3 gated norm: the residual is that stage's
    // buffer (copied by the engine), compared against the same stage on the CPU. Unset: the whole
    // mixer (PF_UNTIL_GDN), the residual against embedding + the out projection.
    let stage = std::env::var("PF_GDN_STAGE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(-1);
    let width = match stage {
        0 | 1 => 8192,
        2 => 8192, // delta output (0..4096) + the gated norm output (4096..8192)
        3 => 4096,
        4 => 64,
        5 => 4096,
        _ => 2048,
    };
    dec.reset().unwrap();
    // SAFETY: single-threaded test; the knobs are read at record time
    if stage < 0 {
        unsafe { std::env::set_var("PF_UNTIL_GDN", "1") };
    }
    let ples = vec![0f32; n * 2048];
    dec.prefill(&ids, 0, &ples, false).unwrap();
    if stage < 0 {
        unsafe { std::env::remove_var("PF_UNTIL_GDN") };
    }
    let got: Vec<Vec<f32>> = (0..n)
        .map(|t| dec.prefill_residual(t as u32).unwrap())
        .collect();

    // the CPU reference of the same layer, from the model's own views
    let eps = w.cfg.rms_eps;
    let l0 = &w.layers[0];
    let gd = match &l0.mixer {
        model::qwen35::Q35Mixer::Gdn(gd) => gd,
        _ => unreachable!(),
    };
    let (anorm, wqkv, wz) = (
        l0.attn_norm.dequant(&w.model),
        gd.qkv.dequant(&w.model),
        gd.z.dequant(&w.model),
    );
    let (wbeta, walpha, conv) = (
        gd.beta.dequant(&w.model),
        gd.alpha.dequant(&w.model),
        gd.conv1d.dequant(&w.model),
    );
    let (dtb, av, gnorm_g, wout) = (
        gd.dt_bias.dequant(&w.model),
        gd.a.dequant(&w.model),
        gd.norm.dequant(&w.model),
        gd.out.dequant(&w.model),
    );
    let matvec = |wt: &[f32], rows: usize, x: &[f32]| -> Vec<f32> {
        (0..rows)
            .map(|o| {
                let mut acc = 0f32;
                for i in 0..x.len() {
                    acc += wt[o * x.len() + i] * x[i];
                }
                acc
            })
            .collect()
    };
    let mut s = vec![0f32; 32 * 128 * 128]; // the delta state, zero at a fresh reset
    let mut last3: Vec<Vec<f32>> = vec![vec![0f32; 8192]; 3]; // the conv window, zero
    let mut worst = 0f64;
    for (t, &id) in ids.iter().enumerate() {
        let emb = w.token_embd.dequant_rows(&w.model, id as u64, 1);
        let ss: f64 = emb.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / 2048.0;
        let sc = (1.0 / (ss + f64::from(eps))).sqrt() as f32;
        let mixed: Vec<f32> = emb.iter().zip(&anorm).map(|(v, gm)| v * sc * gm).collect();
        let qkv = matvec(&wqkv, 8192, &mixed);
        let z = matvec(&wz, 4096, &mixed);
        let (beta_l, alpha_l) = (matvec(&wbeta, 32, &mixed), matvec(&walpha, 32, &mixed));
        // conv (kernel 4, window first) + silu + the per-head L2 norm of q and k
        let mut cv = vec![0f32; 8192];
        for c in 0..8192 {
            let y = conv[4 * c] * last3[0][c]
                + conv[4 * c + 1] * last3[1][c]
                + conv[4 * c + 2] * last3[2][c]
                + conv[4 * c + 3] * qkv[c];
            cv[c] = y / (1.0 + (-y).exp());
        }
        for h in 0..32 {
            let seg = &mut cv[h * 128..(h + 1) * 128];
            let sq: f32 = seg.iter().map(|v| v * v).sum();
            let sc2 = 1.0 / (sq / 128.0 + eps / 128.0).sqrt() / 128f32.sqrt();
            for v in seg.iter_mut() {
                *v *= sc2;
            }
        }
        last3 = vec![last3[1].clone(), last3[2].clone(), qkv.clone()];
        // the delta rule on the state, then the silu(z) gated norm
        let mut o_t = vec![0f32; 4096];
        for j in 0..32 {
            let h = j % 16;
            let beta = 1.0 / (1.0 + (-beta_l[j]).exp());
            let sx = alpha_l[j] + dtb[j];
            let sp = if sx > 20.0 { sx } else { (1.0 + sx.exp()).ln() };
            let decay = (sp * av[j]).exp();
            for r in 0..128 {
                let base = (j * 128 + r) * 128;
                let mut kv = 0f32;
                for i in 0..128 {
                    kv += s[base + i] * decay * cv[2048 + h * 128 + i];
                }
                let d = (cv[4096 + j * 128 + r] - kv) * beta;
                let mut o = 0f32;
                for i in 0..128 {
                    s[base + i] = s[base + i] * decay + cv[2048 + h * 128 + i] * d;
                    o += s[base + i] * cv[h * 128 + i];
                }
                o_t[j * 128 + r] = o / 128f32.sqrt();
            }
        }
        let mut y_t = vec![0f32; 4096];
        for h in 0..32 {
            let seg = &o_t[h * 128..(h + 1) * 128];
            let sq: f32 = seg.iter().map(|v| v * v).sum();
            let sc3 = 1.0 / (sq / 128.0 + eps).sqrt();
            for i in 0..128 {
                let zv = z[h * 128 + i];
                y_t[h * 128 + i] = seg[i] * sc3 * gnorm_g[i] * zv / (1.0 + (-zv).exp());
            }
        }
        let want: Vec<f32> = if stage == 2 {
            Vec::new() // stage 2 is compared in two halves below; o_t / y_t are used directly
        } else {
            match stage {
                0 => qkv,         // the projections
                1 => cv,          // the conv output
                3 => y_t.clone(), // the gated norm output
                4 => {
                    let mut b = Vec::with_capacity(64);
                    b.extend_from_slice(&beta_l);
                    b.extend_from_slice(&alpha_l);
                    b
                } // the beta | alpha projections
                5 => z,           // the z gate projections
                _ => {
                    let out = matvec(&wout, 2048, &y_t);
                    emb.iter().zip(&out).map(|(e, o)| e + o).collect()
                }
            }
        };
        if stage == 2 {
            // one run holds the delta output and the gated norm output: a mismatch in `o` that the
            // norm absorbs shows as a clean `y`, isolating the copy race from a real divergence
            let (ro, mo) = stat(&got[t][0..4096], &o_t);
            let (ry, my) = stat(&got[t][4096..8192], &y_t);
            let (so, sc) = scaled_stat(&got[t][0..4096], &o_t, 128);
            println!(
                "token {t:2}: o rel-L2 {ro:.3e} max|Δ| {mo:.3e} (head-scaled {so:.3e}, |Δscale| {sc:.3}) \
                 | y rel-L2 {ry:.3e} max|Δ| {my:.3e}"
            );
            worst = worst.max(ro).max(ry);
        } else {
            let (rel, mx) = stat(&got[t][..width], &want);
            let extra = if stage == 3 {
                let (rs, sc) = scaled_stat(&got[t][..width], &want, 128);
                format!(" (head-scaled {rs:.3e}, |Δscale| {sc:.3})")
            } else {
                String::new()
            };
            println!("token {t:2}: rel-L2 {rel:.3e} max|Δ| {mx:.3e}{extra}");
            worst = worst.max(rel);
        }
    }
    println!("worst rel-L2 {worst:.3e}");
    assert!(
        worst < 2e-3,
        "the GDN mixer diverges from the CPU reference"
    );
    dec.destroy();
    dw.free(&g);
}
