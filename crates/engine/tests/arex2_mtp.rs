//! AR3 card gates: the teacher MTP sidecar drafts for the `qwen35` dense AREX-2 27B.
//!
//! Two runs of the same prompts, on one decoder with the sidecar installed:
//!
//! 1. plain greedy — prefill the prompt but its last token, step that token, then step greedily;
//! 2. the spec loop the server runs (`crates/server/src/engine_worker/run35spec.rs`): depth-`d`
//!    sidecar drafts, one chain verify window over `[tok, d1..]`, the generic accept rule.
//!
//! Gates: the spec run produces exactly the greedy tokens (parity), and the drafts are accepted
//! at least `MTP_AREX2_MIN` of the time (the llama.cpp teacher baseline is 0.56–0.90).
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf MAD_ENGINE_MTP=/path/to/teacher.gguf \
//!  cargo test -p engine --release --test arex2_mtp -- --ignored --nocapture`
//!
//! Env: MTP_AREX2_N (generated tokens per prompt, default 32), MTP_AREX2_DEPTH (draft depth,
//! default 2), MTP_AREX2_MIN (acceptance floor, default 0.5).

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::spec::verdict;
use engine::weights::{load, load_mtp_sidecar};
use gpu::Gpu;
use std::time::Instant;

const CTX: u32 = 8192;

/// The prompt but its last token, then the greedy step that produces the first generated token.
fn greedy(dec: &mut Decoder<'_>, ids: &[u32], n_gen: usize) -> Vec<u32> {
    dec.reset().unwrap(); // a fresh sequence, as every server request starts
    let zero = vec![0f32; 2048]; // q35 has no PLE; the step slot stays zero
    let n = ids.len();
    let pf_zero = vec![0f32; (n - 1) * 5120]; // the prefill slot is 5120 wide, ignored
    dec.prefill(&ids[..n - 1], 0, &pf_zero, false).unwrap();
    let (o, _) = dec
        .step(ids[n - 1], (n - 1) as u32, &zero, &SampleParams::greedy())
        .unwrap();
    let mut out = vec![o.token];
    let mut tok = o.token;
    let mut pos = n;
    while out.len() < n_gen {
        let (o, _) = dec
            .step(tok, pos as u32, &zero, &SampleParams::greedy())
            .unwrap();
        out.push(o.token);
        tok = o.token;
        pos += 1;
    }
    out
}

/// The server's spec round protocol at `depth`: draft, one window, verdict, accept.
fn spec(
    dec: &mut Decoder<'_>,
    ids: &[u32],
    n_gen: usize,
    depth: usize,
) -> (Vec<u32>, usize, usize, usize) {
    dec.reset().unwrap(); // a fresh sequence, as every server request starts
    let zero = vec![0f32; 2048];
    let n = ids.len();
    let pf_zero = vec![0f32; (n - 1) * 5120];
    dec.prefill(&ids[..n - 1], 0, &pf_zero, true).unwrap();
    dec.draft(ids[n - 1], (n - 1) as u32, 0).unwrap();
    let (o, _) = dec
        .step(ids[n - 1], (n - 1) as u32, &zero, &SampleParams::greedy())
        .unwrap();
    let mut out = vec![o.token];
    let mut tok = o.token;
    let mut pos = n;
    let (mut drafted, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
    while out.len() < n_gen {
        let (drafts, _) = dec.draft(tok, pos as u32, depth).unwrap();
        let drafts: Vec<u32> = drafts.iter().map(|d| d.token).collect();
        let mut toks = vec![tok];
        toks.extend_from_slice(&drafts);
        let cols = toks.len();
        let ps = vec![SampleParams::greedy(); cols];
        let (outs, _) = dec.window(&toks, pos as u32, &[], &ps).unwrap();
        let samples: Vec<u32> = outs.iter().map(|s| s.token).collect();
        let v = verdict(&drafts, &samples, &[]);
        if std::env::var("MTP_SPEC_DEBUG").is_ok() && rounds < 10 {
            println!(
                "round {rounds}: pos {pos} tok {tok} drafts {drafts:?} samples {samples:?} \
                 taken {:?}",
                v.taken
            );
        }
        dec.accept(v.taken.len() as u32);
        drafted += depth;
        accepted += v.taken.len() - 1;
        for tk in &v.taken {
            if out.len() >= n_gen {
                break;
            }
            out.push(*tk);
        }
        tok = *v.taken.last().unwrap();
        pos += v.taken.len();
        rounds += 1;
    }
    (out, drafted, accepted, rounds)
}

#[test]
#[ignore = "needs the GPU, MAD_ENGINE_AREX2 and MAD_ENGINE_MTP"]
fn mtp_draft_parity() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let Ok(tp) = std::env::var("MAD_ENGINE_MTP") else {
        return eprintln!("MAD_ENGINE_MTP absent, skipped");
    };
    let n_gen: usize = std::env::var("MTP_AREX2_N").map_or(32, |s| s.parse().unwrap());
    let depth: usize = std::env::var("MTP_AREX2_DEPTH").map_or(2, |s| s.parse().unwrap());
    let min_acc: f64 = std::env::var("MTP_AREX2_MIN").map_or(0.5, |s| s.parse().unwrap());
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("fact", tok.encode("The capital of France is", true)),
        ("list", tok.encode("List three prime numbers:", true)),
        ("ru", tok.encode("Столица России —", true)),
    ];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let tm = model::gguf::Model::open(&tp).unwrap();
    let (sw, _) = load_mtp_sidecar(&g, &tm).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    dec.set_mtp_sidecar(&sw).unwrap();
    let (mut drafted, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
    for (name, ids) in &prompts {
        let g0 = Instant::now();
        let plain = greedy(&mut dec, ids, n_gen);
        let plain_s = g0.elapsed().as_secs_f64();
        let g1 = Instant::now();
        let (spec, d, a, r) = spec(&mut dec, ids, n_gen, depth);
        let spec_s = g1.elapsed().as_secs_f64();
        assert_eq!(
            spec, plain,
            "{name}: spec decoding diverged from greedy (parity gate)"
        );
        drafted += d;
        accepted += a;
        rounds += r;
        println!(
            "{name}: {n_gen} tokens, plain {:.1} tok/s, spec {:.1} tok/s (depth {depth})",
            plain.len() as f64 / plain_s,
            spec.len() as f64 / spec_s
        );
        println!("{name} greedy ids: {:?}", plain);
    }
    let acc = accepted as f64 / drafted as f64;
    let mean = (accepted + rounds) as f64 / rounds as f64;
    println!(
        "acceptance {acc:.3} over {drafted} drafts, mean accepted run {mean:.2} tokens \
         (llama.cpp baseline 0.56–0.90, 2.1–2.8)"
    );
    assert!(
        acc >= min_acc,
        "acceptance {acc:.3} below the {min_acc} floor"
    );
    println!("AREX2 MTP OK");
}

/// AR3 acceptance debug: isolate the sidecar draft path. Prefill the cache and dump its K/V cell
/// statistics (uninitialised or broken fill shows up as NaN / huge magnitudes), then drive single
/// sidecar steps from the host with chosen (tok, pos, h) to see which input path the drafts come
/// from — the same first draft the parity spec loop produces, plus controls.
#[test]
#[ignore = "needs the GPU, MAD_ENGINE_AREX2 and MAD_ENGINE_MTP"]
fn mtp_sidecar_isolation() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let Ok(tp) = std::env::var("MAD_ENGINE_MTP") else {
        return eprintln!("MAD_ENGINE_MTP absent, skipped");
    };
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The capital of France is", true);
    let n = ids.len();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let tm = model::gguf::Model::open(&tp).unwrap();
    let (sw, _) = load_mtp_sidecar(&g, &tm).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    dec.set_mtp_sidecar(&sw).unwrap();
    dec.reset().unwrap();
    let pf_zero = vec![0f32; (n - 1) * 5120];
    dec.prefill(&ids[..n - 1], 0, &pf_zero, true).unwrap();

    // the prefill filled cells 0..n-1 (n-1 cells); every one must hold finite, sane f16
    let stat = |name: &str, cells: &[u16]| {
        let (mut nan, mut inf, mut max, mut sum, mut nfin) = (0usize, 0usize, 0f32, 0f64, 0usize);
        for &b in cells {
            let x = quant::f16_to_f32(b);
            if x.is_nan() {
                nan += 1;
            } else if x.is_infinite() {
                inf += 1;
            } else {
                max = max.max(x.abs());
                sum += x.abs() as f64;
                nfin += 1;
            }
        }
        let mean = if nfin > 0 { sum / nfin as f64 } else { 0.0 };
        println!(
            "cell {name}: n={} nan={nan} inf={inf} absmax={max:.4} mean_abs={mean:.4}",
            cells.len()
        );
    };
    let (k, v) = dec.mtp_cache_cells((n - 1) as u32).unwrap();
    stat("K prefill", &k);
    stat("V prefill", &v);
    let cell = 4 * 256; // f16 values per plane per cell (4 kv heads × 256)
    println!(
        "K cell 0 head 0 first 8: {:?}",
        k[..8]
            .iter()
            .map(|&b| quant::f16_to_f32(b))
            .collect::<Vec<f32>>()
    );

    // the catch-up cell for the prompt's last token, then the first generated token
    dec.draft(ids[n - 1], (n - 1) as u32, 0).unwrap();
    let (k, v) = dec.mtp_cache_cells(n as u32).unwrap();
    stat("K last", &k[(n - 1) * cell..]);
    stat("V last", &v[(n - 1) * cell..]);

    let zero = vec![0f32; 2048];
    let (so, _) = dec
        .step(ids[n - 1], (n - 1) as u32, &zero, &SampleParams::greedy())
        .unwrap();
    let o = so.token;
    println!("step produced token {o}");
    let mut h = dec.mtp_res_final().unwrap();
    h.truncate(5120);
    let hnorm: f64 = h
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    let hbad = h.iter().filter(|x| x.is_nan() || x.is_infinite()).count();
    println!("h: norm {hnorm:.4}, nan/inf {hbad}, first 4 {:?}", &h[..4]);

    // the parity loop's first draft is (o, n, h); the controls vary one input at a time
    let variants: Vec<(&str, u32, u32, Vec<f32>)> = vec![
        ("base  ", o, n as u32, h.clone()),
        ("zero-h", o, n as u32, vec![0f32; 5120]),
        ("pos+1 ", o, n as u32 + 1, h.clone()),
        ("tok+1 ", o.wrapping_add(1), n as u32, h.clone()),
    ];
    for (name, t, p, hh) in &variants {
        let (so, logits, _) = dec.mtp_debug35(*t, *p, hh).unwrap();
        let mut top: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        top.truncate(5);
        println!(
            "debug35 {name} tok {t} pos {p}: draft {} top {top:?}",
            so.token
        );
    }
    println!("sidecar isolation done");
}

/// Temporary bisection: the one-column window's col-0 residual after each layer vs the plain
/// step's per-layer snapshots (WIN35_STOP ends the window after layer il's FFN add).
///
/// Env: MTP_BISECT_SKIP = the kernel families both runs skip (set_skip semantics; isolates a
/// family — e.g. `gdn`); MTP_BISECT_MODE = `embed` compares the embedding only (the step runs
/// with DEC_LAYERS=0, its residual is the embed row; the window stops after the embed).
#[test]
#[ignore = "bisect"]
fn mtp_window_bisect() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let Ok(tp) = std::env::var("MAD_ENGINE_MTP") else {
        return eprintln!("MAD_ENGINE_MTP absent, skipped");
    };
    let skip = std::env::var("MTP_BISECT_SKIP").unwrap_or_default();
    let mode = std::env::var("MTP_BISECT_MODE").unwrap_or_default();
    let embed_only = mode == "embed";
    let mix_mode = mode == "mix";
    let gdn_mode = mode == "gdn";
    if gdn_mode {
        // the GDN intermediates of layers 0..3, on both sides (TODO AR3 bisection)
        unsafe { std::env::set_var("SNAP_GDN", "0,1,2") };
    }
    if embed_only {
        // DEC_LAYERS is read once per process (a static): the embed-mode step records before it
        unsafe { std::env::set_var("DEC_LAYERS", "0") };
    }
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The capital of France is", true);
    let n = ids.len();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let tm = model::gguf::Model::open(&tp).unwrap();
    let (sw, _) = load_mtp_sidecar(&g, &tm).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    dec.set_mtp_sidecar(&sw).unwrap();
    dec.set_skip(&skip).unwrap();
    let zero = vec![0f32; 2048];
    let pf_zero = vec![0f32; (n - 1) * 5120];
    // One sequence, one state: reset + prefill + the step that produces tok0, then the state S
    // both runs below read. The verify window never advances the GDN states, so every window
    // runs at the same S — no re-recording of the sequence between the layers (2026-12-21: a
    // reset/prefill between runs made the skipped-family runs irreproducible).
    dec.reset().unwrap();
    dec.prefill(&ids[..n - 1], 0, &pf_zero, false).unwrap();
    let (o, _) = dec
        .step(ids[n - 1], (n - 1) as u32, &zero, &SampleParams::greedy())
        .unwrap();
    let tok0 = o.token;
    println!("tok0 = {tok0}");
    let l2 = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>()).sqrt();
    if gdn_mode {
        // The window first (it records with the snapshots on and leaves the state at S), then the
        // one step from S with the snapshot copies. Compare the GDN intermediates per layer: the
        // first buffer that differs localises the diverging kernel (conv / delta / gated norm /
        // the mixer's output projection).
        dec.enable_snapshots().unwrap();
        dec.window(&[tok0], n as u32, &[], &[SampleParams::greedy()])
            .unwrap();
        dec.accept(0);
        let win = dec.snapshots().unwrap();
        let (_, _) = dec
            .step(tok0, n as u32, &zero, &SampleParams::greedy())
            .unwrap();
        let st = dec.snapshots().unwrap();
        let names = ["conv ", "delta", "gnorm", "mixer"];
        for (slot, (wg, sg)) in win.gdn.iter().zip(st.gdn.iter()).enumerate() {
            let buffers = [
                (&wg.qkv, &sg.qkv),
                (&wg.o, &sg.o),
                (&wg.y, &sg.y),
                (&wg.out, &sg.out),
            ];
            for (bi, (a, b)) in buffers.iter().enumerate() {
                let dmax = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                let bits = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                println!(
                    "gdn layer {}: {} max|d| {dmax:.3e}, {}/{} bits, |win| {:.3e}, |step| {:.3e}",
                    slot,
                    names[bi],
                    bits,
                    a.len(),
                    l2(&a[..a.len().min(5120)]),
                    l2(&b[..b.len().min(5120)])
                );
            }
        }
        // sanity: the post-mixer residuals of the first layers
        for il in 0..3 {
            let (a, b) = (&win.res_mix[il][..5120], &st.res_mix[il][..5120]);
            let dmax = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            println!("res_mix layer {il}: max|d| {dmax:.3e}");
        }
        return;
    }
    // Run B first (the windows leave the state at S): one window per layer prefix. WIN35_STOP
    // ends it after layer il's FFN add, WIN35_MIX_BREAK after layer il's mixer add, WIN35_EMBED
    // after the embedding. Mode `ffn` takes both the mix and the FFN residual per layer, so their
    // difference is exactly that layer's FFN output (window vs the step's).
    let ffn_mode = mode == "ffn";
    let n_layers = if embed_only { 1 } else { 64 };
    let mut got: Vec<Vec<f32>> = Vec::new(); // the STOP residual (after the FFN add)
    let mut got_mix: Vec<Vec<f32>> = Vec::new(); // the MIX_BREAK residual (after the mixer add)
    let mut phase = 1i32;
    for il in 0..n_layers {
        let runs = if ffn_mode { 2 } else { 1 };
        for run in 0..runs {
            unsafe {
                std::env::remove_var("WIN35_STOP");
                std::env::remove_var("WIN35_MIX_BREAK");
                std::env::remove_var("WIN35_EMBED");
            }
            if embed_only {
                unsafe { std::env::set_var("WIN35_EMBED", "1") };
            } else if ffn_mode && run == 0 {
                unsafe { std::env::set_var("WIN35_MIX_BREAK", il.to_string()) };
            } else if ffn_mode {
                unsafe { std::env::set_var("WIN35_STOP", il.to_string()) };
            } else if mix_mode {
                unsafe { std::env::set_var("WIN35_MIX_BREAK", il.to_string()) };
            } else {
                unsafe { std::env::set_var("WIN35_STOP", il.to_string()) };
            }
            // the skip toggle re-records the window with the new env without changing its meaning
            // (an empty list element matches no family)
            phase += 1;
            let s = if phase % 2 == 0 {
                skip.clone()
            } else {
                format!("{skip},")
            };
            dec.set_skip(&s).unwrap();
            dec.window(&[tok0], n as u32, &[], &[SampleParams::greedy()])
                .unwrap();
            dec.accept(0); // the window's columns join nothing: the state stays at S
            let res = dec.window_residual(0).unwrap()[..5120].to_vec();
            if ffn_mode && run == 0 {
                got_mix.push(res);
            } else {
                got.push(res);
            }
        }
    }
    unsafe {
        std::env::remove_var("WIN35_STOP");
        std::env::remove_var("WIN35_MIX_BREAK");
        std::env::remove_var("WIN35_EMBED");
    }
    // Run A: the plain step at the same state S, its per-layer residuals snapshotted. The window
    // above already ran at S and left the state there (accept(0)); this is the only step(tok0),
    // so the snapshots come from S. enable_snapshots before it re-records the step with the copies.
    dec.set_skip(&skip).unwrap();
    if !embed_only {
        dec.enable_snapshots().unwrap();
    }
    let (o2, _) = dec
        .step(tok0, n as u32, &zero, &SampleParams::greedy())
        .unwrap();
    println!("-> {} (plain)", o2.token);
    if embed_only {
        // DEC_LAYERS=0: the step's residual is the embedding row itself
        let emb = dec.residual().unwrap();
        let (want, g) = (&emb[..5120], &got[0]);
        let dmax = want
            .iter()
            .zip(g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!(
            "embed: max|d| {dmax:.3e}, {} bits differ",
            want.iter().zip(g.iter()).filter(|(a, b)| a != b).count()
        );
        assert!(dmax < 1e-6, "the window's embedding diverges");
        println!("AREX2 MTP embed OK");
        return;
    }
    let snap = dec.snapshots().unwrap();
    if ffn_mode {
        // The FFN output of layer il = (residual after the FFN add) − (residual after the mixer
        // add), on each side. Compare the window's against the step's.
        let mut first_bad = -1i32;
        for il in 0..n_layers {
            let fw: Vec<f32> = got[il]
                .iter()
                .zip(got_mix[il].iter())
                .map(|(a, b)| a - b)
                .collect();
            let fs: Vec<f32> = snap.res[il][..5120]
                .iter()
                .zip(snap.res_mix[il][..5120].iter())
                .map(|(a, b)| a - b)
                .collect();
            let dmax = fw
                .iter()
                .zip(fs.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let bits = fw.iter().zip(fs.iter()).filter(|(a, b)| a != b).count();
            if dmax > 1e-3 && first_bad < 0 {
                first_bad = il as i32;
                println!("  ffn_win[0..8]  = {:?}", &fw[..8]);
                println!("  ffn_step[0..8] = {:?}", &fs[..8]);
            }
            if dmax > 1e-3 || il < 3 {
                println!(
                    "layer {il:2}: FFN max|d| {dmax:.3e}, {bits}/5120 bits, \
                     |ffn_win| {:.3e}, |ffn_step| {:.3e}",
                    l2(&fw),
                    l2(&fs)
                );
            }
        }
        println!("ffn first_bad = {first_bad}");
        return;
    }
    let mut first_bad = -1i32;
    for (il, g) in got.iter().enumerate() {
        let want = if mix_mode {
            &snap.res_mix[il][..5120]
        } else {
            &snap.res[il][..5120]
        };
        let dmax = want
            .iter()
            .zip(g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let bits = want.iter().zip(g.iter()).filter(|(a, b)| a != b).count();
        if dmax > 1e-3 && first_bad < 0 {
            first_bad = il as i32;
            println!("  want[0..8] = {:?}", &want[..8]);
            println!("  got[0..8]  = {:?}", &g[..8]);
        }
        if dmax > 1e-3 || !(3..=61).contains(&il) {
            println!(
                "layer {il:2}: max|d| {dmax:.3e}, {bits}/5120 bits differ, \
                 |want| {:.3e}, |got| {:.3e}",
                l2(want),
                l2(g)
            );
        }
    }
    println!("first_bad = {first_bad}");
}
