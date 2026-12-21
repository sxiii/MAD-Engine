//! AR2 card bisection: the GPU decode step against `Q35DReference::logits_upto` with the trunk cut
//! to `DEC_LAYERS` layers — the first prefix where argmax / KL diverges names the failing layer
//! family (GDN, attention, FFN). One process per prefix (`DEC_LAYERS` is read once): the loop
//! lives in `tools/arex2-test.sh bisect`.
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf DEC_LAYERS=8 cargo test -p engine --release
//! --test arex2_bisect -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::qwen35dense::{Q35DOpts, Q35DReference, Q35DState};

fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for i in 1..v.len() {
        if v[i] > v[m] {
            m = i;
        }
    }
    m
}
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let mp = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mq = q.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let ep: Vec<f64> = p.iter().map(|v| (*v as f64 - mp).exp()).collect();
    let eq: Vec<f64> = q.iter().map(|v| (*v as f64 - mq).exp()).collect();
    let sp: f64 = ep.iter().sum();
    let sq: f64 = eq.iter().sum();
    ep.iter()
        .zip(&eq)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| (a / sp) * ((a / sp) / (b / sq).max(1e-300)).ln())
        .sum()
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn prefix_vs_reference() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let nl: usize = std::env::var("DEC_LAYERS").map_or(64, |s| s.parse().unwrap());
    let w = model::qwen35::open_dense(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The capital of France is", true);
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
    dec.reset().unwrap();
    let zero = vec![0f32; 2048];
    for (i, &t) in ids.iter().enumerate() {
        dec.step(t, i as u32, &zero, &SampleParams::greedy())
            .unwrap();
    }
    let gl = dec.logits().unwrap();
    if !gl.iter().all(|x| x.is_finite()) {
        let nan = gl.iter().filter(|x| x.is_nan()).count();
        let inf = gl.iter().filter(|x| x.is_infinite()).count();
        let bad: Vec<(usize, f32)> = gl
            .iter()
            .enumerate()
            .filter(|(_, x)| !x.is_finite())
            .take(8)
            .map(|(i, x)| (i, *x))
            .collect();
        println!("non-finite: {nan} NaN, {inf} inf, first: {bad:?}");
        println!(
            "finite min/max: {:?}",
            gl.iter().filter(|x| x.is_finite()).fold(
                (f32::INFINITY, f32::NEG_INFINITY),
                |(lo, hi), x| (lo.min(*x), hi.max(*x))
            )
        );
        panic!("non-finite GPU logits at {nl} layers");
    }
    let r = Q35DReference::new(&w, Q35DOpts::default());
    let mut st = Q35DState::new(&w);
    let rl = r.logits_upto(&mut st, &ids, nl);
    let (gt, ct) = (argmax(&rl), argmax(&gl));
    let k = kl(&rl, &gl);
    println!("DEC_LAYERS={nl}: ref top {gt}, gpu top {ct}, KL {k:.3e}");
    assert_eq!(
        ct, gt,
        "argmax diverges at {nl} layers (KL {k:.3e}; ref {gt}, gpu {ct})"
    );
}
