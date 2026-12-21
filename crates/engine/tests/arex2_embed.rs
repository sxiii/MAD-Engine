//! AR2 card isolation: the `embed_iq4_xs` kernel alone (AREX-2 token_embd at 5120) against a CPU
//! dequant of the same rows — the bisection of the all-NaN logits at `DEC_LAYERS=0` (embed, norm
//! and head run there; this names the guilty stage).
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf cargo test -p engine --release
//! --test arex2_embed -- --ignored --nocapture`

use engine::matvec::MatVec;
use engine::plain::Plain;
use engine::ple::{PleKernels, PleW};
use engine::sample::HeadW;
use engine::weights::load;
use gpu::{Gpu, Heap};

fn f32s(g: &Gpu, b: &gpu::Buffer, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; n * 4];
    g.download(b, 0, &mut buf).unwrap();
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn stats(v: &[f32]) -> (usize, usize, f32, f32) {
    let nan = v.iter().filter(|x| x.is_nan()).count();
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    let (lo, hi) = v
        .iter()
        .filter(|x| x.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    (nan, bad, lo, hi)
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn embed_vs_cpu() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let w = model::qwen35::open_dense(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let pk = PleKernels::new(&g).unwrap();
    let pw = PleW::embed_only(&dw);
    let plain = Plain::new(&g, 20).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let head = HeadW::from_weights(&dw);
    let gamma_dev = dw.get("output_norm.weight").unwrap().addr;
    println!("emb {:?} head {:?} k {}", pw.emb_ty, head.ty, head.rb);
    let res = g.buffer(Heap::Device, 8192 * 4).unwrap();
    let mixed = g.buffer(Heap::Device, 8192 * 4).unwrap();
    let logits = g
        .buffer(Heap::Device, engine::sample::N_VOCAB as u64 * 4)
        .unwrap();
    let step = g.buffer(Heap::Host, 64).unwrap();
    let toks = [51844u32, 0, 248319];
    let gamma = w.output_norm.dequant(&w.model);
    let eps = w.cfg.rms_eps;
    for &tk in &toks {
        g.once(|r| {
            r.fill(&step, 0, 4, 7); // pos
            r.fill(&step, 4, 4, tk);
        })
        .unwrap();
        // stage 1: embed
        let mut rec = g.record(false).unwrap();
        pk.record_embed(&mut rec, &pw, step.addr, res.addr);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        let v = f32s(&g, &res, 5120);
        let (nan, bad, lo, hi) = stats(&v);
        let cpu = w.token_embd.dequant_rows(&w.model, tk as u64, 1);
        let mut mism = 0usize;
        let mut worst = 0f32;
        for i in 0..5120.min(cpu.len()) {
            if v[i].is_finite() {
                let d = (v[i] - cpu[i]).abs();
                worst = worst.max(d);
                if d > 1e-3 {
                    mism += 1;
                }
            }
        }
        println!(
            "tok {tk} embed: {nan} NaN / {bad} non-finite of 5120, [{lo}, {hi}], cpu mism {mism} worst {worst}"
        );
        // stage 2: rms norm (same gamma the head stage would use)
        let mut rec = g.record(false).unwrap();
        plain.record_norm(&mut rec, res.addr, gamma_dev, mixed.addr, eps);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        let mn = f32s(&g, &mixed, 5120);
        let (nan, bad, lo, hi) = stats(&mn);
        let mut mism = 0usize;
        let mut worst = 0f32;
        for i in 0..5120 {
            if mn[i].is_finite() {
                let d = (mn[i] - cpu[i] * gamma[i]).abs();
                worst = worst.max(d);
                if d > 1e-3 {
                    mism += 1;
                }
            }
        }
        println!(
            "tok {tk} norm: {nan} NaN / {bad} non-finite, [{lo}, {hi}], cpu mism {mism} worst {worst}"
        );
        // stage 3: LM head (Q6_K 5120 × 248320)
        let mut rec = g.record(false).unwrap();
        mv.record(
            &mut rec,
            head.ty,
            head.w,
            5120,
            head.rb,
            engine::sample::N_VOCAB,
            mixed.addr,
            logits.addr,
        );
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        let lg = f32s(&g, &logits, engine::sample::N_VOCAB as usize);
        let (nan, bad, lo, hi) = stats(&lg);
        println!(
            "tok {tk} head: {nan} NaN / {bad} non-finite of {}, [{lo}, {hi}]",
            lg.len()
        );
        // CPU check of a few head rows against the same mixed vector
        for &row in &[0u64, 1, engine::sample::N_VOCAB as u64 - 1] {
            let cr: Vec<f32> = w.output.sub(row, 1).dequant(&w.model);
            let dot: f32 = cr.iter().zip(mn.iter()).map(|(a, b)| a * *b).sum();
            println!("  row {row}: gpu {} cpu {dot:.6}", lg[row as usize]);
        }
    }
}
