//! QM3 bisection: which layer first breaks the qwen35moe GPU step? One prompt is fed token by
//! token; the per-layer residual snapshots (enable_snapshots, now recorded by `record35` too) are
//! compared against the QM2 reference's residual rebuilt from its per-layer trace
//! (`logits_traced` gives the mixer and ffn outputs of the last chunk). The first layer whose
//! residual diverges past tolerance localises the bug to that layer's mixer (GDN or dense attn) or
//! its MoE.
//!
//! `MAD_ENGINE_QWEN36=/path/to/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf cargo test -p engine --release
//!  --test q35_bisect -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::qwen35::{Q35Opts, Q35Reference, Q35State};

const CTX: u32 = 8192;
const D: usize = 2048;

fn cmp(gpu: &[f32], want: &[f32]) -> (f64, f64, usize) {
    // (rel-L2, max |Δ|, index of the max |Δ|)
    let (mut d, mut n, mut mx, mut at) = (0f64, 0f64, 0f64, 0usize);
    for (i, (x, y)) in gpu.iter().zip(want).enumerate() {
        let e = (*x as f64 - *y as f64).abs();
        d += e * e;
        n += (*y as f64).powi(2);
        if e > mx {
            (mx, at) = (e, i);
        }
    }
    ((d / n.max(1e-30)).sqrt(), mx, at)
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn layer_bisect() {
    let Ok(mp) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The capital of France is", true);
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
    dec.enable_snapshots().unwrap();
    let zero = vec![0f32; 2048];
    for (p, &t) in ids.iter().enumerate() {
        dec.step(t, p as u32, &zero, &SampleParams::greedy())
            .unwrap();
    }
    let snaps = dec.snapshots().unwrap();

    // reference on the whole prompt in one chunk; trace = [mix0, ffn0, mix1, ffn1, …]
    let r = Q35Reference::new(&w, Q35Opts::default());
    let mut st = Q35State::new(&w);
    let mut trace: Vec<Vec<f32>> = Vec::new();
    r.logits_traced(&mut st, &ids, Some(&mut trace));
    assert_eq!(trace.len(), 2 * w.cfg.n_layer);
    let mut res: Vec<f32> = w
        .token_embd
        .dequant_rows(&w.model, *ids.last().unwrap() as u64, 1);
    let last = ids.len() - 1;
    for l in 0..w.cfg.n_layer {
        let (mix, ffn) = (
            &trace[2 * l][last * D..(last + 1) * D],
            &trace[2 * l + 1][last * D..(last + 1) * D],
        );
        for i in 0..D {
            res[i] += mix[i] + ffn[i];
        }
        let (rel, mx, at) = cmp(&snaps.res[l][..D], &res);
        let kind = if w.cfg.is_recurrent(l) {
            "gdn "
        } else {
            "attn"
        };
        println!(
            "layer {l:2} ({kind}): rel-L2 {rel:.3e} max|Δ| {mx:.3e} at {at}{}",
            if rel > 2e-2 { "   <-- DIVERGES" } else { "" }
        );
        if rel > 2e-2 {
            break;
        }
    }
    dec.destroy();
    dw.free(&g);
}
