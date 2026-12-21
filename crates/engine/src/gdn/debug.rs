//! QM3 bisection inside the GDN layer: one isolated layer-0 record on real weights, every stage
//! (qkv/z/beta/alpha projections, conv, delta, gated norm, out projection) compared against the same
//! math recomputed in the test from the GPU's own buffers. The first stage that diverges is the bug.
//!
//! `MAD_ENGINE_QWEN36=... cargo test -p engine --release -- --ignored gdn0_vs_reference --nocapture`

use super::{ConvArgs, DeltaArgs, GdnKernels, GdnScratch, GdnState, GdnW, NormArgs};
use crate::matvec::MatVec;
use gpu::{Gpu, Heap};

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

/// f32 row-major mat-vec over a dequantized [rows, k] view, same order as the kernel's output.
fn mv_ref(view: &model::View, m: &gguf::Model, x: &[f32]) -> Vec<f32> {
    let w = view.dequant(m);
    let k = x.len();
    let rows = w.len() / k;
    (0..rows)
        .map(|o| (0..k).map(|i| w[o * k + i] * x[i]).sum())
        .collect()
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_QWEN36"]
fn gdn0_vs_reference() {
    let Ok(path) = std::env::var("MAD_ENGINE_QWEN36") else {
        return eprintln!("MAD_ENGINE_QWEN36 absent, skipped");
    };
    let w = model::qwen35::open(&path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let id = tok.encode("The", true)[0];
    let g = Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
    let gw = GdnW::from_q35(&dw, 0);
    let k = GdnKernels::new(&g).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let bar = |n: u64| -> gpu::Buffer {
        let b = g.buffer(Heap::Bar, n * 4).unwrap();
        unsafe { std::ptr::write_bytes(b.mapped().unwrap(), 0, (n * 4) as usize) };
        b
    };
    let (x, st_buf, state, out) = (
        bar(2048),
        bar(12288),
        bar(GdnState::S_FLOATS + GdnState::WIN_FLOATS),
        bar(2048),
    );
    let ba = bar(64);
    let qkv = bar(8192);
    let o = bar(4096);
    let y = bar(4096);
    let s = GdnScratch {
        qkvz: st_buf.addr,
        ba: ba.addr,
        qkv: qkv.addr,
        o: o.addr,
        y: y.addr,
    };
    let f = |b: &gpu::Buffer, n: u64| unsafe {
        std::slice::from_raw_parts(b.mapped().unwrap() as *const f32, n as usize).to_vec()
    };

    // input: the CPU-dequant embedding row of token `id`
    let emb = w.token_embd.dequant_rows(&w.model, id as u64, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(emb.as_ptr() as *const u8, x.mapped().unwrap(), 2048 * 4);
    }

    let mut r = g.record(true).unwrap();
    mv.record(
        &mut r, gw.qkvz_ty, gw.qkvz, 2048, gw.qkvz_rb, 8192, x.addr, s.qkvz,
    );
    mv.record(
        &mut r,
        gw.qkvz_ty,
        gw.z,
        2048,
        gw.z_rb,
        4096,
        x.addr,
        s.qkvz + 8192 * 4,
    );
    mv.record(&mut r, gw.ba_ty, gw.ba, 2048, gw.ba_rb, 32, x.addr, s.ba);
    mv.record(
        &mut r,
        gw.ba_ty,
        gw.alpha,
        2048,
        gw.alpha_rb,
        32,
        x.addr,
        s.ba + 32 * 4,
    );
    r.barrier();
    r.dispatch(
        &k.conv,
        [64, 1, 1],
        &ConvArgs {
            qkv: s.qkvz,
            w: gw.conv,
            win: GdnState::win(state.addr),
            out: s.qkv,
            eps: w.cfg.rms_eps,
            stride: 8192,
            pad: 0,
        },
    );
    r.barrier();
    r.dispatch(
        &k.delta,
        [4, 32, 1],
        &DeltaArgs {
            s: state.addr,
            qkv: s.qkv,
            ba: s.ba,
            dt_bias: gw.dt_bias,
            a: gw.a,
            o: s.o,
            rank: 32,
            pad: 0,
        },
    );
    r.barrier();
    r.dispatch(
        &k.norm_silu,
        [32, 1, 1],
        &NormArgs {
            o: s.o,
            z: s.qkvz + 8192 * 4,
            gamma: gw.norm,
            y: s.y,
            eps: w.cfg.rms_eps,
            zs: 0,
            qkv: 0,
            ba: 0,
            st_qkv: 0,
            st_ba: 0,
            os: 4096,
        },
    );
    r.barrier();
    mv.record(
        &mut r, gw.out_ty, gw.out, 4096, gw.out_rb, 2048, s.y, out.addr,
    );
    r.barrier();
    g.run(&r.finish().unwrap()).unwrap();

    // stage 1: the four projections (mat-vecs on the real weight tensors)
    let g = &w.layers[0];
    let gdn = match &g.mixer {
        model::qwen35::Q35Mixer::Gdn(gd) => gd,
        _ => unreachable!(),
    };
    let want = [
        ("qkv", mv_ref(&gdn.qkv, &w.model, &emb), f(&st_buf, 8192)),
        (
            "z",
            mv_ref(&gdn.z, &w.model, &emb),
            f(&st_buf, 12288)[8192..].to_vec(),
        ),
        ("beta", mv_ref(&gdn.beta, &w.model, &emb), f(&ba, 32)),
        (
            "alpha",
            mv_ref(&gdn.alpha, &w.model, &emb),
            f(&ba, 64)[32..].to_vec(),
        ),
    ];
    for (name, want, got) in want {
        let (rel, mx) = stat(&got, &want);
        println!("proj {name:5}: rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
        assert!(rel < 2e-3, "projection {name} diverges");
    }

    // stage 2: conv (zero window: only the last tap fires) + silu + per-head q/k norm
    let cw = gdn.conv1d.dequant(&w.model);
    let qkv0 = f(&st_buf, 8192);
    let mut cv = vec![0f32; 8192];
    for c in 0..8192 {
        let t = cw[3 + 4 * c] * qkv0[c];
        cv[c] = t / (1.0 + (-t).exp());
    }
    for h in 0..32 {
        // 16 q heads then 16 k heads, 128 channels each
        let seg = &mut cv[h * 128..(h + 1) * 128];
        let ss: f32 = seg.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / 128.0 + w.cfg.rms_eps / 128.0).sqrt() / 128f32.sqrt();
        for v in seg.iter_mut() {
            *v *= sc;
        }
    }
    let (rel, mx) = stat(&f(&qkv, 8192), &cv);
    println!("conv       : rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
    assert!(rel < 2e-3, "conv diverges");

    // stage 3: delta on a zero state: o_j[r] = beta_j · v_j[r] · (q_j · k_j) / sqrt(128)
    let qk = f(&qkv, 8192);
    let ba64 = f(&ba, 64);
    let (beta_l, alpha_l) = (ba64[..32].to_vec(), ba64[32..].to_vec());
    let dtb = gdn.dt_bias.dequant(&w.model);
    let av = gdn.a.dequant(&w.model);
    let mut want_o = vec![0f32; 4096];
    for j in 0..32 {
        let h = j % 16;
        let beta = 1.0 / (1.0 + (-beta_l[j]).exp());
        let sx = alpha_l[j] + dtb[j % 32];
        let sp = if sx > 20.0 { sx } else { (1.0 + sx.exp()).ln() };
        let _ = sp * av[j % 32]; // zero state: the decay factor cannot show yet
        let qkdot: f32 = (0..128)
            .map(|i| qk[h * 128 + i] * qk[2048 + h * 128 + i])
            .sum();
        for rr in 0..128 {
            want_o[j * 128 + rr] = beta * qk[4096 + j * 128 + rr] * qkdot / 128f32.sqrt();
        }
    }
    let (rel, mx) = stat(&f(&o, 4096), &want_o);
    println!("delta      : rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
    assert!(rel < 2e-3, "delta diverges");

    // stage 4: gated norm (silu(z)) and the out projection
    let zv = f(&st_buf, 12288);
    let nv = gdn.norm.dequant(&w.model);
    let oo = f(&o, 4096);
    let mut want_y = vec![0f32; 4096];
    for h in 0..32 {
        let seg = &oo[h * 128..(h + 1) * 128];
        let ss: f32 = seg.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / 128.0 + w.cfg.rms_eps).sqrt();
        for i in 0..128 {
            let z = zv[8192 + h * 128 + i];
            want_y[h * 128 + i] = sc * seg[i] * nv[i] * z / (1.0 + (-z).exp());
        }
    }
    let (rel, mx) = stat(&f(&y, 4096), &want_y);
    println!("gnorm      : rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
    assert!(rel < 2e-3, "gated norm diverges");

    // stage 5: the full mixer vs the QM2 reference trace
    let rr = reference::qwen35::Q35Reference::new(&w, reference::qwen35::Q35Opts::default());
    let mut stt = reference::qwen35::Q35State::new(&w);
    let mut trace = Vec::new();
    rr.logits_traced(&mut stt, &[id], Some(&mut trace));
    let (rel, mx) = stat(&f(&out, 2048), &trace[0][..2048]);
    println!("gdn mix    : rel-L2 {rel:.3e} max|Δ| {mx:.3e}");
    println!("gpu: {:?}\nref: {:?}", f(&out, 8), &trace[0][..8]);
    assert!(rel < 2e-2, "GDN mix diverges from the reference");
}
