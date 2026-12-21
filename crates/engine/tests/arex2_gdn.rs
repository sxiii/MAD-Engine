//! AR2 card isolation: one GDN layer (`blk.0`) on a zero state, fed a finite input — the bisection
//! of the all-NaN logits at `DEC_LAYERS=1` (embed+norm+head are proven finite, so the trunk's GDN
//! step is the suspect). Downloads the projections, conv output, delta output, gated norm output,
//! the state and the layer output.
//!
//! `MAD_ENGINE_AREX2=/path/to/BAAI_AREX-2-IQ4_XS.gguf cargo test -p engine --release
//! --test arex2_gdn -- --ignored --nocapture`

use engine::gdn::{GdnGeom, GdnKernels, GdnScratch, GdnW};
use engine::matvec::MatVec;
use engine::weights::load;
use gpu::{Buffer, Gpu, Heap, Staging};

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

fn report(g: &Gpu, name: &str, b: &Buffer, n: usize) {
    let mut buf = vec![0u8; n * 4];
    g.download(b, 0, &mut buf).unwrap();
    let v: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let (nan, bad, lo, hi) = stats(&v);
    println!("{name}: {nan} NaN / {bad} non-finite of {n}, [{lo}, {hi}]");
    // the contiguous NaN runs: their start, length and the row of the first element
    let mut i = 0;
    let mut runs = Vec::new();
    while i < v.len() {
        if v[i].is_nan() {
            let j0 = i;
            while i < v.len() && v[i].is_nan() {
                i += 1;
            }
            runs.push((j0, i - j0));
        } else {
            i += 1;
        }
    }
    if !runs.is_empty() {
        println!(
            "  NaN runs (start, len): {:?} (+{} more)",
            &runs[..runs.len().min(6)],
            runs.len().saturating_sub(6)
        );
    }
}

#[test]
#[ignore = "needs the GPU and MAD_ENGINE_AREX2"]
fn gdn_step0() {
    let Ok(mp) = std::env::var("MAD_ENGINE_AREX2") else {
        return eprintln!("MAD_ENGINE_AREX2 absent, skipped");
    };
    let w = model::qwen35::open_dense(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let geom = GdnGeom::Q35D;
    let gw = GdnW::from_weights(&dw, 0);
    println!(
        "q35d={} qkvz {:#x} rb {} z {:#x} rb {} ba {:#x} rb {} out {:#x} rb {}",
        gw.q35d, gw.qkvz, gw.qkvz_rb, gw.z, gw.z_rb, gw.ba, gw.ba_rb, gw.out, gw.out_rb
    );
    let gk = GdnKernels::new(&g).unwrap();
    let mv = MatVec::new(&g).unwrap();
    // weight integrity: the device bytes of the layer's tensors vs the file's (an upload or
    // placement bug shows here as garbage — NaN Q8_0 scales in the projection)
    for name in [
        "blk.0.attn_gate.weight",
        "blk.0.attn_qkv.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ssm_conv1d.weight",
    ] {
        let t = dw.get(name).unwrap();
        let arena = dw
            .arenas
            .iter()
            .find(|a| t.addr >= a.buffer.addr && t.addr + t.bytes <= a.buffer.addr + a.buffer.size)
            .expect("tensor inside an arena");
        let off = t.addr - arena.buffer.addr;
        let mut dv = vec![0u8; t.bytes as usize];
        g.download(&arena.buffer, off, &mut dv).unwrap();
        let ti = w.model.tensors().iter().find(|i| i.name == name).unwrap();
        let mut fv = vec![0u8; t.bytes as usize];
        w.model.read_at(ti, 0, &mut fv, 0).unwrap();
        let mism = dv.iter().zip(&fv).filter(|(a, b)| a != b).count();
        println!(
            "{name}: {off:#x} +{} B, device-vs-file mism {mism}",
            t.bytes
        );
    }
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let xb = g.buffer(Heap::Device, 5120 * 4).unwrap();
    let ob = g.buffer(Heap::Device, 5120 * 4).unwrap();
    let sb = g
        .buffer(Heap::Device, geom.bytes().next_multiple_of(256))
        .unwrap();
    // the scratch buffers as owned buffers for the download
    let qkvzb = g.buffer(Heap::Device, 16_384 * 4).unwrap();
    let bak = g.buffer(Heap::Device, 96 * 4).unwrap();
    let qkvb = g.buffer(Heap::Device, 10_240 * 4).unwrap();
    let obk = g.buffer(Heap::Device, 6_144 * 4).unwrap();
    let yb = g.buffer(Heap::Device, 6_144 * 4).unwrap();
    let sc = GdnScratch {
        qkvz: qkvzb.addr,
        ba: bak.addr,
        qkv: qkvb.addr,
        o: obk.addr,
        y: yb.addr,
    };
    g.once(|r| {
        r.fill(&sb, 0, sb.size, 0);
        r.fill(&xb, 0, 5120 * 4, 0);
    })
    .unwrap();
    let mut xbh = vec![0u8; 5120 * 4];
    for i in 0..5120 {
        xbh[4 * i..4 * i + 4].copy_from_slice(&(0.001f32 * i as f32).to_le_bytes());
    }
    g.upload(&mut st, &xb, 0, &xbh).unwrap();
    let mut rec = g.record(false).unwrap();
    gk.record(&mut rec, &mv, &gw, &sc, 1e-6, sb.addr, xb.addr, ob.addr);
    rec.barrier_host();
    g.run(&rec.finish().unwrap()).unwrap();
    report(&g, "qkvz", &qkvzb, 16_384);
    // the qkv projection region alone (floats 0..10240): finite but possibly garbage? and the
    // z region's finite rows against the CPU reference of the same weights
    {
        let mut buf = vec![0u8; 16_384 * 4];
        g.download(&qkvzb, 0, &mut buf).unwrap();
        let v: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let q: Vec<f32> = v[..10_240].to_vec();
        let (lo, hi) = q
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
                (a.min(x), b.max(x))
            });
        println!("qkvz[0..10240] attn_qkv projection: [{lo}, {hi}]");
        let xbh: Vec<f32> = (0..5120).map(|i| 0.001 * i as f32).collect();
        for name in ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"] {
            let ti = w.model.tensors().iter().find(|i| i.name == name).unwrap();
            let rows = 4usize;
            let cpu = model::View::whole(ti).sub(0, rows as u64).dequant(&w.model);
            for r in 0..rows {
                let dot: f32 = cpu[r * 5120..(r + 1) * 5120]
                    .iter()
                    .zip(&xbh)
                    .map(|(a, b)| a * b)
                    .sum();
                let gv = if name.contains("qkv") {
                    v[r]
                } else {
                    v[10_240 + r]
                };
                println!("  {name} row {r}: gpu {gv:.4} cpu {dot:.4}");
            }
        }
    }
    report(&g, "qkv", &qkvb, 10_240);
    report(&g, "ba", &bak, 96);
    report(&g, "o", &obk, 6_144);
    report(&g, "y", &yb, 6_144);
    report(&g, "state", &sb, geom.s_floats as usize);
    report(&g, "out", &ob, 5120);
}
