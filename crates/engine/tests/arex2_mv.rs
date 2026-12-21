//! AR2 card isolation: the mat-vec shape of the GDN z projection (Q8_0, K 5120, rows 6144 — the
//! `units = 80` skeleton the all-NaN step hits) on synthetic weights, against the CPU dot. A pass
//! names the device-side `attn_gate` bytes (the upload) guilty; a fail names the kernel.
//!
//! `cargo test -p engine --release --test arex2_mv -- --ignored --nocapture` (needs the GPU only)

use engine::matvec::MatVec;
use gpu::{Gpu, Heap, Staging};

#[test]
#[ignore = "needs the GPU"]
fn q8_k5120_rows6144() {
    let g = Gpu::new().unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let k = 5120usize;
    let rows = 6144usize;
    let rb = 5440usize; // Q8_0: 5120/32 blocks × 34 B
    let wb = g.buffer(Heap::Device, (rb * rows) as u64).unwrap();
    let xb = g.buffer(Heap::Device, (k * 4) as u64).unwrap();
    let yb = g.buffer(Heap::Device, (rows * 4) as u64).unwrap();
    // synthetic weights: d = 1.0 (0x3C00), q = ((r + i) % 17) − 8
    let mut wv = vec![0u8; rb * rows];
    let mut q = vec![0i8; k * rows];
    for r in 0..rows {
        for b in 0..k / 32 {
            wv[r * rb + b * 34 + 1] = 0x3c; // f16 1.0, little endian
        }
        for i in 0..k {
            let v = ((r + i) % 17) as i8 - 8;
            q[r * k + i] = v;
            wv[r * rb + (i / 32) * 34 + 2 + i % 32] = v as u8;
        }
    }
    let x: Vec<f32> = (0..k).map(|i| 0.001 * i as f32).collect();
    let xv: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    g.upload(&mut st, &xb, 0, &xv).unwrap();
    g.upload(&mut st, &wb, 0, &wv).unwrap();
    let mut rec = g.record(false).unwrap();
    mv.record(
        &mut rec,
        gguf::GgmlType::Q8_0,
        wb.addr,
        k as u64,
        rb as u64,
        rows as u32,
        xb.addr,
        yb.addr,
    );
    rec.barrier_host();
    g.run(&rec.finish().unwrap()).unwrap();
    let mut yv = vec![0u8; rows * 4];
    g.download(&yb, 0, &mut yv).unwrap();
    let y: Vec<f32> = yv
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut mism = 0usize;
    let mut first = None;
    for r in 0..rows {
        let acc: f32 = (0..k).map(|i| q[r * k + i] as f32 * x[i]).sum();
        let d = (y[r] - acc).abs();
        if !y[r].is_finite() || d > 1e-2 {
            mism += 1;
            if first.is_none() {
                first = Some((r, y[r], acc));
            }
        }
    }
    println!("q8 k5120 rows6144: {mism} mism rows of {rows}, first {first:?}");
    assert_eq!(
        mism, 0,
        "skeleton Q8_0 K5120 rows6144 diverges from the CPU"
    );
}
