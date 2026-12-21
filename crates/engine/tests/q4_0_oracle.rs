//! AR3: the Q4_0 mat-vec kernel against a host oracle. The trunk carries no Q4_0 tensors — the
//! teacher MTP sidecar is `mv_q4_0`'s only user — so this model-free test pins the kernel on
//! synthetic weights with known nibbles, and checks `quant::deq_q4_0` against the same bytes.
//!
//! `cargo test -p engine --release --test q4_0_oracle -- --ignored --nocapture`

use engine::matvec::MatVec;
use gguf::GgmlType;
use gpu::{Gpu, Heap, Staging};

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

/// The block scales the test uses, as f16 bits and their exact f32 values.
const SCALES: [(u16, f32); 4] = [(0x3c00, 1.0), (0xb400, -0.25), (0x3800, 0.5), (0x4000, 2.0)];

/// k = 128 → 4 Q4_0 blocks of 32 weights per row; rb = 4 × 18 B = 72 B per row, 4 rows.
const K: u64 = 128;
const ROWS: u32 = 4;
const RB: u64 = 72;

/// The synthetic weights and activations, plus the host expectation computed straight from the
/// nibbles (f64 lanes) and Σ|w·x| per row for a cancellation-proof tolerance.
fn oracle_data() -> (Vec<u8>, Vec<f32>, Vec<f64>, Vec<f64>) {
    let mut w = vec![0u8; (RB * ROWS as u64) as usize];
    for r in 0..ROWS as usize {
        for b in 0..4usize {
            let blk = &mut w[r * 72 + b * 18..][..18];
            blk[..2].copy_from_slice(&SCALES[b].0.to_le_bytes());
            for j in 0..16 {
                let lo = ((r * 7 + b * 3 + j) % 16) as u8;
                let hi = ((r * 5 + b * 11 + j * 13) % 16) as u8;
                blk[2 + j] = lo | (hi << 4);
            }
        }
    }
    let x: Vec<f32> = (0..K as usize)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
            (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let mut want = vec![0f64; ROWS as usize];
    let mut absw = vec![0f64; ROWS as usize];
    for r in 0..ROWS as usize {
        for b in 0..4usize {
            let d = SCALES[b].1 as f64;
            for j in 0..16 {
                let byte = w[r * 72 + b * 18 + 2 + j];
                for (shift, i) in [(0, b * 32 + j), (4, b * 32 + j + 16)] {
                    let q = ((byte >> shift) & 0xf) as f64 - 8.0;
                    want[r] += d * q * x[i] as f64;
                    absw[r] += (d * q).abs() * x[i].abs() as f64;
                }
            }
        }
    }
    (w, x, want, absw)
}

/// Host-only gate (no GPU): `quant::deq_q4_0` must reproduce the direct nibble math.
#[test]
fn q4_0_host_oracle() {
    let (w, x, want, _) = oracle_data();
    let mut dq = vec![0f32; (K * ROWS as u64) as usize];
    quant::deq_q4_0(&w, &mut dq);
    for r in 0..ROWS as usize {
        let mut wq = 0f64;
        for i in 0..K as usize {
            wq += dq[r * 128 + i] as f64 * x[i] as f64;
        }
        assert!(
            (want[r] - wq).abs() < 1e-9,
            "quant::deq_q4_0 disagrees on row {r}: {} vs {}",
            want[r],
            wq
        );
    }
    println!("quant::deq_q4_0 OK");
}

/// The GPU kernel gate: `mv_q4_0` on the same bytes must land on the host expectation.
#[test]
#[ignore = "needs the GPU"]
fn mv_q4_0_kernel_oracle() {
    let (w, x, want, absw) = oracle_data();
    let g = Gpu::new().unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let wbuf = g
        .buffer(Heap::Device, (RB * ROWS as u64).next_multiple_of(256))
        .unwrap();
    let xbuf = g.buffer(Heap::Device, K * 4).unwrap();
    let ybuf = g.buffer(Heap::Device, ROWS as u64 * 4).unwrap();
    st.upload(&g, &wbuf, 0, &w).unwrap();
    st.upload(&g, &xbuf, 0, as_bytes(&x)).unwrap();
    st.flush(&g).unwrap();
    let mut r = g.record(false).unwrap();
    r.fill(&ybuf, 0, ROWS as u64 * 4, 0x7fc0_0000); // NaN: an unwritten row fails the check
    r.barrier();
    mv.record(
        &mut r,
        GgmlType::Q4_0,
        wbuf.addr,
        K,
        RB,
        ROWS,
        xbuf.addr,
        ybuf.addr,
    );
    let c = r.finish().unwrap();
    g.run(&c).unwrap();
    let mut yb = vec![0u8; ROWS as usize * 4];
    g.download(&ybuf, 0, &mut yb).unwrap();
    let y: Vec<f32> = yb
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut worst = 0f64;
    for r in 0..ROWS as usize {
        // the GPU sums lanes in its own order; compare against Σ|w·x| like the matvec gate
        let e = (y[r] as f64 - want[r]).abs() / absw[r].max(1e-9);
        println!("row {r}: gpu {:.6} want {:.6} rel {e:.2e}", y[r], want[r]);
        assert!(
            e.is_finite() && e < 1e-5,
            "row {r}: gpu {} want {}",
            y[r],
            want[r]
        );
        worst = worst.max(e);
    }
    println!("mv_q4_0 kernel oracle OK, worst rel {worst:.2e}");
}
