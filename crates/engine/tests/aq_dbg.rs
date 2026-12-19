//! MAD-FWSP debug: per-row / per-block AQ matvec parity on one tensor.
//! `cargo test -p engine --release --test aq_dbg -- --ignored --nocapture`

use engine::matvec::{MatVec, reference};
use gguf::Model;
use gpu::{Gpu, Heap, Staging};

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

#[allow(clippy::too_many_arguments)]
fn run(
    mv: &MatVec,
    g: &Gpu,
    st: &mut Staging,
    ty: gguf::GgmlType,
    waddr: u64,
    k: u64,
    rb: u64,
    rows: u32,
    x: &[f32],
) -> Vec<f32> {
    let xbuf = g.buffer(Heap::Device, k * 4).unwrap();
    let ybuf = g.buffer(Heap::Device, u64::from(rows) * 4).unwrap();
    st.upload(g, &xbuf, 0, as_bytes(x)).unwrap();
    st.flush(g).unwrap();
    let mut r = g.record(true).unwrap();
    r.fill(&ybuf, 0, rows as u64 * 4, 0x7fc0_0000);
    r.barrier();
    mv.record(&mut r, ty, waddr, k, rb, rows, xbuf.addr, ybuf.addr);
    let c = r.finish().unwrap();
    g.run(&c).unwrap();
    let mut y = vec![0f32; rows as usize];
    g.download(&ybuf, 0, unsafe {
        std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4)
    })
    .unwrap();
    y
}

#[test]
#[ignore = "needs the GPU"]
fn aq_block_reveal() {
    let path = std::env::var("MAD_ENGINE_MODEL").unwrap();
    let m = Model::open(&path).unwrap();
    let t = m
        .tensors()
        .iter()
        .find(|t| {
            t.name
                == std::env::var("AQ_TENSOR")
                    .unwrap_or_else(|_| "blk.0.ffn_gate_exps.weight".into())
        })
        .unwrap();
    let k = t.dims[0]; // 2048
    let a = t.aq.unwrap();
    println!(
        "{}: bits={} gs={} row_words={} row_bytes={} n_rows={}",
        t.name,
        a.bits,
        a.group_size,
        a.row_words,
        t.row_byte_len(),
        t.n_rows()
    );
    let rows = t.dims[1];
    // 3-D expert tensor: expert 7; 2-D: all rows from 0
    let r0 = if t.dims.len() == 3 { 7 * rows } else { 0 };
    let rb = t.row_byte_len();
    let bytes = rb * rows;
    let g = Gpu::new().unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let wbuf = g.buffer(Heap::Device, bytes.next_multiple_of(256)).unwrap();
    st.upload(&g, &wbuf, 0, m.rows(t, r0, rows)).unwrap();

    // 1) per-row parity with random x (rows 0..4)
    let xr: Vec<f32> = (0..k)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
            (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let y = run(&mv, &g, &mut st, t.ty, wbuf.addr, k, rb, 4, &xr);
    let (want, abs) = reference(&m, t, r0, 4, &xr);
    for r in 0..4usize {
        let e = (y[r] as f64 - want[r]).abs() / abs[r].max(1e-9);
        println!(
            "row {r}: gpu={:>12.6} ref={:>12.6} rel={e:.3e}",
            y[r], want[r]
        );
    }

    // 2) block reveal: one 16-weight (unit) block of ones at a time, row 0
    //    y0 == sum of weights [16u, 16u+16) after dequant
    let n_units = (k / 16) as usize;
    let mut x = vec![0f32; k as usize];
    println!("unit reveal (row 0), first mismatch pattern:");
    let mut bad_units = Vec::new();
    for u in 0..n_units {
        x.iter_mut().for_each(|v| *v = 0.0);
        for i in 16 * u..16 * u + 16 {
            x[i] = 1.0;
        }
        let y0 = run(&mv, &g, &mut st, t.ty, wbuf.addr, k, rb, 1, &x)[0];
        let (w0, a0) = reference(&m, t, r0, 1, &x);
        let e = (y0 as f64 - w0[0]).abs() / a0[0].abs().max(1e-9);
        if e > 2e-4 {
            bad_units.push(u);
            if bad_units.len() <= 12 {
                println!(
                    "  unit {u}: gpu={:>12.4} ref={:>12.4} rel={e:.3e}",
                    y0, w0[0]
                );
            }
        }
    }
    println!(
        "bad units: {} of {} — first: {:?}",
        bad_units.len(),
        n_units,
        bad_units.iter().take(16).collect::<Vec<_>>()
    );

    // 3) group reveal: one 64-weight (group) block at a time
    let gs = a.group_size as usize;
    let n_groups = (k as usize) / gs;
    let mut bad_groups = Vec::new();
    for grp in 0..n_groups {
        x.iter_mut().for_each(|v| *v = 0.0);
        for i in grp * gs..(grp + 1) * gs {
            x[i] = 1.0;
        }
        let y0 = run(&mv, &g, &mut st, t.ty, wbuf.addr, k, rb, 1, &x)[0];
        let (w0, a0) = reference(&m, t, r0, 1, &x);
        let e = (y0 as f64 - w0[0]).abs() / a0[0].abs().max(1e-9);
        if e > 2e-4 {
            bad_groups.push(grp);
        }
    }
    println!(
        "bad groups: {} of {} — first: {:?}",
        bad_groups.len(),
        n_groups,
        bad_groups.iter().take(16).collect::<Vec<_>>()
    );

    // 4) per-weight reveal: x = one-hot(j) reveals the decoded weight j (row 0)
    let n = 2 * gs.min(k as usize);
    let mut shown = 0usize;
    for j in 0..n {
        x.iter_mut().for_each(|v| *v = 0.0);
        x[j] = 1.0;
        let y0 = run(&mv, &g, &mut st, t.ty, wbuf.addr, k, rb, 1, &x)[0];
        let (w0, _) = reference(&m, t, r0, 1, &x);
        if (y0 - w0[0] as f32).abs() > 1e-4 && shown < 24 {
            println!(
                "  w[{j}] (grp {}): gpu={:>10.5} ref={:>10.5}",
                j / gs,
                y0,
                w0[0]
            );
            shown += 1;
        }
    }
    println!("per-weight mismatches in first {n} weights: {shown} shown (of scanned)");
}
/// MAD-FWSP: scan the named tensor's file bytes for NaN/Inf f32 patterns.
#[test]
#[ignore = "no GPU needed"]
fn norm_scan() {
    let path = std::env::var("MAD_ENGINE_MODEL").unwrap();
    let m = Model::open(&path).unwrap();
    let names: Vec<String> = std::env::var("AQ_TENSORS")
        .unwrap_or_else(|_| "blk.0.hc_attn_norm.weight,blk.0.hc_ffn_norm.weight".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .collect();
    for name in names {
        let t = m.tensors().iter().find(|t| t.name == name).unwrap();
        let bytes = m.data(t);
        let (mut nan, mut inf, mut max) = (0usize, 0usize, 0f32);
        for c in bytes.chunks_exact(4) {
            let x = f32::from_le_bytes(c.try_into().unwrap());
            if x.is_nan() {
                nan += 1;
            } else if x.is_infinite() {
                inf += 1;
            } else {
                max = max.max(x.abs());
            }
        }
        println!(
            "{name}: ty={:?} dims={:?} bytes={} nan={nan} inf={inf} absmax={max}",
            t.ty,
            t.dims,
            bytes.len()
        );
    }
}
