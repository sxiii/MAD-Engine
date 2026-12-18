//! MAD-FWSP regression guard: the isolated embed_aq8 dispatch must reproduce the CPU decode of
//! `token_embd.weight` exactly (no NaN, plausible magnitudes, per-group scales/biases as in file).
//! Guards the MFAQ bias-zone offset bug (biases follow the scales zone, `2*groups`, not `4*groups`).
//! `cargo test -p engine --release --test embed_dbg -- --ignored --nocapture`

use engine::ple::{PleKernels, PleW};
use gguf::{GgmlType, Model};
use gpu::{Gpu, Heap};

#[test]
#[ignore = "needs the GPU"]
fn embed_rows() {
    let path = std::env::var("AMD_ENGINE_MODEL").unwrap();
    let m = Model::open(&path).unwrap();
    let t = m.tensor("token_embd.weight").unwrap();
    assert_eq!(t.aq.unwrap().bits, 8, "expected AQ8 emb");
    let g = Gpu::new().unwrap();
    let pk = PleKernels::new(&g).unwrap();

    // upload exactly like the engine's arena: payload (header stripped) at offset 0, emb = addr
    let bytes = m.data(t);
    let payload = &bytes[32..];
    let w = g.buffer(Heap::Bar, payload.len() as u64).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), w.mapped().unwrap(), payload.len());
    }
    let emb = w.addr;

    let mut res = g.buffer(Heap::Bar, 8192 * 4).unwrap();
    let mut step = g.buffer(Heap::Bar, 64).unwrap();
    let plew = PleW {
        emb,
        emb_ty: GgmlType::AQ8,
        emb_rb: t.row_byte_len(),
        key_ty: GgmlType::AQ8,
        key: 0,
        key_rb: 0,
        value_ty: GgmlType::AQ8,
        value: 0,
        value_rb: 0,
        nk: 0,
        nq: 0,
        nc: 0,
        conv: 0,
    };
    let bf16 = |b: &[u8]| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    for tok in [22082u32, 0, 1, 12345] {
        unsafe {
            let rb = res.bytes_mut();
            for c in rb.chunks_mut(4) {
                c.copy_from_slice(&0x7fc0_0000u32.to_le_bytes()); // NaN poison
            }
            step.bytes_mut()[4..8].copy_from_slice(&tok.to_le_bytes()); // kernel reads v[1]
        }
        let mut r = g.record(true).unwrap();
        pk.record_embed_cols(&mut r, &plew, step.addr, res.addr, 1);
        r.barrier();
        g.run(&r.finish().unwrap()).unwrap();
        let out = unsafe { std::slice::from_raw_parts(res.mapped().unwrap() as *const f32, 8192) };
        // CPU expectation from the file
        let row = &payload[tok as usize * 2176..][..2176];
        for st_i in 0..4 {
            let sl = &out[st_i * 2048..(st_i + 1) * 2048];
            let (mut nfin, mut absmax) = (0usize, 0f32);
            for gi in 0..32 {
                let s = bf16(&row[2048 + 2 * gi..][..2]);
                let b = bf16(&row[2112 + 2 * gi..][..2]);
                for q in 0..64 {
                    let v = s * (row[gi * 64 + q] as f32) + b;
                    let got = sl[gi * 64 + q];
                    assert!(
                        got.is_finite(),
                        "tok {tok} stream {st_i}: non-finite at {gi}"
                    );
                    assert!(
                        (got - v).abs() <= 1e-6 * v.abs().max(1.0),
                        "tok {tok} stream {st_i}: {gi} got {got} want {v}"
                    );
                    nfin += 1;
                    absmax = absmax.max(v.abs());
                }
            }
            assert_eq!(nfin, 2048);
            assert!(absmax < 1.0, "tok {tok} stream {st_i}: absmax {absmax}");
        }
        println!("tok {tok}: embed matches the CPU decode, all streams finite and plausible");
    }
}
