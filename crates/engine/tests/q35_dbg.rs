//! QM3 debug helpers for the qwen35moe port. First check: the isolated `embed_q4k` dispatch must
//! reproduce the CPU dequant of the IQ4_XS `token_embd.weight` exactly (the kernel is new; a wrong
//! row would poison every step). `cargo test -p engine --release --test q35_dbg -- --ignored --nocapture`

use engine::ple::{PleKernels, PleW};
use gguf::{GgmlType, Model};
use gpu::{Gpu, Heap};

#[test]
#[ignore = "needs the GPU"]
fn embed_q4k_rows() {
    let path = std::env::var("AMD_ENGINE_QWEN36").unwrap();
    let m = Model::open(&path).unwrap();
    let t = m.tensor("token_embd.weight").unwrap();
    assert_eq!(t.ty, GgmlType::Q4_K);
    let g = Gpu::new().unwrap();
    let pk = PleKernels::new(&g).unwrap();

    // upload exactly like the engine's arena: payload (header stripped) at offset 0, emb = addr
    let bytes = m.data(t);
    let payload = bytes; // no MFAQ header for Q4_K (embed_dbg strips one only for AQ)
    let w = g.buffer(Heap::Bar, payload.len() as u64).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), w.mapped().unwrap(), payload.len());
    }
    let emb = w.addr;
    let rb = t.row_byte_len();
    assert_eq!(rb, 1152, "Q4_K 2048-row bytes");

    let mut res = g.buffer(Heap::Bar, 8192 * 4).unwrap();
    let mut step = g.buffer(Heap::Bar, 64).unwrap();
    let plew = PleW {
        emb,
        emb_ty: GgmlType::Q4_K,
        emb_rb: rb,
        key_ty: GgmlType::F32,
        key: 0,
        key_rb: 0,
        value_ty: GgmlType::F32,
        value: 0,
        value_rb: 0,
        nk: 0,
        nq: 0,
        nc: 0,
        conv: 0,
    };
    for tok in [0u32, 1, 22082, 123456, 248319] {
        unsafe {
            let rb = res.bytes_mut();
            for c in rb.chunks_mut(4) {
                c.copy_from_slice(&0x7fc0_0000u32.to_le_bytes()); // NaN poison
            }
            step.bytes_mut()[4..8].copy_from_slice(&tok.to_le_bytes());
        }
        let mut r = g.record(true).unwrap();
        pk.record_embed_cols(&mut r, &plew, step.addr, res.addr, 1);
        r.barrier();
        g.run(&r.finish().unwrap()).unwrap();
        let out = unsafe { std::slice::from_raw_parts(res.mapped().unwrap() as *const f32, 2048) };
        // CPU expectation from the file
        let row = &payload[tok as usize * rb as usize..(tok as usize + 1) * rb as usize];
        let mut want = vec![0f32; 2048];
        quant::deq_q4_k(row, &mut want);
        let mut worst = 0f32;
        let mut bad = 0usize;
        for (g, w) in out.iter().zip(&want) {
            let e = (g - w).abs();
            worst = worst.max(e);
            if !g.is_finite() || e > 1e-4 {
                bad += 1;
            }
        }
        println!("tok {tok}: worst |Δ| {worst:.2e}, bad {bad}/2048");
        if tok == 0 {
            println!("  row bytes: {:?}", &payload[..20]);
        }
        println!("  gpu:  {:?}", &out[..8]);
        println!("  want: {:?}", &want[..8]);
        assert_eq!(bad, 0, "embed_q4k row {tok}");
    }
}
