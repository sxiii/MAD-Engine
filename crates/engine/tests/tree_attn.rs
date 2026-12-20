//! R3 P3 gate: the tree window's attention against plain decoding, bit for bit.
//!
//! The tree window `[id, d1, d1', d2]` puts the alt (`d1'`, column 2) at `d1`'s position: its K/V
//! cannot go to the shared cell, so prep writes them to the scratch slot (`AttnScratch::tkv`),
//! column 2 never writes the pooled ring (d2's branch scores the closing block against `d1`'s
//! key) and the score kernels override the pooled read for column 2 with the alt's pooled block
//! (`pooled_x`). This test runs the whole attention layer (`AttnKernels::record_cols`, four
//! columns with the tree step words) against four plain one-column records from the same cache
//! snapshot and requires:
//!
//! - every column's `out` row (and its prep `q` / `iq`) bit-identical to the plain run of that
//!   column's token at that column's position — column 2 against the plain run of the alt at
//!   `d1`'s position;
//! - the cache byte-identical to what the plain chain (id, d1, d2 — column 2 writes nothing to
//!   the cache) left it;
//! - the scratch's K/V planes equal to the plain alt run's cell;
//! - the `[0, 2]` conversion fix-up (prep workgroup 23): on the next step, with the commit words
//!   set, cell `pos0 + 1` must end up holding the alt's K/V.
//!
//! `POS0` is chosen so `(POS0 + 1) % 4 == 3`: the alt's position closes a pooled block, which is
//! exactly the collision the `pooled_x` override exists for. Every (cache format, score form)
//! combination runs in one process (the weights load once — they have no Drop).
//!
//! `cargo test -p engine --release --test tree_attn -- --ignored --nocapture`

use engine::attn::{AttnCache, AttnKernels, AttnScratch, AttnW};
use engine::matvec::MatVec;
use engine::weights::{DeviceWeights, load};
use gpu::{Gpu, Heap, Staging};

/// Deterministic PRNG (the LCG the other tests use).
struct Rng(u32);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    fn f32(&mut self) -> f32 {
        let m = (self.next_u32() >> 8) as f32; // 0..2^24
        (m / 8388608.0 - 1.0) * 1.999_999_9
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.f32()).collect()
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn up(g: &Gpu, st: &mut Staging, ar: &gpu::Arena, a: u64, b: &[u8]) {
    let base = ar.buffer.addr;
    st.upload(g, &ar.buffer, a - base, b).unwrap();
}
fn read_b(g: &Gpu, ar: &gpu::Arena, a: u64, n: usize) -> Vec<u8> {
    let base = ar.buffer.addr;
    let mut b = vec![0u8; n];
    g.download(&ar.buffer, a - base, &mut b).unwrap();
    b
}
fn read(g: &Gpu, ar: &gpu::Arena, a: u64, n: usize) -> Vec<f32> {
    f32s(&read_b(g, ar, a, n * 4))
}

const CTX: u32 = 4096;
/// The window's first position: `(POS0 + 1) % 4 == 3`, so the alt's position closes pooled block
/// `(POS0 + 1) / 4` — the pooled-block collision.
const POS0: u32 = 66;
/// The tree's per-column position offsets (step words 14..17).
const TREE_POS: [u32; 4] = [0, 1, 1, 2];
/// Step-buffer word byte offsets.
const W0: usize = 0;
const W2: usize = 8;
const W3: usize = 12;
const W8: usize = 32;
const W13: usize = 52;
const WPOS: usize = 56;

struct Lab {
    g: Gpu,
    _dw: DeviceWeights,
    ar: gpu::Arena,
    st: Staging,
    mv: MatVec,
    s: AttnScratch,
    aw: AttnW,
    eps: f32,
    rope_base: f32,
    /// [71][2048]: the warm-up tokens, then id, d1, alt, d2, then the fix-up step's token.
    xs: Vec<f32>,
}

impl Lab {
    fn new() -> Lab {
        let mp = gguf::locate::model_path();
        let w = model::Weights::open(&mp).unwrap();
        let g = Gpu::new().unwrap();
        let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
        let il = (0..w.cfg.n_layer)
            .find(|&i| !w.cfg.is_recurrent(i))
            .expect("an attention layer");
        let mv = MatVec::new(&g).unwrap();
        let st = Staging::new(&g, 12 << 20).unwrap();
        let mut ar = g.arena(Heap::Bar, 96 << 20).unwrap();
        // `AttnScratch::bytes` sizes every buffer for one column; the tree window runs
        // `record_cols` with four columns back to back, so each gets four copies (the decoder's
        // `Scratch::alloc` does the same). An undersized `part` would spill into the cache the
        // sparse attention of the other columns reads.
        const COLS: u64 = 4;
        let a: Vec<u64> = AttnScratch::bytes(CTX)
            .iter()
            .map(|&b| ar.alloc(b * COLS).unwrap().addr)
            .collect();
        let s = AttnScratch {
            qf: a[0],
            kf: a[1],
            vf: a[2],
            ikf: a[3],
            iqf: a[4],
            q: a[5],
            iq: a[6],
            score: a[7],
            sel: a[8],
            part: a[9],
            o: a[10],
            tkv: a[11],
        };
        let aw = AttnW::from_weights(&dw, il);
        let mut rng = Rng(0x73ee);
        Lab {
            g,
            _dw: dw,
            ar,
            st,
            mv,
            s,
            aw,
            eps: w.cfg.rms_eps,
            rope_base: w.cfg.rope_freq_base as f32,
            xs: rng.vec(71 * 2048),
        }
    }

    /// One (cache format, score form) combination: warm up the cache to `POS0`, run the tree
    /// window and the plain references, compare.
    fn phase(&mut self, q8: bool, win: bool) {
        let tag = format!("q8={q8} score_win={win}");
        if win {
            unsafe { std::env::set_var("ATTN_SCORE_WIN", "1") };
        } else {
            unsafe { std::env::remove_var("ATTN_SCORE_WIN") };
        }
        // the score form is chosen when the kernels are built, so each phase builds its own
        // (`AttnKernels::new` reads `ATTN_SCORE_WIN` once)
        let ak = AttnKernels::new(&self.g).unwrap();
        // destructured so the recorded commands' borrows of the GPU do not block the arena /
        // staging uses around them
        let Lab {
            g,
            ar,
            st,
            mv,
            s,
            aw,
            eps,
            rope_base,
            xs,
            ..
        } = self;
        let cb = AttnCache::cell_bytes(q8);
        let cbytes = AttnCache::bytes(CTX, q8) as usize;
        let base = ar.alloc(cbytes as u64).unwrap().addr;
        let cache = AttnCache::plain(CTX, base, q8);
        let step = ar.alloc(256).unwrap().addr;
        let x = ar.alloc(4 * 2048 * 4).unwrap().addr;
        let out = ar.alloc(4 * 2048 * 4).unwrap().addr;
        up(g, st, ar, step, &vec![0u8; 256]);

        // the warm-up recording: one plain column at the step buffer's word 0
        let warm = {
            let mut rec = g.record(false).unwrap();
            ak.record_cols(
                &mut rec, mv, aw, s, &cache, *eps, *rope_base, step, x, out, s.tkv, 1,
            );
            rec.barrier_host();
            rec.finish().unwrap()
        };

        // fill cells 0..POS0 with plain steps
        for t in 0..POS0 {
            let mut h = [0u8; 256];
            h[W0..W0 + 4].copy_from_slice(&t.to_le_bytes());
            up(g, st, ar, step, &h);
            up(
                g,
                st,
                ar,
                x,
                &bytes(&xs[t as usize * 2048..(t + 1) as usize * 2048]),
            );
            st.flush(g).unwrap();
            g.run(&warm).unwrap();
        }
        let snap = read_b(g, ar, base, cbytes);

        // the tree window: [id, d1, alt, d2] at POS0 with the tree step words
        up(g, st, ar, base, &snap);
        let mut h = [0u8; 256];
        h[W0..W0 + 4].copy_from_slice(&POS0.to_le_bytes());
        h[W13..W13 + 4].copy_from_slice(&1u32.to_le_bytes());
        for (i, &p) in TREE_POS.iter().enumerate() {
            h[WPOS + 4 * i..WPOS + 4 * i + 4].copy_from_slice(&p.to_le_bytes());
        }
        up(g, st, ar, step, &h);
        up(
            g,
            st,
            ar,
            x,
            &bytes(&xs[POS0 as usize * 2048..(POS0 as usize + 4) * 2048]),
        );
        st.flush(g).unwrap();
        let tree = {
            let mut rec = g.record(false).unwrap();
            ak.record_cols(
                &mut rec, mv, aw, s, &cache, *eps, *rope_base, step, x, out, s.tkv, 4,
            );
            rec.barrier_host();
            rec.finish().unwrap()
        };
        g.run(&tree).unwrap();
        let out_t = read(g, ar, out, 4 * 2048);
        let q_t = read(g, ar, s.q, 4 * 4096);
        let iq_t = read(g, ar, s.iq, 4 * 512);
        let tkv = read_b(g, ar, s.tkv, 4096);
        let cache_t = read_b(g, ar, base, cbytes);

        // the plain chain the tree must equal: id, d1, d2 (column 2 writes nothing to the cache)
        // — and columns 0, 1, 3's outputs and prep against each plain run.
        up(g, st, ar, base, &snap);
        let mut cache_p = Vec::new();
        for &(tci, tok) in &[(0usize, 0usize), (1, 1), (3, 3)] {
            let pos = POS0 + TREE_POS[tok];
            let mut h = [0u8; 256];
            h[W0..W0 + 4].copy_from_slice(&pos.to_le_bytes());
            up(g, st, ar, step, &h);
            up(
                g,
                st,
                ar,
                x,
                &bytes(
                    &xs[((POS0 + tok as u32) as usize) * 2048
                        ..((POS0 + tok as u32 + 1) as usize) * 2048],
                ),
            );
            st.flush(g).unwrap();
            g.run(&warm).unwrap();
            assert_eq!(
                &out_t[tci * 2048..(tci + 1) * 2048],
                &read(g, ar, out, 2048)[..],
                "{tag}: column {tci}'s output row vs plain decoding"
            );
            assert_eq!(
                &q_t[tci * 4096..(tci + 1) * 4096],
                &read(g, ar, s.q, 4096)[..],
                "{tag}: column {tci}'s prep q vs plain decoding"
            );
            assert_eq!(
                &iq_t[tci * 512..(tci + 1) * 512],
                &read(g, ar, s.iq, 512)[..],
                "{tag}: column {tci}'s prep iq vs plain decoding"
            );
            if tci == 3 {
                cache_p = read_b(g, ar, base, cbytes);
            }
        }
        assert_eq!(
            cache_t, cache_p,
            "{tag}: the tree window left the cache exactly where the plain chain did"
        );

        // the alt: a plain run of the alt at d1's position (after d1, so cell POS0+1 is rewritten)
        up(g, st, ar, base, &snap);
        let mut cell_k = Vec::new();
        let mut cell_v = Vec::new();
        let mut out_c = Vec::new();
        for tok in [0usize, 1, 2] {
            let pos = POS0 + TREE_POS[tok];
            let mut h = [0u8; 256];
            h[W0..W0 + 4].copy_from_slice(&pos.to_le_bytes());
            up(g, st, ar, step, &h);
            up(
                g,
                st,
                ar,
                x,
                &bytes(
                    &xs[((POS0 + tok as u32) as usize) * 2048
                        ..((POS0 + tok as u32 + 1) as usize) * 2048],
                ),
            );
            st.flush(g).unwrap();
            g.run(&warm).unwrap();
            if tok == 2 {
                out_c = read(g, ar, out, 2048);
                cell_k = read_b(g, ar, cache.k() + (POS0 + 1) as u64 * cb, cb as usize);
                cell_v = read_b(g, ar, cache.v() + (POS0 + 1) as u64 * cb, cb as usize);
            }
        }
        assert_eq!(
            &out_t[2 * 2048..3 * 2048],
            &out_c[..],
            "{tag}: column 2 (the alt) vs plain decoding of the alt at d1's position"
        );
        let (tk, tv): (&[u8], &[u8]) = if q8 {
            (&tkv[..544], &tkv[544..1088])
        } else {
            (&tkv[..1024], &tkv[1024..2048])
        };
        assert_eq!(
            cell_k, tk,
            "{tag}: the scratch's K plane vs the plain alt's cell K"
        );
        assert_eq!(
            cell_v, tv,
            "{tag}: the scratch's V plane vs the plain alt's cell V"
        );

        // the [0, 2] conversion fix-up: on the tree's cache (d1 at cell POS0+1) the next step,
        // with the commit words set, must copy the alt's K/V from the scratch into the cell.
        up(g, st, ar, base, &cache_t);
        let mut h = [0u8; 256];
        h[W0..W0 + 4].copy_from_slice(&(POS0 + 2).to_le_bytes());
        h[W2..W2 + 4].copy_from_slice(&2u32.to_le_bytes());
        h[W3..W3 + 4].copy_from_slice(&1u32.to_le_bytes());
        h[W8..W8 + 4].copy_from_slice(&0u32.to_le_bytes());
        h[W8 + 4..W8 + 8].copy_from_slice(&2u32.to_le_bytes());
        up(g, st, ar, step, &h);
        up(
            g,
            st,
            ar,
            x,
            &bytes(&xs[(POS0 + 4) as usize * 2048..(POS0 + 5) as usize * 2048]),
        );
        st.flush(g).unwrap();
        g.run(&warm).unwrap();
        let ck = read_b(g, ar, cache.k() + (POS0 + 1) as u64 * cb, cb as usize);
        let cv = read_b(g, ar, cache.v() + (POS0 + 1) as u64 * cb, cb as usize);
        assert_eq!(
            ck, cell_k,
            "{tag}: the fix-up put the alt's K into cell POS0+1"
        );
        assert_eq!(
            cv, cell_v,
            "{tag}: the fix-up put the alt's V into cell POS0+1"
        );
        println!("tree_attn_vs_plain: {tag} ok");
    }
}

/// One process loads the weights (they have no Drop): all four combinations run here, in order.
#[test]
#[ignore]
fn tree_attn_vs_plain() {
    let mut lab = Lab::new();
    for &(q8, win) in &[(false, false), (false, true), (true, false), (true, true)] {
        lab.phase(q8, win);
    }
}
