//! R3 P2 gate: the tree window's GDN and PLE kernels against plain decoding along each branch, bit for
//! bit. The tree window `[id, d1, d1', d2]` is not a chain: `d1'` (the draft head's second candidate)
//! sits at `d1`'s position behind `id`, and `d2` sits behind `d1`. The kernels carry that with a parent
//! map — `gdn_delta_win` keeps a per-column state snapshot and column `i` reads `s_post[parent[i]]`
//! (parents `[—, 0, 0, 1]`), `gdn_conv_win` / `ple_mix_win` remap each column's conv taps to the three
//! inputs before it in its own branch. Each tree column must therefore be bit-identical to decoding that
//! branch's tokens one window at a time from the same committed state.
//!
//! This file runs the isolated layer kernels (`GdnKernels::record_window`, `PleKernels::
//! record_ple_window`, `GdnKernels::record_commit`) on synthetic inputs — no attention, so it gates P2
//! without P3. The chain-invariance gates (`window_vs_steps`, `mv_cols`) are unchanged and cover the
//! flag-off path; here the flag is on by construction (the tree step words).
//!
//! `cargo test -p engine --release --test tree_win -- --ignored --nocapture`

use engine::gdn::{GdnKernels, GdnScratch, GdnState, GdnStore, GdnW};
use engine::matvec::MatVec;
use engine::ple::{PleKernels, PleScratch, PleW, STORE_BYTES, WIN_BYTES};
use engine::weights::{DeviceWeights, load};
use gpu::{Gpu, Heap, Staging};

/// Deterministic PRNG (same LCG the other tests use) so the state / inputs are reproducible.
struct Rng(u32);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    /// A float in [-1, 1) with ~24 bits of mantissa, never zero and never denormal.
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
fn col(v: &[f32], c: usize, width: usize) -> &[f32] {
    &v[c * width..(c + 1) * width]
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Everything one tree-vs-chain comparison needs: the GPU, the loaded weights, the layer kernels and a
/// scratch arena. `reset` restores the committed state / histories to the fixed starting values so every
/// run starts from the same place.
struct Lab {
    g: Gpu,
    _dw: DeviceWeights,
    eps: f32,
    gdn: GdnKernels,
    ple: PleKernels,
    mv: MatVec,
    gw: GdnW,
    pw: PleW,
    ar: gpu::Arena,
    // gdn
    state: u64,
    state0: Vec<u8>,
    store: GdnStore,
    store0: [Vec<u8>; 3],
    s: GdnScratch,
    x: u64,
    xid: Vec<f32>,
    xd1: Vec<f32>,
    xalt: Vec<f32>,
    xd2: Vec<f32>,
    out: u64,
    step: u64,
    // ple
    ple_win: u64,
    ple_win0: Vec<u8>,
    ple_store: u64,
    ple_res: u64,
    res0: Vec<f32>,
    e: u64,
    eid: Vec<f32>,
    ealt: Vec<f32>,
    ed1: Vec<f32>,
    ed2: Vec<f32>,
    ps: PleScratch,
}

const MAXC: u32 = 4;

impl Lab {
    fn new() -> Lab {
        let mp = gguf::locate::model_path();
        let w = model::Weights::open(&mp).unwrap();
        let g = Gpu::new().unwrap();
        let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
        let mv = MatVec::new(&g).unwrap();
        let gdn = GdnKernels::new(&g).unwrap();
        let ple = PleKernels::new(&g).unwrap();
        // the first recurrent layer is the GDN layer the window kernels run on
        let il = (0..w.cfg.n_layer)
            .find(|&i| w.cfg.is_recurrent(i))
            .expect("a recurrent layer");
        let gw = GdnW::from_weights(&dw, il);
        let pw = PleW::from_weights(&dw);
        let eps = w.cfg.rms_eps;
        let mut ar = g.arena(Heap::Bar, 32 << 20).unwrap();
        let mut rng = Rng(0x5eed);

        // committed GDN state block: S (32×128×128) then the conv window (3×8192)
        let state = ar.alloc(GdnState::BYTES).unwrap().addr;
        let state0 = {
            let mut v = rng.vec(GdnState::S_FLOATS as usize);
            v.extend(rng.vec(GdnState::WIN_FLOATS as usize));
            bytes(&v)
        };
        let store = GdnStore {
            raw: ar.alloc(GdnStore::BYTES[0]).unwrap().addr,
            qkv: ar.alloc(GdnStore::BYTES[1]).unwrap().addr,
            ba: ar.alloc(GdnStore::BYTES[2]).unwrap().addr,
        };
        let store0 = [
            bytes(&rng.vec((GdnStore::BYTES[0] / 4) as usize)),
            bytes(&rng.vec((GdnStore::BYTES[1] / 4) as usize)),
            bytes(&rng.vec((GdnStore::BYTES[2] / 4) as usize)),
        ];
        // scratch sized for MAXC columns back to back
        let s = GdnScratch {
            qkvz: ar.alloc(GdnScratch::BYTES[0] * MAXC as u64).unwrap().addr,
            ba: ar.alloc(GdnScratch::BYTES[1] * MAXC as u64).unwrap().addr,
            qkv: ar.alloc(GdnScratch::BYTES[2] * MAXC as u64).unwrap().addr,
            o: ar.alloc(GdnScratch::BYTES[3] * MAXC as u64).unwrap().addr,
            y: ar.alloc(GdnScratch::BYTES[4] * MAXC as u64).unwrap().addr,
        };
        let x = ar.alloc(2048 * 4 * MAXC as u64).unwrap().addr;
        let (xid, xd1, xalt, xd2) = (rng.vec(2048), rng.vec(2048), rng.vec(2048), rng.vec(2048));
        let out = ar.alloc(2048 * 4 * MAXC as u64).unwrap().addr;
        let step = ar.alloc(256).unwrap().addr;

        // PLE: the 9-step conv history, the store, the residual and the embeddings
        let ple_win = ar.alloc(WIN_BYTES).unwrap().addr;
        let ple_win0 = bytes(&rng.vec((WIN_BYTES / 4) as usize));
        let ple_store = ar.alloc(STORE_BYTES).unwrap().addr;
        let res0 = rng.vec(8192);
        let ple_res = ar.alloc(8192 * 4 * MAXC as u64).unwrap().addr;
        let e = ar.alloc(2048 * 4 * MAXC as u64).unwrap().addr;
        let (eid, ed1, ealt, ed2) = (rng.vec(2048), rng.vec(2048), rng.vec(2048), rng.vec(2048));
        let ps = PleScratch {
            key: ar.alloc(PleScratch::BYTES[0] * MAXC as u64).unwrap().addr,
            value: ar.alloc(PleScratch::BYTES[1] * MAXC as u64).unwrap().addr,
        };

        let mut st = Staging::new(&g, 8 << 20).unwrap();
        let off = |a: u64| a - ar.buffer.addr;
        st.upload(&g, &ar.buffer, off(state), &state0).unwrap();
        for (addr, b) in [
            (store.raw, &store0[0]),
            (store.qkv, &store0[1]),
            (store.ba, &store0[2]),
        ] {
            st.upload(&g, &ar.buffer, off(addr), b).unwrap();
        }
        st.upload(&g, &ar.buffer, off(ple_win), &ple_win0).unwrap();
        st.upload(
            &g,
            &ar.buffer,
            off(ple_res),
            &bytes(&res0.repeat(MAXC as usize)),
        )
        .unwrap();
        st.flush(&g).unwrap();
        st.destroy(&g);

        Lab {
            g,
            _dw: dw,
            eps,
            gdn,
            ple,
            mv,
            gw,
            pw,
            ar,
            state,
            state0,
            store,
            store0,
            s,
            x,
            xid,
            xd1,
            xalt,
            xd2,
            out,
            step,
            ple_win,
            ple_win0,
            ple_store,
            ple_res,
            res0,
            e,
            eid,
            ealt,
            ed1,
            ed2,
            ps,
        }
    }

    fn off(&self, a: u64) -> u64 {
        a - self.ar.buffer.addr
    }

    /// Restore the committed state, the GDN store and the PLE history to their starting values.
    fn reset(&self) {
        let mut st = Staging::new(&self.g, 8 << 20).unwrap();
        st.upload(&self.g, &self.ar.buffer, self.off(self.state), &self.state0)
            .unwrap();
        for (addr, b) in [
            (self.store.raw, &self.store0[0]),
            (self.store.qkv, &self.store0[1]),
            (self.store.ba, &self.store0[2]),
        ] {
            st.upload(&self.g, &self.ar.buffer, self.off(addr), b)
                .unwrap();
        }
        st.upload(
            &self.g,
            &self.ar.buffer,
            self.off(self.ple_win),
            &self.ple_win0,
        )
        .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
    }

    /// Write the step buffer's header words (u32 indices 2, 3, 8..12, 13).
    fn step_words(&self, commit: u32, mode: u32, path: [u32; 4], tree: bool) {
        let mut w = [0u32; 18];
        w[2] = commit;
        w[3] = mode;
        w[8..12].copy_from_slice(&path);
        w[13] = tree as u32;
        let mut st = Staging::new(&self.g, 1024).unwrap();
        st.upload(&self.g, &self.ar.buffer, self.off(self.step), &words(&w))
            .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
    }

    fn read(&self, a: u64, n: usize) -> Vec<f32> {
        let mut b = vec![0u8; n * 4];
        self.g
            .download(&self.ar.buffer, self.off(a), &mut b)
            .unwrap();
        f32s(&b)
    }

    /// Run one GDN layer window over `xs` (the per-column layer inputs) and return the conv output
    /// (`qkv`), the delta-rule output (`o`) and the layer output (`out`), each `[cols][width]`.
    fn gdn_window(&self, xs: &[&[f32]], tree: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let cols = xs.len() as u32;
        self.reset();
        self.step_words(0, 0, [0; 4], tree);
        let mut xb = Vec::new();
        for x in xs {
            xb.extend_from_slice(x);
        }
        let mut st = Staging::new(&self.g, 1 << 20).unwrap();
        st.upload(&self.g, &self.ar.buffer, self.off(self.x), &bytes(&xb))
            .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
        let mut r = self.g.record(false).unwrap();
        self.gdn.record_window(
            &mut r,
            &self.mv,
            &self.gw,
            &self.s,
            self.eps,
            self.state,
            &self.store,
            self.step,
            self.x,
            self.out,
            cols,
        );
        r.barrier_host();
        self.g.run(&r.finish().unwrap()).unwrap();
        (
            self.read(self.s.qkv, (8192 * cols) as usize),
            self.read(self.s.o, (4096 * cols) as usize),
            self.read(self.out, (2048 * cols) as usize),
        )
    }

    /// Run one PLE injection window over `es` and return the residual after the injection, `[cols][8192]`.
    fn ple_window(&self, es: &[&[f32]], tree: bool) -> Vec<f32> {
        let cols = es.len() as u32;
        self.reset();
        self.step_words(0, 0, [0; 4], tree);
        let mut eb = Vec::new();
        for e in es {
            eb.extend_from_slice(e);
        }
        let mut st = Staging::new(&self.g, 1 << 20).unwrap();
        st.upload(&self.g, &self.ar.buffer, self.off(self.e), &bytes(&eb))
            .unwrap();
        st.upload(
            &self.g,
            &self.ar.buffer,
            self.off(self.ple_res),
            &bytes(&self.res0.repeat(cols as usize)),
        )
        .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
        let mut r = self.g.record(false).unwrap();
        self.ple.record_ple_window(
            &mut r,
            &self.mv,
            &self.pw,
            &self.ps,
            self.eps,
            self.step,
            self.e,
            self.ple_win,
            self.ple_store,
            self.ple_res,
            cols,
        );
        r.barrier_host();
        self.g.run(&r.finish().unwrap()).unwrap();
        self.read(self.ple_res, (8192 * cols) as usize)
    }

    /// Run only the lazy commit (`record_commit`, cols = 0) with the given step words.
    fn gdn_commit(&self, commit: u32, mode: u32, path: [u32; 4]) {
        self.step_words(commit, mode, path, false);
        let mut r = self.g.record(false).unwrap();
        self.gdn.record_commit(
            &mut r,
            &self.gw,
            &self.s,
            self.eps,
            self.state,
            &self.store,
            self.step,
        );
        r.barrier_host();
        self.g.run(&r.finish().unwrap()).unwrap();
    }

    /// Overwrite one store slot (the previous window's per-column rows: conv output, beta/alpha and
    /// raw conv input) with the given rows — the chain-commit equivalence test feeds it column 2's
    /// rows into slot 1.
    fn store_slot(&self, slot: usize, qkv: &[f32], ba: &[f32], raw: &[f32]) {
        assert_eq!(qkv.len(), 8192);
        assert_eq!(ba.len(), 64);
        assert_eq!(raw.len(), 8192);
        let mut st = Staging::new(&self.g, 1 << 18).unwrap();
        let off = |a: u64| self.off(a);
        st.upload(
            &self.g,
            &self.ar.buffer,
            off(self.store.qkv + (slot * 8192 * 4) as u64),
            &bytes(qkv),
        )
        .unwrap();
        st.upload(
            &self.g,
            &self.ar.buffer,
            off(self.store.ba + (slot * 64 * 4) as u64),
            &bytes(ba),
        )
        .unwrap();
        st.upload(
            &self.g,
            &self.ar.buffer,
            off(self.store.raw + (slot * 8192 * 4) as u64),
            &bytes(raw),
        )
        .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
    }

    /// Restore only the committed state block (the store keeps its contents).
    fn reset_state(&self) {
        let mut st = Staging::new(&self.g, 8 << 20).unwrap();
        st.upload(&self.g, &self.ar.buffer, self.off(self.state), &self.state0)
            .unwrap();
        st.flush(&self.g).unwrap();
        st.destroy(&self.g);
    }
}

/// The tree window `[id, d1, d1', d2]` against plain decoding along each branch. Column 0 (id) is its
/// own branch; column 1 (d1) and column 2 (the alt `d1'`) each sit behind `id` alone; column 3 (`d2`)
/// sits behind `id, d1`. The chain runs reproduce exactly those branches.
#[test]
#[ignore = "needs the GPU"]
fn tree_gdn_vs_chain() {
    let lab = Lab::new();
    let (id, d1, alt, d2) = (&lab.xid[..], &lab.xd1[..], &lab.xalt[..], &lab.xd2[..]);

    // the tree window
    let (tq, to, tout) = lab.gdn_window(&[id, d1, alt, d2], true);
    // plain chains along each branch, from the same committed state
    let (cq0, co0, cout0) = lab.gdn_window(&[id], false);
    let (cq1, co1, cout1) = lab.gdn_window(&[id, d1], false);
    let (cq2, co2, cout2) = lab.gdn_window(&[id, alt], false);
    let (cq3, co3, cout3) = lab.gdn_window(&[id, d1, d2], false);

    // tree column vs the chain run of its branch. The chain buffer does not share the tree's column
    // numbering: the alt's branch is [id, alt] (its last column is 1), d2's is [id, d1, d2] (2).
    for (name, tree, chain, tci, cci, width) in [
        ("conv qkv", &tq, &cq0, 0, 0, 8192),
        ("conv qkv", &tq, &cq1, 1, 1, 8192),
        ("conv qkv", &tq, &cq2, 2, 1, 8192),
        ("conv qkv", &tq, &cq3, 3, 2, 8192),
        ("delta o", &to, &co0, 0, 0, 4096),
        ("delta o", &to, &co1, 1, 1, 4096),
        ("delta o", &to, &co2, 2, 1, 4096),
        ("delta o", &to, &co3, 3, 2, 4096),
        ("out", &tout, &cout0, 0, 0, 2048),
        ("out", &tout, &cout1, 1, 1, 2048),
        ("out", &tout, &cout2, 2, 1, 2048),
        ("out", &tout, &cout3, 3, 2, 2048),
    ] {
        let (t, cs) = (col(tree, tci, width), col(chain, cci, width));
        assert_eq!(
            t.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            cs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{name} tree column {tci} differs from the chain's column {cci} along its branch"
        );
    }
    // and the chain's own columns are unchanged by the tree code (the flag-off path)
    assert_eq!(
        col(&cq1, 0, 8192)
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        col(&tq, 0, 8192)
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
}

/// The PLE injection's tree window against plain decoding along each branch.
#[test]
#[ignore = "needs the GPU"]
fn tree_ple_vs_chain() {
    let lab = Lab::new();
    let (id, d1, alt, d2) = (&lab.eid[..], &lab.ed1[..], &lab.ealt[..], &lab.ed2[..]);

    let t = lab.ple_window(&[id, d1, alt, d2], true);
    let c0 = lab.ple_window(&[id], false);
    let c1 = lab.ple_window(&[id, d1], false);
    let c2 = lab.ple_window(&[id, alt], false);
    let c3 = lab.ple_window(&[id, d1, d2], false);

    // as above: the alt's chain [id, alt] ends at column 1, d2's [id, d1, d2] at column 2
    for (tci, cci, chain) in [(0, 0, &c0), (1, 1, &c1), (2, 1, &c2), (3, 2, &c3)] {
        let (t, cs) = (col(&t, tci, 8192), col(chain, cci, 8192));
        assert_eq!(
            t.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            cs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "PLE residual tree column {tci} differs from the chain's column {cci} along its branch"
        );
    }
}

/// The lazy commit's path walk: a tree window's commit `[0, 2]` (the conversion — `id` and the alt,
/// skipping `d1`) must equal a chain commit of the same two columns. The chain path reads store slots
/// `0..n`; to feed it the same columns, slot 1 is overwritten with column 2's rows. The whole state
/// block is compared (the delta state and the conv window the commit also rewrites).
#[test]
#[ignore = "needs the GPU"]
fn tree_commit_path_vs_chain() {
    let lab = Lab::new();
    let mut rng = Rng(0xc0ffee);
    // four distinct rows per buffer: the conv outputs, the beta/alpha logits, the raw conv inputs
    let qkv: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(8192)).collect();
    let ba: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(64)).collect();
    let raw: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(8192)).collect();
    let block = (GdnState::S_FLOATS + GdnState::WIN_FLOATS) as usize;

    // the tree commit: mode 1, path [0, 2] — rows 0 and 2 join the sequence (id and the alt)
    lab.reset();
    for i in 0..4 {
        lab.store_slot(i, &qkv[i], &ba[i], &raw[i]);
    }
    lab.gdn_commit(2, 1, [0, 2, 0, 0]);
    let state_tree = lab.read(lab.state, block);

    // the chain commit of the same columns: slot 1 carries row 2's rows, so prefix 0..2 is rows 0, 2
    lab.reset_state();
    lab.store_slot(1, &qkv[2], &ba[2], &raw[2]);
    lab.gdn_commit(2, 0, [0; 4]);
    let state_chain = lab.read(lab.state, block);

    assert_eq!(
        state_tree.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        state_chain.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "the tree commit path [0, 2] differs from the chain commit of the same columns"
    );
}
