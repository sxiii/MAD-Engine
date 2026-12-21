//! Layout of the per-step scratch.

use super::*;

/// The scratch sizes of one path: what [`Scratch::layout`] and [`Decoder::step_scratch`] allocate,
/// in one place so the resident decoder, the verify window and the budget estimate agree
/// (TODO AR2: the `qwen35` dense path widens `mixed` / `out` to 5120 and adds the FFN scratch).
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizes {
    /// [`GdnScratch`] field bytes for the path's GDN geometry.
    pub gdn: [u64; 5],
    /// [`AttnScratch`] field bytes (the tree-stash entry already scaled per attention layer).
    pub ab: [u64; 12],
    /// Bytes of `mixed` and `out`: 2048 · 4, or 5120 · 4 on the dense path.
    pub d: u64,
    /// The dense FFN's gate / up / SwiGLU scratch; zeros where a MoE runs instead.
    pub ffn: [u64; 3],
}

impl Sizes {
    /// The sizes of the path: `dense` = the `qwen35moe` / `qwen35` dense-attention families (the
    /// partials cover the whole context), `q35d` = the `qwen35` dense 27B (TODO AR2) at `n_layer`
    /// trunk layers.
    pub(super) fn of(dense: bool, q35d: bool, ctx: u32, n_layer: usize) -> Sizes {
        let mut ab = if q35d {
            AttnScratch::bytes_q35d(ctx)
        } else {
            attn_scratch_bytes(ctx, n_layer, false)
        };
        if dense {
            // dense attention: the partials cover the whole context in ≤ 256 chunks
            ab[9] = crate::dense::part_bytes_n(ctx, if q35d { 24 } else { 16 });
        }
        Sizes {
            gdn: if q35d {
                crate::gdn::GdnGeom::Q35D.scratch
            } else {
                GdnScratch::BYTES
            },
            ab,
            d: if q35d { 5120 * 4 } else { 2048 * 4 },
            ffn: if q35d { [17_408 * 4; 3] } else { [0; 3] },
        }
    }
}

impl Scratch {
    /// Allocates the scratch of a step over `cols` columns (every buffer `cols` times its size, the
    /// columns back to back) through `a`. The MTP buffers are left at 0.
    pub(super) fn alloc(
        sz: &Sizes,
        cols: u64,
        a: &mut dyn FnMut(u64) -> Result<u64>,
    ) -> Result<Scratch> {
        let mut a = |n: u64| a(cols * n);
        Self::layout(sz, false, &mut a).map(|(s, _)| s)
    }

    /// Keep the exact arena order. Only the resident decoder inserts the
    /// PLE window and MTP buffers between the candidates and HC scratch.
    pub(super) fn layout(
        sz: &Sizes,
        resident: bool,
        a: &mut impl FnMut(u64) -> Result<u64>,
    ) -> Result<(Self, u64)> {
        let hb = HcFusedScratch::BYTES;
        let hcf = HcFusedScratch {
            part: a(hb[0])?,
            counter: a(hb[1])?,
            fin: a(hb[2])?,
        };
        let gb = sz.gdn;
        let gdn = GdnScratch {
            qkvz: a(gb[0])?,
            ba: a(gb[1])?,
            qkv: a(gb[2])?,
            o: a(gb[3])?,
            y: a(gb[4])?,
        };
        let ab = sz.ab;
        let attn = AttnScratch {
            qf: a(ab[0])?,
            kf: a(ab[1])?,
            vf: a(ab[2])?,
            ikf: a(ab[3])?,
            iqf: a(ab[4])?,
            q: a(ab[5])?,
            iq: a(ab[6])?,
            score: a(ab[7])?,
            sel: a(ab[8])?,
            part: a(ab[9])?,
            o: a(ab[10])?,
            // TODO R3: the tree's scratch slot (one copy per window; only column 2 uses it).
            tkv: a(ab[11])?,
        };
        let mb = MoeScratch::BYTES;
        let moe = MoeScratch {
            logits: a(mb[0])?,
            ids: a(mb[1])?,
            wts: a(mb[2])?,
            g: a(mb[3])?,
            u: a(mb[4])?,
            h: a(mb[5])?,
            ys: a(mb[6])?,
            sg: a(mb[7])?,
            su: a(mb[8])?,
            sh: a(mb[9])?,
            sy: a(mb[10])?,
            sgate: a(mb[11])?,
        };
        // the dense FFN scratch (TODO AR2): zeros where a MoE runs instead
        let ffn = if sz.ffn[0] != 0 {
            [a(sz.ffn[0])?, a(sz.ffn[1])?, a(sz.ffn[2])?]
        } else {
            [0; 3]
        };
        let mut window = 0;
        let s = Scratch {
            hcf,
            gdn,
            attn,
            moe,
            ffn,
            res: [a(8192 * 4)?, a(8192 * 4)?],
            mixed: a(sz.d)?,
            inj: [a(16)?, a(16)?],
            out: a(sz.d)?,
            ple: PleScratch {
                key: a(PleScratch::BYTES[0])?,
                value: a(PleScratch::BYTES[1])?,
            },
            logits: a(N_VOCAB as u64 * 4)?,
            cand: a(cand_bytes(N_VOCAB))?,
            m_res: if resident {
                window = a(WIN_BYTES)?;
                [a(8192 * 4)?, a(8192 * 4)?]
            } else {
                [0, 0]
            },
            m_cat: if resident { a(4 * 4096 * 4)? } else { 0 },
            hc: HcScratch {
                xn: a(HcScratch::BYTES[0])?,
                li: a(HcScratch::BYTES[1])?,
                lo: a(HcScratch::BYTES[2])?,
                g: a(HcScratch::BYTES[3])?,
            },
        };
        Ok((s, window))
    }
}

/// [`AttnScratch::bytes`] with the tree-stash entry scaled to one
/// [`crate::attn::TKV_LAYER_BYTES`] region PER attention layer (r3: every layer's column 2
/// stashes into its own region, so the bases run up to `n_attn * TKV_LAYER_BYTES`). Every layout
/// — the resident decoder, the verify window (`Scratch::alloc`) and the `text_buffers` budget —
/// must use this, or the window arena's tkv entry is too small and the outer layers' stashes
/// spill into the next buffers (their fix-up then reads garbage: NaN).
pub(super) fn attn_scratch_bytes(ctx: u32, n_layer: usize, q35d: bool) -> [u64; 12] {
    let mut ab = if q35d {
        AttnScratch::bytes_q35d(ctx)
    } else {
        AttnScratch::bytes(ctx)
    };
    let n_attn = (0..n_layer).filter(|&i| super::is_attn(i)).count();
    ab[11] = n_attn as u64 * crate::attn::TKV_LAYER_BYTES;
    ab
}

#[test]
fn arena_order() {
    let sz = Sizes::of(false, false, 4096, N_LAYER);
    let mut sizes = vec![];
    let (s, win) = Scratch::layout(&sz, true, &mut |n| {
        sizes.push(n);
        Ok(sizes.len() as u64)
    })
    .unwrap();
    assert_eq!(win, s.cand + 1);
    assert_eq!(s.m_res, [win + 1, win + 2]);
    assert_eq!((s.m_cat, s.hc.xn), (win + 3, win + 4));
    assert_eq!(
        &sizes[win as usize - 1..win as usize + 3],
        &[WIN_BYTES, 32768, 32768, 65536]
    );
    sizes.drain(win as usize - 1..win as usize + 3);
    let mut columns = vec![];
    let tmp = Scratch::alloc(&sz, 2, &mut |n| {
        columns.push(n);
        Ok(columns.len() as u64)
    })
    .unwrap();
    assert_eq!(tmp.m_res, [0; 2]);
    assert_eq!(tmp.m_cat, 0);
    assert_eq!(columns, sizes.iter().map(|n| 2 * n).collect::<Vec<_>>());
}

/// The per-step scratch addresses of the resident decoder (one copy per column set).
#[derive(Clone, Copy)]
pub(super) struct Scratch {
    pub(super) hcf: HcFusedScratch,
    pub(super) gdn: GdnScratch,
    pub(super) attn: AttnScratch,
    pub(super) moe: MoeScratch,
    /// f32[17408] × 3: the dense FFN's gate, up and SwiGLU outputs (TODO AR2); zeros on the
    /// paths that run a MoE.
    pub(super) ffn: [u64; 3],
    /// f32[8192] × 2: the residual alternates between the two at every mixer.
    pub(super) res: [u64; 2],
    pub(super) mixed: u64,
    /// f32[4] × 2: inject logits, alternating per mixer.
    pub(super) inj: [u64; 2],
    pub(super) out: u64,
    pub(super) ple: PleScratch,
    pub(super) logits: u64,
    pub(super) cand: u64,
    /// MTP: f32[8192] × 2 residual, f32[4 × 4096] eh_proj input
    pub(super) m_res: [u64; 2],
    pub(super) m_cat: u64,
    /// Scratch of the unfused mixer (`HC_PLAIN=1`, TODO K8).
    pub(super) hc: HcScratch,
}
