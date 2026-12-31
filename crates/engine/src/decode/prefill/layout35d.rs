//! Where the pieces of a chunk live on the `qwen35` dense path (AREX-2, TODO AR2): the plain-residual
//! graph of `qwen35moe` at its own geometry — 5120 live columns of the 8192-wide residual, GDN
//! scratch at 10240 / 6144 / 48, a dense SwiGLU FFN at 17408 in place of the MoE, attention at
//! 24 / 4 heads × 256. The families share one region like on the other paths (only one layer's
//! mixer or FFN is alive at a time); the decoded-weight scratch is row-split (`prod35d.rs`), so a
//! chunk of rows at K 17408 sizes it.

use super::*;

/// Rows of the row-split decode at K 17408: the weight scratch holds `w35` bytes, and a product of
/// K `k` decodes `w35 / (2 · k · parts)` rows at a time (a multiple of 64, at least 64).
pub(super) const W35_ROWS: u32 = 2048;

/// Bytes of the decoded-weight scratch: the row-split capacity at K 17408 in this GEMM's form.
pub(super) fn w35(split: bool) -> u64 {
    gemm::w_bytes(W35_ROWS, 17_408) * if split { 2 } else { 1 }
}

/// Scratch of one GDN layer: the fused projections `qkv | z` per token, `beta | alpha` in a
/// 128-float slot, the conv output, and the delta / gated-norm pair (the norm updates `o` in
/// place; its f16 tiles stand over the conv output the delta rule has consumed).
pub(super) struct Gdn35dS {
    pub qkvz: u64,
    pub ba: u64,
    pub qkv: u64,
    pub o: u64,
    pub y: u64,
    pub y16: u64,
    pub y16_lo: u64,
}
pub(super) fn gdn35d_s(base: u64, t: u64) -> (Gdn35dS, u64) {
    let mut b = Bump(base);
    let qkvz = b.take(t * 16_384 * 4);
    let ba = b.take(t * 128 * 4);
    let qkv = b.take(t * 10_240 * 4);
    let o = b.take(t * 6144 * 4);
    // the gated norm's f16 tiles fit the conv output's storage (the same check as `gdn_s`)
    assert!(
        2 * gemm::x_bytes(t as u32, 6144) <= qkv_bytes(t),
        "the GDN output's f16 tiles do not fit the projections' storage at {t} tokens"
    );
    let s = Gdn35dS {
        qkvz,
        ba,
        qkv,
        o,
        y: o,
        y16: qkv,
        y16_lo: qkv + gemm::x_bytes(t as u32, 6144),
    };
    (s, b.0 - base)
}
fn qkv_bytes(t: u64) -> u64 {
    t * 10_240 * 4
}

/// Scratch of one attention layer: the fused `q | gate` projections, the K / V projections (the
/// output `o` stands over them once prep has consumed them), the roped queries and the round's
/// partials — 24 heads at up to [`crate::dense::N_CHUNKS_PF`] chunks per column.
pub(super) struct Attn35dS {
    pub qf: u64,
    pub kf: u64,
    pub vf: u64,
    pub q: u64,
    pub part: u64,
    pub o: u64,
    pub o16: u64,
    pub o16_lo: u64,
}
pub(super) fn attn35d_s(base: u64, t: u64) -> (Attn35dS, u64) {
    let mut b = Bump(base);
    let qf = b.take(t * 12_288 * 4);
    // the K / V projections and the output share one region: prep consumes kf / vf before any
    // round writes o, and o needs exactly their two slots
    let kv = b.take(t * 6144 * 4);
    let kf = kv;
    let vf = kv + t * 1024 * 4;
    let q = b.take(t * 6144 * 4);
    let part = b.take(att_round() as u64 * 24 * crate::dense::N_CHUNKS_PF as u64 * 258 * 4);
    assert!(
        2 * gemm::x_bytes(t as u32, 6144) <= qf_bytes(t),
        "the attention output's f16 tiles do not fit the queries' storage at {t} tokens"
    );
    let s = Attn35dS {
        qf,
        kf,
        vf,
        q,
        part,
        o: kv,
        o16: qf,
        o16_lo: qf + gemm::x_bytes(t as u32, 6144),
    };
    (s, b.0 - base)
}
fn qf_bytes(t: u64) -> u64 {
    t * 12_288 * 4
}

/// Scratch of one dense FFN: `gate` (the SwiGLU updates it in place, so it stands as `h` too) and
/// `up` (dead once SwiGLU has run; the packed input tiles of the down product stand over it).
pub(super) struct Ffn35dS {
    pub g: u64,
    pub u: u64,
    pub h: u64,
    pub h16: u64,
    pub h16_lo: u64,
}
pub(super) fn ffn35d_s(base: u64, t: u64) -> (Ffn35dS, u64) {
    let mut b = Bump(base);
    let g = b.take(t * 17_408 * 4);
    let u = b.take(t * 17_408 * 4);
    assert!(
        2 * gemm::x_bytes(t as u32, 17_408) <= u_bytes(t),
        "the FFN's packed input tiles do not fit the up storage at {t} tokens"
    );
    let s = Ffn35dS {
        h16: u,
        h16_lo: u + gemm::x_bytes(t as u32, 17_408),
        g,
        u,
        h: g,
    };
    (s, b.0 - base)
}
fn u_bytes(t: u64) -> u64 {
    t * 17_408 * 4
}

impl Prefill {
    /// Offsets of the `qwen35` dense plan for chunks of up to `t` tokens: the residual, the
    /// mixed / output activations with their f16 tiles, the row-split weight scratch and the
    /// family region. The hyper-connection, PLE, MTP and MoE pieces of [`Addrs`] stay zero —
    /// nothing on this path reads them.
    pub(super) fn plan35d(ctx: u32, t: u32) -> (Addrs, PrefillPlan) {
        let tk = t;
        let t = t as u64;
        let split = prefill_format() != PrefillFormat::F16;
        let _ = ctx; // the partials are bounded by the chunk-count constant, not the context
        let families = vec![
            ("GDN", gdn35d_s(0, t).1),
            ("attention", attn35d_s(0, t).1),
            ("FFN", ffn35d_s(0, t).1),
        ];
        let fam_bytes = families.iter().map(|f| f.1).max().unwrap();
        let mut regions = Vec::new();
        let mut b = Bump(0);
        let mut take = |name: &'static str, n: u64| {
            let a = b.take(n);
            regions.push((name, n.next_multiple_of(256)));
            a
        };
        // the norm writes `mixed` (f32), the pack its f16 tiles beside it and the mixers the
        // `out` the residual add reads
        let mixed_f32 = t * 5120 * 4;
        let mixed_tiles = gemm::x_bytes(tk, 5120);
        let mixed = take("mixed | output", mixed_f32 + 2 * mixed_tiles + t * 5120 * 4);
        let res = take("residual", t * 8192 * 4);
        let wbig = take("decoded weights", w35(split));
        let fam = take("family region", fam_bytes);
        let a = Addrs {
            res,
            mixed,
            mixed16: mixed + mixed_f32,
            mixed16_lo: mixed + mixed_f32 + mixed_tiles,
            out: mixed + mixed_f32 + 2 * mixed_tiles,
            wbig,
            fam,
            fam_bytes,
            ..ZERO_ADDRS
        };
        debug_assert_eq!(regions.iter().map(|r| r.1).sum::<u64>(), b.0);
        (
            a,
            PrefillPlan {
                tokens: tk,
                regions,
                families,
            },
        )
    }
}

/// The [`Addrs`] fields the `qwen35` dense path never touches.
const ZERO_ADDRS: Addrs = Addrs {
    res: 0,
    xn16: 0,
    scale: 0,
    li: 0,
    lo16: 0,
    g: 0,
    mixed: 0,
    mixed16: 0,
    inj: [0; 2],
    out: 0,
    wd: 0,
    wu: 0,
    wbig: 0,
    fam: 0,
    fam_bytes: 0,
    xn32: 0,
    lo32: 0,
    xn16_lo: 0,
    lo16_lo: 0,
    mixed16_lo: 0,
    hc: 0,
    dsum: 0,
    directory: None,
    stage: None,
    step: 0,
    rounds: 0,
    ple: 0,
    wide: batch::Wide::ZERO,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan is pure arithmetic (as [`crate::decode::prefill::layout`]'s): the family region
    /// holds every family, and the f16 tiles of every packed operand fit the storage they are
    /// written over — the asserts live in the three `*_35d_s`, so planning runs them.
    #[test]
    fn plans35d_for_every_chunk() {
        let mut prev = 0;
        for &t in &[64u32, 128, 256, 512, 1024, 2048] {
            let (_, plan) = Prefill::plan35d(131072, t);
            let bytes = plan.bytes();
            assert!(bytes > 0 && bytes % 256 == 0, "{t}: {bytes}");
            assert!(
                bytes >= prev,
                "{t} tokens need less than the {prev} B chunk before it"
            );
            assert!(bytes < 900 << 20, "{t} tokens plan {bytes} B");
            prev = bytes;
        }
    }
}
