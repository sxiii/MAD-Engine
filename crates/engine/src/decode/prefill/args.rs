//! Push-constant structs of the prefill dispatches (moved out of `prefill.rs` to keep it under
//! the file-length limit; TODO AR2). One `#[repr(C)]` struct per kernel, matching the kernel's
//! `push_constant` block field for field; the child modules pick them up through `use super::*`.

use super::*;

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub(super) struct $name { $(pub(super) $f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(PreArgs {
    res: u64,
    outv: u64,
    inj: u64,
    gamma: u64,
    res_out: u64,
    xn: u64,
    scale: u64,
    xn32: u64,
    xn_lo: u64,
    eps: f32,
    pad: u32
});
args!(MidArgs {
    li: u64,
    lo: u64,
    inj: u64,
    lo32: u64,
    lo_lo: u64,
    stride: u32,
    nseg: u32,
    seg: u32,
    pad: u32
});
args!(PostArgs {
    res: u64,
    scale: u64,
    gamma: u64,
    g: u64,
    mixed: u64,
    mixed16: u64,
    mixed_lo: u64
});
args!(UpMixArgs {
    a: u64,
    b: u64,
    res: u64,
    scale: u64,
    gamma: u64,
    mixed: u64,
    mixed16: u64,
    n: u32,
    n_pad: u32
});
args!(ExpGuArgs {
    wg: u64,
    wu: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    h: u64,
    row_bytes: u32,
    k: u32,
    rows: u32,
    pad: u32
});
args!(CombArgs {
    res: u64,
    outv: u64,
    inj: u64
});
args!(ConvArgs {
    qkv: u64,
    w: u64,
    win: u64,
    outv: u64,
    eps: f32,
    stride: u32
});
args!(DeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32
});
#[cfg(feature = "kernel-tuning")]
args!(PrepDeltaArgs {
    s: u64,
    qkv: u64,
    ba: u64,
    dt_bias: u64,
    a: u64,
    o: u64,
    scr: u64,
    n: u32,
    ba_stride: u32,
    n_all: u32,
    pad: u32,
});
args!(PleMixArgs {
    key: u64,
    value: u64,
    res: u64,
    nk: u64,
    nq: u64,
    nc: u64,
    vs: u64,
    xs: u64,
    eps: f32,
    pad: u32
});
args!(PleConvArgs {
    xs: u64,
    vs: u64,
    cw: u64,
    res: u64
});
args!(SortArgs {
    ids: u64,
    pair_of_slot: u64,
    slot_of_pair: u64,
    items: u64,
    slots: u32,
    max_pairs: u32,
    max_items: u32,
    pad: u32
});
args!(GatherArgs {
    x: u64,
    slot_of_pair: u64,
    dst: u64,
    lo: u64,
    stride: u32,
    pairs: u32,
    kg: u32,
    pad: u32
});
args!(ExpArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64
});
args!(ExpIArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64,
    s: u64
});
args!(DqIArgs {
    w: u64,
    dst: u64,
    par: u64,
    row_bytes: u32,
    rows: u32,
    rows_pad: u32,
    kg: u32,
    r: u32,
    pad: u32
});
args!(MulIArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    par: u64,
    b_lo: u64,
    s: u64
});
args!(SubsumArgs {
    x: u64,
    dst: u64,
    stride: u32,
    pairs: u32,
    nb: u32,
    pad: u32
});
args!(MtpInArgs {
    tok: u64,
    emb: u64,
    enorm: u64,
    hnorm: u64,
    h: u64,
    cat: u64,
    eps: f32,
    pad: u32,
    first_h: u64,
    cat_lo: u64,
    // MAD-FWSP: embedding row config + token bound (fault guard in pf_mtp_in.comp)
    row_bytes: u32,
    emb_bits: u32,
    rows: u32
});
