//! Mat-vec `y = W x` for every weight type of the model, f32 activations (TODO 4.5).
//!
//! Kernels: `kernels/mv_{f32,bf16,q8_0,q4_k,q5_k,q6_k,iq4_xs}.comp` on the skeleton
//! `kernels/inc/matvec.glsl`. Weights are read in the file's native blocks and decoded in
//! registers. A row is split into fixed "units" (4–64 weights depending on the type); `LPR`
//! lanes of a wave32 share one row, so short rows (K = 256 / 512) still fill the wave.
//! Some shapes run on rows-walking kernels instead (`matvec/rows.rs`): a lane owns 32 columns of K,
//! keeps its activations in registers and walks down the rows (`mvr_*`: routed experts, `mvd_*`: dense
//! with window columns).

use gguf::{GgmlType, Model, TensorInfo};
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};
use rayon::prelude::*;

mod reference;
mod replica;
#[cfg(feature = "moe-trace")]
mod trace;
pub use reference::reference;
mod rows;
pub use rows::{DenseRows, Rule, Shapes, dense_rows_kernel, mvr_ahead, parse_rules};

/// Push-constant block of `matvec.glsl` (72 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MvArgs {
    /// Device address of row 0.
    pub w: u64,
    /// f32[K], 16-byte aligned.
    pub x: u64,
    /// f32[rows].
    pub y: u64,
    pub row_bytes: u32,
    pub units: u32,
    pub rows: u32,
    /// Slots per input step (slot b reads `x + (b / x_div) · x_stride`); 0 means 1.
    pub x_div: u32,
    /// u32[slots] matrix (expert) ids, or 0: slot b uses matrix b.
    pub ids: u64,
    /// Bytes between matrices.
    pub w_stride: u64,
    /// Floats between slot inputs (0 = all slots share `x`).
    pub x_stride: u32,
    /// Floats between slot outputs.
    pub y_stride: u32,
    /// Floats between column inputs / outputs (multi-column calls).
    pub x_col: u32,
    pub y_col: u32,
}
unsafe impl Args for MvArgs {}

pub const TYPES: [GgmlType; 8] = [
    GgmlType::F32,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ4_XS,
];

/// Weights per unit for each type (one lane handles one unit at a time).
pub fn unit_weights(ty: GgmlType) -> u64 {
    match ty {
        GgmlType::F32 => 4,
        GgmlType::BF16 => 8,
        GgmlType::Q8_0 => 64,
        // AR3: the teacher MTP sidecar's Q4_0 block is 32 weights
        GgmlType::Q4_0 => 32,
        GgmlType::Q4_K | GgmlType::Q5_K => 64,
        GgmlType::Q6_K | GgmlType::IQ4_XS => 16,
        // MAD-FWSP: 16 весов = один срез кодовых слов; gs выводится шейдером из row_bytes
        GgmlType::AQ2 | GgmlType::AQ4 | GgmlType::AQ8 => 16,
        t => panic!("matvec: type {t} not supported"),
    }
}

/// Lanes per row: one lane per unit up to a full wave. The lanes cluster by xor-shuffles, so the
/// count itself is a power of two; the units per row need not be (the AREX-2 `qwen35` dense shapes
/// give 320 / 96 / 1088): the skeleton's loop stops at `units` and the lanes past it hold zeros.
pub fn lanes_per_row(units: u32) -> u32 {
    assert!(units >= 4, "units per row {units} must be ≥ 4");
    // the largest power of two ≤ `units` (units itself when it is one), capped at a wave
    (1u32 << (31 - units.leading_zeros())).min(32)
}

/// Lanes per row for a call: [`lanes_per_row`], except Q5_K (64-weight units) is capped at 16, which the
/// shape sweep (`--test matvec mv_sweep`) measured fastest (GDN qkvz: 25.2 µs at 16 vs 28.7 µs at 32).
///
/// Q8_0 at 32 lanes gets much slower from the third column of a multi-column call on (`--test matvec
/// mv_cols` with `MV_SWEEP=1`; ssm_out 4 columns: 27.4 µs at 32 lanes, 15.7 at 16; attn_q 47 vs 29;
/// 2 columns 14.6 vs 12.8) while one column costs the same, so the large Q8_0 shapes (K 4096, or ≥ 2048
/// rows) are capped at 16. The rule must not depend on the column count: a window column has to sum in
/// the same order as the plain step (bit-identical results).
pub fn default_lpr(ty: GgmlType, units: u32, rows: u32) -> u32 {
    let l = lanes_per_row(units);
    match ty {
        GgmlType::Q5_K => l.min(16),
        GgmlType::Q8_0 if units >= 64 || rows >= 2048 => l.min(16),
        _ => l,
    }
}
/// Column grid for the skeleton's multi-column calls (`MV_COLZ=1`, the GDN fusion set's piece 1):
/// grid Z selects the column with NCOL = 1 — every workgroup owns one (row block, column) pair, so a
/// small-rows product (the 64-row beta/alpha) fills the card instead of leaving it mostly idle. Each
/// column keeps the single-column pipeline's arithmetic, so the bits do not move. 0 = the NCOL form.
pub fn mv_colz() -> bool {
    static COLZ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *COLZ.get_or_init(|| match std::env::var("MV_COLZ").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(v) => panic!("MV_COLZ = {v}"),
    })
}

/// Small-rows products only (the 64-row beta/alpha and its neighbours): the column grid re-reads the
/// weights once per column, which a large-rows shape (the Q6_K head product, hundreds of MB) cannot
/// afford — the 2026-12-19 measurement showed exactly that regression (+5.7…+12.7 % of the round)
/// before the gate. The switch on, no unrolled form (its grid Z is the step pipeline's), one batched
/// slot and more than one column.
pub(super) const COLZ_MAX_ROWS: u32 = 256;

pub(super) fn col_grid(unroll: bool, slots: u32, cols: u32, rows: u32) -> bool {
    !unroll && slots == 1 && cols > 1 && rows <= COLZ_MAX_ROWS && mv_colz()
}

/// Slot layout of a batched mat-vec ([`MatVec::record_batch`]).
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub slots: u32,
    /// Verification columns with eight unique expert IDs each.
    pub expert_cols: u32,
    /// Device address of u32[slots] matrix ids, or 0.
    pub ids: u64,
    pub w_stride: u64,
    pub x_stride: u32,
    pub y_stride: u32,
    /// Slots that share one input before stepping by `x_stride` (window MoE: 8 experts per token).
    pub x_div: u32,
    /// Columns (1..=4) and their strides in floats.
    pub cols: u32,
    pub x_col: u32,
    pub y_col: u32,
}

impl Batch {
    pub const ONE: Batch = Batch {
        slots: 1,
        expert_cols: 1,
        ids: 0,
        w_stride: 0,
        x_stride: 0,
        y_stride: 0,
        x_div: 1,
        cols: 1,
        x_col: 0,
        y_col: 0,
    };

    /// `cols` columns with inputs `x_col` floats apart and outputs `y_col` floats apart.
    pub fn cols(cols: u32, x_col: u32, y_col: u32) -> Batch {
        Batch {
            cols,
            x_col,
            y_col,
            ..Batch::ONE
        }
    }
}

/// Pipeline variant key: (type, lanes per row, workgroup size, unroll, columns, wave size, virtual lanes
/// per row or 0); the rows-walking kernels put their rows per workgroup in the third place (`mvd_*`: their
/// workgroup size, or 0, in the second; `mvr_*`: their decoder's form in the last).
type Variant = (GgmlType, u32, u32, bool, u32, u32, u32, u32, bool);

pub struct MatVec {
    /// Immutable matrix base → GPU table. Empty outside a replica epoch.
    pub(crate) expert_tables: Vec<(u64, u64)>,
    #[cfg(feature = "moe-trace")]
    pub trace: Option<std::cell::RefCell<Vec<String>>>,
    /// Pipelines, created on first use (7 types × 4 LPR × 2 workgroup sizes × unroll × 4 columns).
    kernels: std::cell::RefCell<Vec<(Variant, Kernel)>>,
    /// Experiments: force this lanes-per-row (4, 8, 16 or 32) for every call.
    pub lpr_override: Option<u32>,
    /// Use the rows-walking kernels (`mvr_*`) for the routed-expert shapes with one column (default).
    /// Off: every call goes through the skeleton, whose columns equal its single-column calls bit for
    /// bit (`mv_cols` tests that property; the two kernel forms sum in different orders).
    pub rows_kernels: bool,
    /// Use the rows-walking kernels with real columns (`mvd_*`) for their dense shapes (default). Their
    /// columns equal their own single-column calls bit for bit (`mv_cols`), so step and window agree;
    /// they sum in another order than the skeleton, which is what runs when this is off.
    pub dense_rows: bool,
    /// Shape knobs of the kernels ([`Shapes::from_env`]; sweeps set them per call).
    pub shapes: Shapes,
}

impl MatVec {
    pub fn new(_gpu: &Gpu) -> Result<MatVec> {
        Ok(MatVec {
            expert_tables: Vec::new(),
            #[cfg(feature = "moe-trace")]
            trace: None,
            kernels: std::cell::RefCell::new(Vec::new()),
            lpr_override: None,
            rows_kernels: true,
            dense_rows: true,
            shapes: Shapes::from_env(),
        })
    }

    fn spirv(ty: GgmlType) -> (&'static str, &'static [u8]) {
        match ty {
            GgmlType::F32 => ("mv_f32", kernels::MV_F32),
            GgmlType::BF16 => ("mv_bf16", kernels::MV_BF16),
            GgmlType::Q8_0 => ("mv_q8_0", kernels::MV_Q8_0),
            GgmlType::Q4_0 => ("mv_q4_0", kernels::MV_Q4_0),
            GgmlType::Q4_K => ("mv_q4_k", kernels::MV_Q4_K),
            GgmlType::Q5_K => ("mv_q5_k", kernels::MV_Q5_K),
            GgmlType::Q6_K => ("mv_q6_k", kernels::MV_Q6_K),
            GgmlType::IQ4_XS => ("mv_iq4_xs", kernels::MV_IQ4_XS),
            // MAD-FWSP: один шейдер на все AQ-типы; bits — spec constant 5
            GgmlType::AQ2 | GgmlType::AQ4 | GgmlType::AQ8 => ("mv_aq", kernels::MV_AQ),
            t => panic!("matvec: type {t} not supported"),
        }
    }

    /// Records `y[0..rows] = W[0..rows, 0..k] · x` where row r of W starts at `w + r * rb`.
    /// `rb` — байты строки из [`gguf::TensorInfo::row_byte_len`] (для AQ отличается от
    /// `ty.row_bytes(k)`: scales/biases живут в той же строке).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        ty: GgmlType,
        w: u64,
        k: u64,
        rb: u64,
        rows: u32,
        x: u64,
        y: u64,
    ) {
        self.record_batch(r, ty, w, k, rb, rows, x, y, &Batch::ONE);
    }

    /// Batched / indexed mat-vec: for each slot b < `bt.slots`, matrix `e = ids[b]` (or b if
    /// `ids == 0`) at `w + e * w_stride`, `y[b * y_stride ..] = W_e · x[b * x_stride ..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_batch(
        &self,
        r: &mut Recorder<'_>,
        ty: GgmlType,
        w: u64,
        k: u64,
        rb: u64,
        rows: u32,
        x: u64,
        y: u64,
        bt: &Batch,
    ) {
        assert_eq!(x % 16, 0, "x must be 16-byte aligned");
        assert_eq!(
            (bt.x_stride * 4) % 16,
            0,
            "slot inputs must be 16-byte aligned"
        );
        // MAD-FWSP: bits шейдера (spec constant 5); 0 — не-AQ тип
        let aqb = match ty {
            GgmlType::AQ2 => 2,
            GgmlType::AQ4 => 4,
            GgmlType::AQ8 => 8,
            _ => 0,
        };
        let units = (k / unit_weights(ty)) as u32;
        assert_eq!(units as u64 * unit_weights(ty), k);
        // the decoder uses up to MAX_COLS (4); wider batches are for measurements (TODO C5)
        assert!((1..=16).contains(&bt.cols), "1..=16 columns");
        // window width: real columns, or 8 routed slots per column; a 4-column window may run its own wave
        // size (`MV_WAVE4`, TODO Z4)
        let width = if bt.ids != 0 { bt.slots / 8 } else { bt.cols };
        let w4 = self.shapes.wave4.filter(|_| width == 4);
        let sh = &Shapes {
            wave: w4.unwrap_or(self.shapes.wave),
            mvd_wave: if w4.is_some() {
                [w4; 2]
            } else {
                self.shapes.mvd_wave
            },
            ..self.shapes
        };
        if let Some(d) = sh.dense_rows_kernel(ty, k, rows).filter(|_| {
            self.dense_rows && bt.cols <= 4 && bt.slots == 1 && bt.ids == 0 && bt.expert_cols == 1
        }) {
            let rpg = d.rpg;
            let key: Variant = (ty, d.wg, rpg, false, bt.cols, d.wave, 0, 0, false);
            let mut ks = self.kernels.borrow_mut();
            let idx = match ks.iter().position(|e| e.0 == key) {
                Some(i) => i,
                None => {
                    let spec = [bt.cols, d.wg];
                    let k = r
                        .gpu()
                        .kernel(d.name, d.spv, d.wave, &spec[..1 + (d.wg != 0) as usize])
                        .expect("mat-vec pipeline");
                    ks.push((key, k));
                    ks.len() - 1
                }
            };
            let args = MvArgs {
                w,
                x,
                y,
                row_bytes: rb as u32,
                units,
                rows,
                x_div: 1,
                ids: 0,
                w_stride: 0,
                x_stride: 0,
                y_stride: 0,
                x_col: bt.x_col,
                y_col: bt.y_col,
            };
            #[cfg(feature = "moe-trace")]
            self.trace_dispatch(ks[idx].1.name, key, k, rows, bt);
            r.dispatch(&ks[idx].1, [rows.div_ceil(rpg), 1, 1], &args);
            return;
        }
        // routed-expert shapes: lanes own a K segment and walk down the rows (kernels/mvr_*.comp)
        if let Some((name, spv, rpg, form)) =
            (sh.rows_kernel(ty, k, rows)).filter(|_| bt.cols == 1 && self.rows_kernels)
        {
            // one 32-lane ballot over the 8 · cols slots (kernels/inc/expert_slots.glsl)
            assert!((1..=4).contains(&bt.expert_cols));
            assert!(bt.expert_cols == 1 || (bt.ids != 0 && bt.slots == 8 * bt.expert_cols));
            // without the dedup every slot is its own 1-column product
            let expert_cols = if sh.dedup { bt.expert_cols } else { 1 };
            let mut args = MvArgs {
                w,
                x,
                y,
                row_bytes: rb as u32,
                units,
                rows,
                x_div: bt.x_div,
                ids: bt.ids,
                w_stride: bt.w_stride,
                x_stride: bt.x_stride,
                y_stride: bt.y_stride,
                x_col: bt.x_col,
                y_col: bt.y_col,
            };
            // a replica directory moves the routed weights to their own table
            let table = self.routed_table(&mut args, ty);
            let (name, spv) = table.unwrap_or((name, spv));
            let key: Variant = (
                ty,
                0,
                rpg,
                table.is_some(),
                expert_cols,
                sh.wave,
                form,
                0,
                false,
            );
            let mut ks = self.kernels.borrow_mut();
            let idx = match ks.iter().position(|e| e.0 == key) {
                Some(i) => i,
                None => {
                    let k = r
                        .gpu()
                        .kernel(name, spv, sh.wave, &[expert_cols, form, mvr_ahead()])
                        .expect("mat-vec pipeline");
                    ks.push((key, k));
                    ks.len() - 1
                }
            };
            #[cfg(feature = "moe-trace")]
            self.trace_dispatch(ks[idx].1.name, key, k, rows, bt);
            r.dispatch(&ks[idx].1, [rows.div_ceil(rpg), bt.slots, 1], &args);
            return;
        }
        let rule = sh.rule(ty, k, rows).filter(|_| bt.slots == 1);
        let mut lpr = (self.lpr_override.or(rule.map(|r| r.lpr)))
            .unwrap_or_else(|| default_lpr(ty, units, rows));
        assert!(lpr <= units);
        // small grids leave compute units idle: use 64-thread workgroups below ~2 groups per CU
        let mut wg =
            sh.wg
                .or(rule.map(|r| r.wg))
                .unwrap_or(if rows.div_ceil(256 / lpr) * bt.slots < 192 {
                    64
                } else {
                    256
                });
        let rows::Columns {
            unroll,
            mut ncol,
            wave,
            mut groups_z,
        } = rows::skeleton_columns(ty, units / lpr, bt.cols, self.shapes.wave, sh.wave);
        assert!(
            !unroll || ncol == 1,
            "unrolled products use a single-column pipeline"
        );
        // the column grid (MV_COLZ): one (row block, column) pair per workgroup instead of one row
        // block for all columns — the same bits, a fuller card for the small-rows shapes
        let colz = col_grid(unroll, bt.slots, bt.cols, rows);
        if colz {
            (ncol, groups_z) = (1, bt.cols);
        }
        // fewer lanes at many columns, each standing in for lanes of the form above (same bits);
        // the column grid already removes the per-column register pressure it exists for
        let mut vlpr = 0;
        if !colz && let Some(n) = sh.narrow(ty, k, rows, bt.cols).filter(|_| bt.slots == 1) {
            assert!(
                n.lpr < lpr && lpr.is_multiple_of(n.lpr) && !unroll,
                "MV_NARROW {n:?}: lanes must divide {lpr} (no unrolled form)"
            );
            (vlpr, lpr, wg) = (lpr, n.lpr, n.wg);
        }
        assert!(wg >= lpr && wg.is_multiple_of(wave));
        let key: Variant = (ty, lpr, wg, unroll, ncol, wave, vlpr, aqb, colz);
        let mut ks = self.kernels.borrow_mut();
        let idx = match ks.iter().position(|e| e.0 == key) {
            Some(i) => i,
            None => {
                let (name, spv) = Self::spirv(ty);
                // spec constants in order: LPR, WG, UNROLL, NCOL, VLPR, COLZ; the AQ shader's bits
                // (AQ_BITS) follow COLZ as constant 6
                let spec: Vec<u32> = if aqb != 0 {
                    vec![lpr, wg, unroll as u32, ncol, vlpr, colz as u32, aqb]
                } else {
                    vec![lpr, wg, unroll as u32, ncol, vlpr, colz as u32]
                };
                let k = r
                    .gpu()
                    .kernel(name, spv, wave, &spec)
                    .expect("mat-vec pipeline");
                ks.push((key, k));
                ks.len() - 1
            }
        };
        let kern = &ks[idx].1;
        let rpw = wg / lpr;
        #[cfg(feature = "moe-trace")]
        self.trace_dispatch(kern.name, key, k, rows, bt);
        let args = MvArgs {
            w,
            x,
            y,
            row_bytes: rb as u32,
            units,
            rows,
            x_div: bt.x_div,
            ids: bt.ids,
            w_stride: bt.w_stride,
            x_stride: bt.x_stride,
            y_stride: bt.y_stride,
            x_col: bt.x_col,
            y_col: bt.y_col,
        };
        r.dispatch(kern, [rows.div_ceil(rpw), bt.slots, groups_z], &args);
    }

    pub fn destroy(self, gpu: &Gpu) {
        for (_, k) in self.kernels.into_inner() {
            gpu.destroy_kernel(k);
        }
    }
}
