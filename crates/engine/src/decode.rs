//! One complete decode step on the GPU (TODO 4.11): token id in, sampled token id out, everything in
//! between in one recorded command buffer that replays for every token.
//!
//! embed (+ 4 identical streams) → for each of the 40 layers: [layer 1: PLE key/value mat-vecs → PLE
//! injection] → HC mixer (attn side) → GDN or sparse attention → combine → HC mixer (ffn side) → MoE →
//! combine → final mixer + LM head → sampler.
//!
//! Per-token inputs live in the step buffer (BAR, host-mapped): word 0 = position, word 1 = token id,
//! the PLE gathered embedding (computed on the host from the n-gram table, [`model::ple`]), the sampler
//! parameters; the sampler writes its [`SampleOut`] there too. The MTP block is not part of this path.

use crate::attn::{AttnCache, AttnKernels, AttnScratch, AttnW};
use crate::gdn::{GdnKernels, GdnScratch, GdnState, GdnStore, GdnW, STEP_COMMIT_WORD};
use crate::hc::{Combine, Hc, HcFused, HcFusedScratch, HcScratch, MixerW};
use crate::matvec::{Batch, MatVec};
use crate::moe::{MoeKernels, MoeScratch, MoeW};
use crate::ple::{PleKernels, PleScratch, PleW, STORE_BYTES, WIN_BYTES};
use crate::sample::{HeadW, N_VOCAB, Pick, SampleOut, SampleParams, Sampler, cand_bytes};
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Arena, Args, Buffer, Commands, Gpu, Heap, Kernel, Recorder, Result, kernels};
use std::collections::HashMap;

mod prefill;
pub use prefill::{
    PF_MAX, PrefillFormat, PrefillPlan, pf_max, prefill_format, set_prefill_chunk,
    set_prefill_format,
};

mod cache;
pub use cache::{HostCacheMemory, resident_host_bytes};
mod ckpt;
mod commit;
mod config;
#[cfg(feature = "probe4")]
mod score_step;
mod scratch;
mod seat;
mod side;
pub use ckpt::*;
pub use config::seq_room;
pub use side::SideLease;
mod build;
pub use build::text_buffers;
mod debug;
#[cfg(feature = "qsa-trace")]
pub mod qsa_trace;
pub use debug::Snapshots;
use debug::{SNAP_IQ, SNAP_IQ_BYTES, SNAP_SEL, SNAP_SEL_BYTES};
mod experts;
pub use experts::{ExpertIds, Heat};
mod memory;
mod mixer;
pub use memory::MemoryReport;
mod mtp;
mod pair;
mod strace;
pub use pair::DraftAsk;
mod record35;
mod shortlist;
mod split;
pub use split::STEP_SEQ_B;
mod hs;
mod step;
mod tier;
pub mod trace;
pub(crate) use hs::HSrc;
mod vision;
mod win_ktrace;
mod window;

pub const N_LAYER: usize = 40;
mod layout;
pub use layout::*;
/// A recorded step: commands, kernel-family sections, and the residual buffer that ends up holding h_nextn.
type Recorded<'g> = (Commands<'g>, Vec<(&'static str, usize)>, u64);

pub fn is_attn(il: usize) -> bool {
    il % 4 == 3
}

/// [`AttnScratch::bytes`] with the tree-stash entry scaled to one
/// [`crate::attn::TKV_LAYER_BYTES`] region PER attention layer (r3: every layer's column 2
/// stashes into its own region, so the bases run up to `n_attn * TKV_LAYER_BYTES`). Every layout
/// — the resident decoder, the verify window (`Scratch::alloc`) and the `text_buffers` budget —
/// must use this, or the window arena's tkv entry is too small and the outer layers' stashes
/// spill into the next buffers (their fix-up then reads garbage: NaN).
pub(super) fn attn_scratch_bytes(ctx: u32) -> [u64; 12] {
    let mut ab = AttnScratch::bytes(ctx);
    let n_attn = (0..N_LAYER).filter(|&i| is_attn(i)).count();
    ab[11] = n_attn as u64 * crate::attn::TKV_LAYER_BYTES;
    ab
}

enum Mixer {
    Gdn(GdnW, u64),
    Attn(AttnW, AttnCache),
}

struct Layer {
    hc_attn: MixerW,
    hc_ffn: MixerW,
    mixer: Mixer,
    moe: MoeW,
    /// `qwen35moe` (TODO QM3): `attn_norm` / `post_attention_norm`, f32 [2048] each; 0 otherwise.
    norm: u64,
    post: u64,
}

struct Kernels {
    mv: MatVec,
    hc: Hc,
    hcf: HcFused,
    gdn: GdnKernels,
    moe: MoeKernels,
    attn: AttnKernels,
    smp: Sampler,
    ple: PleKernels,
    mtp_in: Kernel,
    gather: Kernel,
    /// MAD_KTRACE: per-checkpoint NaN flagger (see `nan_check.comp`).
    nan: Kernel,
    /// The `qwen35moe` plain residual (norm and add) and dense attention (TODO QM3).
    plain: crate::plain::Plain,
    dense: crate::dense::Dense,
}

/// Draft-head shortlist (TODO 6.2): the LM-head rows of the tokens the drafter may propose, gathered
/// into a short head. Slots `< n_static` are fixed; the rest is a ring of tokens added at run time
/// (prompt and produced tokens). The trunk still verifies with the full head.
struct Shortlist {
    /// Quantised rows, `cap` × the head's row bytes.
    head: Buffer,
    /// u32[cap] slot → token id (host-mapped).
    map: Buffer,
    cap: u32,
    n_static: u32,
    /// Next ring position (counts up; slot = n_static + next % ring size).
    next: u32,
    /// token id → slot, or `u32::MAX`.
    slot_of: Vec<u32>,
    /// Slots whose rows still have to be gathered.
    dirty: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherArgs {
    src: u64,
    dst: u64,
    map: u64,
    first: u32,
    words: u32,
}
unsafe impl Args for GatherArgs {}

#[derive(Clone, Copy)]
struct Scratch {
    hcf: HcFusedScratch,
    gdn: GdnScratch,
    attn: AttnScratch,
    moe: MoeScratch,
    /// f32[8192] × 2: the residual alternates between the two at every mixer.
    res: [u64; 2],
    mixed: u64,
    /// f32[4] × 2: inject logits, alternating per mixer.
    inj: [u64; 2],
    out: u64,
    ple: PleScratch,
    logits: u64,
    cand: u64,
    /// MTP: f32[8192] × 2 residual, f32[4 × 4096] eh_proj input
    m_res: [u64; 2],
    m_cat: u64,
    /// Scratch of the unfused mixer (`HC_PLAIN=1`, TODO K8).
    hc: HcScratch,
}

/// Device addresses of the MTP block (`blk.40` + `nextn.*`) and its own attention cache.
struct Mtp {
    /// False on the `qwen35moe` path (no `blk.40` in the file): the draft entry points refuse
    /// ([`Decoder::draft`], `mtp_debug`).
    present: bool,
    weights: Option<MtpWeights>,
    cache: AttnCache,
}
struct MtpWeights {
    eh_ty: GgmlType,
    eh: u64,
    eh_rb: u64,
    enorm: u64,
    hnorm: u64,
    hc_attn: MixerW,
    hc_ffn: MixerW,
    attn: AttnW,
    moe: MoeW,
    head: MixerW,
}

pub struct Decoder<'g> {
    gpu: &'g Gpu,
    k: Kernels,
    layers: Vec<Layer>,
    head: HeadW,
    ple: PleW,
    s: Scratch,
    /// f32[9 × 8192] PLE conv history.
    ple_win: u64,
    eps: f32,
    rope_base: f32,
    pub ctx: u32,
    /// K/V cache format: Q8_0 cells instead of F16.
    pub kv_q8: bool,
    /// Cells per K/V plane on the card: `ctx`, or the ring of a tiered cache ([`Decoder::kv_hot`]).
    kv_hot: u32,
    /// Tiered cache: the host block of every cache (as `caches`); empty otherwise.
    hosts: Vec<Buffer>,
    /// A second set of host blocks without a sequence (TODO T5, [`Decoder::park`]); mostly empty.
    host_spare: Vec<Buffer>,
    /// One idle set of packed K/V buffers, still charged to the host cache.
    packed_spare: Vec<Buffer>,
    /// Cells in the idle payload still identical to the active sequence.
    packed_prefix: u32,
    host_cache: HostCacheMemory,
    /// Host memory that parking leaves free ([`Decoder::set_park_keep`]).
    park_keep: u64,
    /// Tiered cache: what host memory and the rings hold, trunk caches and MTP cache.
    tier: [tier::Tier; 2],
    /// Slot cache (TODO T3, `attn/slots.rs`): slots per cache (0 = none), the slot block of every
    /// cache (as `caches`), and per group the cell below which blocks may have slots.
    kv_slots: u32,
    slotbufs: Vec<Buffer>,
    slot_top: [u32; 2],
    /// Sequences with images (TODO V6): `u32 [cell][4]` = M-RoPE position (t, y, x, -) of every cell.
    mpos: Option<Buffer>,
    /// (cell, delta): every cell from `cell` on holds the text position `cell - delta` three times.
    mpos_tail: (u32, u32),
    step: Buffer,
    scratch: Arena,
    states: Arena,
    caches: Vec<Buffer>,
    cmd: Option<Commands<'g>>,
    timed: bool,
    /// Timestamps only around the whole step ([`Decoder::set_span`]).
    span: bool,
    /// Timing ablation: kernel families left out of every recording ([`Decoder::set_skip`]).
    skip: String,
    /// Debug: per-layer residual and indexer selection copies ([`Decoder::enable_snapshots`]).
    snap: Option<Buffer>,
    #[cfg(feature = "qsa-trace")]
    qsa: Option<qsa_trace::Dump>,
    /// (kernel family, first dispatch index) in recording order.
    sections: Vec<(&'static str, usize)>,
    /// The residual buffer that holds `h_nextn` after a step.
    res_final: u64,
    mtp: Mtp,
    /// MTP cache cells through the whole attention instead of the append only ([`Decoder::set_mtp_full_cell`]).
    mtp_full_cell: bool,
    /// Debug MTP step (`mtp_debug`), recorded on first use.
    cmd_mtp: Option<Commands<'g>>,
    /// Verify window: scratch with [`MAX_COLS`] copies of every per-token buffer, back to back.
    ws: Scratch,
    wscratch: Arena,
    /// Per layer (GDN layers only): the inputs of the last window, for the lazy commit.
    gdn_stores: Vec<Option<GdnStore>>,
    ple_store: u64,
    /// Window steps for 1..=4 columns, recorded on first use, with the buffer holding `h_nextn`.
    cmd_win: [Option<(Commands<'g>, u64)>; MAX_COLS],
    /// The same without LM head and sampler ([`Decoder::window_quiet`]).
    cmd_winq: [Option<(Commands<'g>, u64)>; MAX_COLS],
    /// Columns of the last window still to be committed into the recurrent state (by the next window).
    commit: u32,
    /// TODO R3: the commit of the last window walks [`commit_path`] instead of the columns `0..commit`
    /// (the tree window's accepted columns are not a prefix); [`Decoder::accept_path`].
    commit_tree: bool,
    /// The window columns of the last window to commit, in order (TODO R3); only read when
    /// `commit_tree`.
    commit_path: [u32; MAX_COLS],
    /// TODO R3: the parity of the tree scratch slot the next tree window writes ([`STEP_WIN_SLOT`]);
    /// flips on every tree window so the `[0, 2]` fix-up reads the previous window's slot.
    tree_slot: u32,
    /// Columns of the last window whose acceptance is still open ([`Decoder::accept`]).
    awaiting: u32,
    /// (columns, h_nextn buffer) of the last window.
    win_last: (u32, u64),
    /// Commit-only commands ([`Decoder::flush`]), recorded on first use.
    cmd_flush: Option<Commands<'g>>,
    /// Where the hidden row of the last sequence position lives ([`Decoder::draft`]).
    h_src: HSrc,
    /// Position of column 0 of the last window.
    win_pos: u32,
    /// The MTP cache holds the cells of positions `< mtp_pos` (later cells are leftovers of drafts).
    mtp_pos: u32,
    /// Draft commands by (address of the first hidden row, catch-up steps, depth), recorded on first use.
    cmd_draft: HashMap<(u64, u32, u32), Commands<'g>>,
    /// The step without LM head and sampler ([`Decoder::step_quiet`]), recorded on first use.
    cmd_quiet: Option<Commands<'g>>,
    /// Draft-head shortlist ([`Decoder::set_shortlist`]); `None` = drafts use the full LM head.
    short: Option<Shortlist>,
    /// State checkpoints of the sequence ([`Decoder::checkpoint`]), ascending by length; every one is a
    /// prefix of what the decoder holds.
    slots: Vec<Slot>,
    /// Released slot memory, reused by the next checkpoint.
    slot_free: Vec<Buffer>,
    /// Chunked prefill ([`Decoder::prefill`]): kernels and scratch, allocated on first use.
    pf: Option<Box<prefill::Prefill>>,
    /// (tokens, h_nextn buffer) of the last prefill chunk.
    pf_last: (u32, u64),
    /// Host time of the step-buffer writes and shortlist syncs so far ([`Decoder::host_times`]).
    host: HostTimes,
    /// Expert-overlap telemetry ([`Decoder::set_expert_log`]); `None` = off.
    elog: Option<experts::ExpertLog<'g>>,
    /// Tiered-cache bookkeeping time and cells, for the submission trace (`PF_TRACE`, TODO DC1).
    trace: trace::Acc,
    /// Debug (TODO DC1): every prefill chunk copies each round's selected blocks of the 10 trunk
    /// attention layers here ([`Decoder::set_pf_sel_dump`]).
    pf_sel: Option<Buffer>,
    /// A second sequence for windows over two sequences (TODO MA1, [`Decoder::split_on`]).
    split: Option<split::Split<'g>>,
    /// Resident sequences (TODO MA2, `decode/seat.rs`): the ones the decoder is not working on, by
    /// index (`None` at `seat`, its own); empty when built for one sequence.
    seats: Vec<Option<seat::Seat<'g>>>,
    /// Per resident sequence: where its pieces of the shared scratch wait while it is away.
    homes: Vec<Buffer>,
    seat: usize,
    /// The resident sequence that shares windows with the decoder's (TODO MA3, `decode/pair.rs`).
    pair: Option<pair::Pair<'g>>,
    /// Pairs that were on, with their recordings, by (the decoder's sequence, the other).
    pair_idle: Vec<(usize, pair::Pair<'g>)>,
    /// The sequence was left after a window at this length ([`Decoder::seq_switch`]): alone it
    /// would go on from the window, where a prompt takes one quiet step before its chunks
    /// ([`Decoder::prefill_ready`]) — so it does here, and gets the same bits.
    step_first: Option<u32>,
    /// The file is `qwen35moe` (TODO QM3): plain residual, no HC / PLE / indexer / MTP, dense
    /// attention, `silu` GDN gate; [`Decoder::record35`] records the step.
    q35: bool,
    /// f32 [2048] `output_norm`, the head's input norm on the `qwen35moe` path; 0 otherwise.
    out_norm: u64,
}

/// Host time inside the decoder that [`gpu::HostClock`] does not show (TODO B4). Cumulative over the
/// decoder's life: callers take the difference of two readings.
#[derive(Clone, Copy, Default, Debug)]
pub struct HostTimes {
    /// Writing a step's inputs into the host-mapped step buffer (positions, token ids, PLE rows,
    /// sampler parameters) in [`Decoder::step`], [`Decoder::window`], [`Decoder::draft`] and
    /// [`Decoder::flush`].
    pub write_s: f64,
    /// Shortlist ring rows gathered into the draft head before a draft (one-off command buffer:
    /// recording, submit, wait, free), and the [`gpu::HostClock`] share of it.
    pub sync_s: f64,
    pub sync_gpu: gpu::HostClock,
    /// Reading the sampler outputs ([`SampleOut`]) back from the step buffer after a step, window or
    /// draft (host-mapped device memory: uncached reads).
    pub readback_s: f64,
}

/// How far one MTP step runs.
#[derive(Clone, Copy)]
enum MtpRun {
    /// Only until the attention cache holds the cell (catch-up of a position nobody drafts from).
    Cell,
    /// The whole block and the head; the greedy [`SampleOut`] goes to this address.
    Draft(u64),
}

impl<'g> Decoder<'g> {
    /// See [`HostTimes`].
    pub fn host_times(&self) -> HostTimes {
        self.host
    }

    /// The device's [`gpu::HostClock`] (all submissions, not only this decoder's).
    pub fn gpu_clock(&self) -> gpu::HostClock {
        self.gpu.clock()
    }

    pub fn destroy(mut self) {
        let g = self.gpu;
        self.cmd = None;
        self.cmd_quiet = None;
        self.cmd_mtp = None;
        self.cmd_win = [None, None, None, None];
        self.cmd_winq = [None, None, None, None];
        self.cmd_flush = None;
        self.cmd_draft.clear();
        self.split_off();
        self.pair = None;
        self.pair_idle.clear();
        self.seats_free();
        self.elog_destroy();
        self.free_debug_buffers();
        g.free(self.step);
        if let Some(b) = self.mpos.take() {
            g.free(b);
        }
        g.free(self.wscratch.buffer);
        for s in self.slots.drain(..) {
            g.free(s.buf);
        }
        for b in self.slot_free.drain(..) {
            g.free(b);
        }
        if let Some(sl) = self.short.take() {
            g.free(sl.head);
            g.free(sl.map);
        }
        if let Some(pf) = self.pf.take() {
            pf.destroy(g);
        }
        g.free(self.scratch.buffer);
        g.free(self.states.buffer);
        for b in self.caches {
            g.free(b);
        }
        for b in (self.hosts.into_iter())
            .chain(self.host_spare)
            .chain(self.packed_spare)
            .chain(self.slotbufs)
        {
            g.free(b);
        }
        self.k.destroy(g);
    }
}

/// MAD_KTRACE=1: engine-side debug probes (the gpu crate traces dispatches under the same flag).
pub(crate) fn ktrace() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MAD_KTRACE").is_ok_and(|v| v == "1"))
}

impl<'g> Decoder<'g> {
    /// MAD_KTRACE=1: the first few steps/windows print NaN/inf/absmax statistics of the residual,
    /// the logits and the PLE row — locating the source of a NaN without a snapshot buffer.
    fn nan_probe(&mut self, what: &str, res_final: u64, ple_off: u64) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) >= 4 {
            return;
        }
        let stat = |name: &str, v: &[u8]| {
            let (mut nan, mut inf, mut max, mut n) = (0usize, 0usize, 0f32, 0usize);
            for c in v.chunks_exact(4) {
                let x = f32::from_le_bytes(c.try_into().unwrap());
                n += 1;
                if x.is_nan() {
                    nan += 1;
                } else if x.is_infinite() {
                    inf += 1;
                } else {
                    max = max.max(x.abs());
                }
            }
            eprintln!("nan_probe {what} {name}: n={n} nan={nan} inf={inf} absmax={max}");
        };
        // the PLE row: host memory, already in the step buffer
        {
            // SAFETY: the GPU is idle here (run/wait completed); the probe only reads.
            let b = unsafe { self.step.bytes_mut() };
            let o = ple_off as usize;
            stat("ple", &b[o..o + 2048 * 4]);
        }
        // the addresses live in one of the arenas; find the buffer that contains each one
        let arenas = [&self.scratch, &self.states, &self.wscratch];
        let dl = |addr: u64, len: u64| -> Vec<u8> {
            let mut v = vec![0u8; len as usize];
            let mut done = false;
            for ar in arenas {
                let (lo, hi) = (ar.buffer.addr, ar.buffer.addr + ar.buffer.size);
                if addr >= lo && addr + len <= hi {
                    if let Err(e) = self.gpu.download(&ar.buffer, addr - lo, &mut v) {
                        eprintln!("nan_probe {what}: download of {addr:#x} failed: {e}");
                    }
                    done = true;
                    break;
                }
            }
            if !done {
                eprintln!("nan_probe {what}: {addr:#x} not inside any arena");
                v.clear();
            }
            v
        };
        let other = if res_final == self.s.res[0] {
            self.s.res[1]
        } else {
            self.s.res[0]
        };
        stat("res_final", &dl(res_final, 8192 * 4));
        stat("res_other", &dl(other, 8192 * 4));
        stat("logits", &dl(self.s.logits, 4096 * 4));
    }
}
