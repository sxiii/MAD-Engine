//! Live PLE rows belong to one generation. A prompt and its weights are immutable
//! for that lifetime, so position and count identify a prefetched slice.
use crate::decode::{MAX_COLS, MAX_VERIFY_COLS, trace};
use model::{Weights, ple};
use rayon::prelude::*;

// Enough tokens to reuse local bigrams while leaving several tasks per chunk.
const TILE: usize = 128;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod pages;

impl super::Gen<'_> {
    pub(super) fn gather_prefill(
        &mut self,
        dec: &mut super::Decoder,
        pos: usize,
        chunk: usize,
        next: (usize, usize),
        rows: &[(usize, &[f32])],
    ) -> super::Result<()> {
        let (w, ids, spec) = (self.w, self.prompt, self.spec);
        let ples = match self.ahead.take() {
            Some((p, n, v)) if p == pos && n == chunk => v,
            stale => prompt(
                w,
                ids,
                pos,
                chunk,
                stale
                    .map(|(_, _, v)| v)
                    .unwrap_or_else(|| dec.prompt_storage(0)),
            ),
        };
        let mut spare = std::mem::take(&mut self.spare);
        let prefetch = next.1 >= super::chunk_min();
        if prefetch && spare.capacity() == 0 {
            spare = dec.prompt_storage(1);
        }
        if !prefetch && !dec.pooled_rows() {
            // As in the original path, the spare is no longer needed
            // before issuing this last submission.
            drop(std::mem::take(&mut spare));
        }
        let mut ahead = None;
        let result = if dec.pooled_gather_thread() {
            // The caller records/submits Vulkan commands on its own
            // thread. Only immutable inputs and owned rows cross over.
            rayon::in_place_scope(|s| {
                if prefetch {
                    let buf = std::mem::take(&mut spare);
                    let dst = &mut ahead;
                    s.spawn(move |_| *dst = Some(prompt(w, ids, next.0, next.1, buf)));
                }
                dec.prefill_cells(&ids[pos..pos + chunk], pos as u32, &ples, spec, rows)
            })
        } else {
            std::thread::scope(|s| {
                let h = prefetch.then(|| {
                    let buf = std::mem::take(&mut spare);
                    s.spawn(move || prompt(w, ids, next.0, next.1, buf))
                });
                let r = dec.prefill_cells(&ids[pos..pos + chunk], pos as u32, &ples, spec, rows);
                ahead = h.map(|h| h.join().unwrap());
                r
            })
        };
        result?;
        if let Some(v) = ahead {
            self.spare = ples;
            self.ahead = Some((next.0, next.1, v));
        } else {
            dec.return_prompt_storage([ples, spare]);
        }
        Ok(())
    }
}

pub(super) fn prompt(
    w: &Weights,
    ids: &[u32],
    pos: usize,
    n: usize,
    mut dst: Vec<f32>,
) -> Vec<f32> {
    // This can run concurrently with the previous chunk. Use an independent
    // host interval so gathering cannot advance the submission trace's gap.
    let started = trace::rf_gather().then(trace::mono);
    // Growing from a short header chunk must not double the configured budget.
    let len = n * ple::WIDTH;
    dst.reserve_exact(len.saturating_sub(dst.len()));
    dst.resize(len, 0.0);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pages::advise(w, ids, pos, &mut dst);
    dst.par_chunks_mut(TILE * ple::WIDTH)
        .enumerate()
        .for_each(|(i, part)| {
            let start = pos + i * TILE;
            let end = start + part.len() / ple::WIDTH;
            ple::prompt_into(w, &ids[..start], &ids[start..end], part);
        });
    if let Some(t) = started {
        let end = trace::mono();
        let bytes = len * size_of::<f32>();
        eprintln!(
            "pf_trace rf_gather pos={pos} n={n} t={t:.9} end={end:.9} cpu_us={:.3} bytes={bytes}",
            (end - t) * 1e6,
        );
    }
    dst
}

/// Page-cache observations belong to one generation, including when
/// two requests take turns on the same thread.
#[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), derive(Default))]
pub(super) struct WindowHints {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    probe: Option<pages::Probe>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Default for WindowHints {
    fn default() -> Self {
        Self {
            probe: pages::enabled().then(pages::Probe::default),
        }
    }
}

impl WindowHints {
    pub(super) fn window(&mut self, w: &Weights, history: &[u32], ids: &[u32], dst: &mut Vec<f32>) {
        assert!(ids.len() <= MAX_VERIFY_COLS);
        let len = ids.len().max(MAX_COLS) * ple::WIDTH;
        dst.reserve_exact(len.saturating_sub(dst.len()));
        dst.resize(ids.len() * ple::WIDTH, 0.0);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(probe) = &mut self.probe {
            probe.observe(|| pages::window(w, history, ids, dst));
        }
        ple::window_into(w, history, ids, dst);
    }
}

/// PLE rows for the tree window `[id, d1, d1', d2]` (TODO R3): each column keys its row on the
/// tokens before it in the sequence, not on the columns before it — `d1'` sits at `d1`'s position
/// and keys on `d1`'s context, `d2` follows `d1`. [`ple::window_into`] reads only the two tokens at
/// the end of `history`, so the contexts are slices, not copies.
pub(super) fn window_tree(w: &Weights, seq: &[u32], pos0: usize, toks: &[u32], dst: &mut Vec<f32>) {
    assert_eq!(toks.len(), MAX_COLS, "the tree window is [id, d1, d1', d2]");
    let width = ple::WIDTH;
    if dst.capacity() == 0 {
        dst.reserve_exact(MAX_COLS * width);
    }
    dst.resize(MAX_COLS * width, 0.0);
    let (id, d1, alt, d2) = (toks[0], toks[1], toks[2], toks[3]);
    // column 0 (id): the history ends before it; columns 1 and 2 (d1 and d1', one position): the
    // history ends with id; column 3 (d2): behind d1
    ple::window_into(w, &seq[..pos0], &[id], &mut dst[0..width]);
    ple::window_into(w, &seq[..pos0 + 1], &[d1], &mut dst[width..2 * width]);
    ple::window_into(w, &seq[..pos0 + 1], &[alt], &mut dst[2 * width..3 * width]);
    let tail = [id, d1];
    ple::window_into(w, &tail, &[d2], &mut dst[3 * width..4 * width]);
}

#[test]
fn parallel_tiles_resumes_and_rejected_drafts_match_original_gathers() {
    let Some(path) = model::gguf::locate::model() else {
        return;
    };
    let w = Weights::open(path).unwrap();
    let mut ids: Vec<u32> = (0..2111).map(|i| (i * i + 3 * i) % 41).collect();
    for pos in [1, 127, 254, 1024, 1999] {
        ids[pos..pos + 3].copy_from_slice(&[w.cfg.ple_eos, w.cfg.ple_image, 248057]);
    }
    let scalar = |ids: &[u32]| {
        ple::rows_for_sequence(&w.cfg, ids)
            .iter()
            .flat_map(|r| ple::embedding(&w, r))
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let reference = scalar(&ids);
    let mut buf = Vec::new();
    for (pos, n) in [
        (0, 2048),
        (1, 127),
        (127, 1024),
        (5, 2048),
        (1920, 191),
        (3, 1),
    ] {
        buf = prompt(&w, &ids, pos, n, buf);
        assert!(
            buf.iter()
                .map(|x| x.to_bits())
                .eq(reference[pos * ple::WIDTH..(pos + n) * ple::WIDTH]
                    .iter()
                    .copied())
        );
    }
    let mut win = Vec::new();
    let mut hints = WindowHints::default();
    hints.window(&w, &ids[..127], &[7; MAX_VERIFY_COLS], &mut win);
    let ptr = win.as_ptr();
    // The rejected suffix and any old bytes in the larger window are discarded.
    for (pos, n) in [
        (127, 1),
        (128, 3),
        (0, 2),
        (1025, 4),
        (121, MAX_VERIFY_COLS),
    ] {
        hints.window(&w, &ids[..pos], &ids[pos..pos + n], &mut win);
        assert_eq!(ptr, win.as_ptr());
        assert!(
            win.iter()
                .map(|x| x.to_bits())
                .eq(reference[pos * ple::WIDTH..(pos + n) * ple::WIDTH]
                    .iter()
                    .copied())
        );
    }
}

/// TODO R3 P1: the tree window's PLE rows — `d1'` keys on `d1`'s context (its own position), `d2`
/// follows `d1`, and neither keys on the column before it; the chain-prefix columns match the
/// chain gather bit for bit.
#[test]
fn tree_window_keys_each_column_on_its_own_context() {
    let Some(path) = model::gguf::locate::model() else {
        return;
    };
    let w = Weights::open(path).unwrap();
    let mut ids: Vec<u32> = (0..600).map(|i| (i * i + 3 * i) % 41).collect();
    ids[137] = 5; // a position whose context differs from the drafts behind it
    let pos = 137;
    let (id, d1, alt, d2) = (ids[pos], 6, 7, 8);
    let toks = [id, d1, alt, d2];
    let mut buf = Vec::new();
    window_tree(&w, &ids, pos, &toks, &mut buf);
    // the sequential gather the tree's columns 0–1 must match
    let window = |w: &Weights, history: &[u32], ids: &[u32], dst: &mut Vec<f32>| {
        dst.resize(ids.len() * ple::WIDTH, 0.0);
        ple::window_into(w, history, ids, dst);
    };
    // columns 0 and 1: the chain gather of the same prefix
    let mut chain = Vec::new();
    window(&w, &ids[..pos], &[id, d1], &mut chain);
    assert!(
        buf[..2 * ple::WIDTH]
            .iter()
            .zip(&chain[..])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // column 2 (d1'): the row of `alt` behind `id` — its own position's context
    let mut alt_row = Vec::new();
    window(&w, &ids[..pos + 1], &[alt], &mut alt_row);
    assert!(
        buf[2 * ple::WIDTH..3 * ple::WIDTH]
            .iter()
            .zip(&alt_row[..])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // column 3 (d2): behind `d1`, which is not in the sequence yet
    let mut d2_row = Vec::new();
    window(&w, &[id, d1], &[d2], &mut d2_row);
    assert!(
        buf[3 * ple::WIDTH..]
            .iter()
            .zip(&d2_row[..])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    // and d1' does not key on the column before it: the sequential row differs
    let mut seq_row = Vec::new();
    window(&w, &ids[..pos], &[id, d1, alt], &mut seq_row);
    assert!(
        buf[2 * ple::WIDTH..3 * ple::WIDTH]
            .iter()
            .zip(&seq_row[2 * ple::WIDTH..])
            .any(|(a, b)| a.to_bits() != b.to_bits())
    );
}
