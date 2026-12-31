//! What follows a verify window: which columns join the sequence, their commit into the recurrent
//! state, and reads of the window's results.

use super::*;

impl<'g> Decoder<'g> {
    /// Declares the first `n` columns of the last window part of the sequence (0 = none). The next
    /// window commits them into the recurrent state; the other columns leave no trace (their attention
    /// cells are rewritten before anything reads them).
    pub fn accept(&mut self, n: u32) {
        assert!(
            n <= self.awaiting,
            "accept({n}) of {} open columns",
            self.awaiting
        );
        self.commit = n;
        self.commit_tree = false;
        self.awaiting = 0;
        if n > 0 {
            self.h_src = HSrc::Win {
                pos0: self.win_pos,
                n,
                last: n - 1,
            };
        }
    }

    /// TODO R3: declares a tree window's accepted columns part of the sequence by their columns, not
    /// by a prefix: `path` lists the window columns whose tokens joined the sequence, in order (the
    /// conversion `[0, 2]` commits `id` and `d1'` and skips `d1`). Same rules as [`Decoder::accept`]:
    /// the next window commits them, the other columns leave no trace.
    pub fn accept_path(&mut self, path: &[u32]) {
        assert!(
            !path.is_empty() && path.len() <= MAX_COLS,
            "a tree path of 1..=4 columns"
        );
        assert!(
            path.windows(2).all(|w| w[0] < w[1]),
            "the commit path ascends: {path:?}"
        );
        assert!(
            (path.len() as u32) <= self.awaiting,
            "accept_path({path:?}) of {} open columns",
            self.awaiting
        );
        self.commit = path.len() as u32;
        self.commit_tree = true;
        self.commit_path = std::array::from_fn(|i| *path.get(i).unwrap_or(&0));
        self.awaiting = 0;
        self.h_src = HSrc::Win {
            pos0: self.win_pos,
            n: self.commit,
            last: *path.last().unwrap(),
        };
        // TODO R3: the head's catch-up steps read the window's token word `k` (the token the head
        // conditions on at position pos0 + k), which is only the right token on a chain. On a tree
        // the committed tokens sit at other columns — the conversion commits the alt of column 2,
        // a full path commits d2 of column 3 — so copy each accepted token onto the word its
        // catch-up step reads (word k takes column `path[k]`; the words only ever move down, the
        // path ascends and starts at 0). The next window overwrites every word before it runs,
        // and no kernel reads them in between.
        if self.commit > 1 {
            // SAFETY: the GPU is idle between steps (run waits for completion).
            let b = unsafe { self.step.bytes_mut() };
            for k in 1..self.commit as usize {
                let src = (STEP_WIN_TOK + 4 * self.commit_path[k] as u64) as usize;
                let dst = (STEP_WIN_TOK + 4 * k as u64) as usize;
                let tok = u32::from_le_bytes(b[src..src + 4].try_into().unwrap());
                b[dst..dst + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
    }

    /// Optional preload of lazy command streams for the standard verify
    /// widths. Only record; no submission or modification of sequence data.
    /// The normal address/shape invalidations still apply. In tiered mode,
    /// leave window allocation lazy unless retired recordings can be reused.
    pub fn prepare_verification(&mut self) -> Result<()> {
        if std::env::var("CRIMSON_RECORD_POOL").as_deref() != Ok("ready")
            || self.timed
            || self.span
            || self.seq_count() != 1
            || self.vision()
            || !self.kv_q8
            || self.wide.is_some()
            || !Self::xtx_prefill_for(&self.gpu.name, pf_max(), pf_batch())
        {
            return Ok(());
        }
        let start = std::time::Instant::now();
        self.ensure_commit()?;
        let mut count = 0;
        if self.kv_hot == self.ctx || self.recycling() || self.fixed_directory() {
            for cols in 1..=MAX_COLS {
                if self.cmd_win[cols - 1].is_none() {
                    let cmd = self.record_window(cols as u32, false, false, None)?;
                    self.cmd_win[cols - 1] = Some(cmd);
                    count += 1;
                }
            }
        }
        eprintln!(
            "engine: prepared verify windows={count} commit=1 us={}",
            start.elapsed().as_micros()
        );
        self.prepare_drafts()
    }

    fn ensure_commit(&mut self) -> Result<()> {
        if self.cmd_flush.is_none() {
            let (k, s) = (&self.k, &self.ws);
            let step = self.step.addr;
            let mut r = self.gpu.record(false)?;
            for (il, l) in self.layers.iter().enumerate() {
                if let Mixer::Gdn(w, st) = &l.mixer {
                    let store = self.gdn_stores[il].as_ref().unwrap();
                    k.gdn
                        .record_commit(&mut r, w, &s.gdn, self.eps, *st, store, step);
                }
            }
            if !self.q35 && !self.q35d {
                // the plain paths carry no PLE history to commit (TODO QM3 / AR3)
                k.ple.record_commit(
                    &mut r,
                    &self.ple,
                    &s.ple,
                    step,
                    self.ple_win,
                    self.ple_store,
                );
            }
            r.barrier_host();
            self.cmd_flush = Some(r.finish()?);
        }
        Ok(())
    }

    /// Commits the accepted columns of the last window into the recurrent state now (GDN states, conv
    /// windows, PLE history) instead of leaving it to the next window: needed before anything else reads
    /// that state (a plain [`Decoder::step`] does it by itself). No-op when nothing is pending.
    pub fn flush(&mut self) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit == 0 {
            return Ok(());
        }
        if self.commit as usize > MAX_COLS {
            return self.flush_wide();
        }
        self.ensure_commit()?;
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let o = STEP_COMMIT_WORD as usize * 4;
        b[o..o + 4].copy_from_slice(&self.commit.to_le_bytes());
        // TODO R3: the commit mode and, on a tree window, the path it walks (the chain commits the
        // columns `0..word 2` and never reads these words).
        let o = STEP_COMMIT_MODE as usize;
        b[o..o + 4].copy_from_slice(&(self.commit_tree as u32).to_le_bytes());
        if self.commit_tree {
            for (i, &c) in self.commit_path.iter().enumerate() {
                let o = (STEP_COMMIT_PATH + 4 * i as u64) as usize;
                b[o..o + 4].copy_from_slice(&c.to_le_bytes());
            }
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        self.gpu.run(self.cmd_flush.as_ref().unwrap())?;
        self.commit = 0;
        self.commit_tree = false;
        Ok(())
    }

    /// Reads the logits of column `col` of the last window.
    pub fn window_logits(&self, col: u32) -> Result<Vec<f32>> {
        assert!(col < self.win_last.0);
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        let (buf, logits) = self.verify_logits();
        self.gpu.download(
            buf,
            logits + col as u64 * N_VOCAB as u64 * 4 - buf.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Reads `h_nextn` [8192] of column `col` of the last window.
    pub fn window_residual(&self, col: u32) -> Result<Vec<f32>> {
        assert!(col < self.win_last.0);
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &self.wscratch.buffer,
            self.win_last.1 + col as u64 * 8192 * 4 - self.wscratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

/// Around a plain run: `keep_mode` = before the run (tree marker off; word 3 kept as `flush`
/// left it so a pending tree commit's attention fix-up fires in this run), `!keep_mode` = after
/// the run (commit mode cleared so nothing fires it twice).
pub(super) fn tree_words(b: &mut [u8], keep_mode: bool) {
    let o = STEP_WIN_TREE as usize;
    b[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
    if !keep_mode {
        let o = STEP_COMMIT_MODE as usize;
        b[o..o + 4].copy_from_slice(&0u32.to_le_bytes());
    }
}
