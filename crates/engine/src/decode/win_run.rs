//! The verify-window run helpers (TODO 6.3): [`super::window`] records and picks the window,
//! this file writes its step buffer, submits the recorded command buffer and keeps the last
//! window's state — kept apart from [`super::window`] so that file stays within its line budget.

use super::*;

impl<'g> Decoder<'g> {
    /// The whole sampler output of column `col` of the last window (candidates and probabilities;
    /// [`Decoder::window`] reads only the head).
    pub fn window_out(&mut self, col: u32) -> SampleOut {
        assert!(col < self.win_last.0);
        if self.win_last.0 as usize > MAX_COLS {
            return self.wide_out(col as usize);
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        let o = (STEP_WIN_OUT + col as u64 * STEP_WIN_OUT_STRIDE) as usize;
        SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
    }

    /// [`Decoder::window`] for tokens whose predictions are not needed (a prompt, 4 tokens at a time:
    /// every weight is read once per window instead of once per token): the same step without the LM
    /// head and the sampler. State, caches and the window residual are written exactly as by `window`;
    /// [`Decoder::accept`] the columns afterwards.
    pub fn window_quiet(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
    ) -> Result<Option<gpu::Timings>> {
        self.window_run(toks, pos, ples, None, false)
    }

    /// The position offsets of the tree window's columns (TODO R3): `d1'` shares `d1`'s position,
    /// `d2` sits behind `d1`.
    const TREE_POS: [u32; MAX_COLS] = [0, 1, 1, 2];

    pub(super) fn window_run(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        params: Option<&[SampleParams]>,
        tree: bool,
    ) -> Result<Option<gpu::Timings>> {
        assert!(!self.q35, "qwen35moe: no verify window yet (TODO QM3)");
        assert!(
            !self.q35d || self.mtp35.is_some(),
            "qwen35 dense: the verify window runs the sidecar's drafts"
        );
        assert!(
            !tree || !self.q35d,
            "qwen35 dense: no tree windows (TODO AR3)"
        );
        // TODO R3: the tree needs the shipping attention forms — the XP variants are chain-only.
        assert!(
            !tree || !(self.k.attn.xp || self.k.attn.xp_sparse),
            "the tree window needs the shipping attention forms (ATTN_XP / ATTN_SPARSE_XP off)"
        );
        let cols = toks.len();
        assert!((1..=MAX_COLS).contains(&cols), "1..=4 columns");
        assert!(
            pos as usize + cols <= self.ctx as usize,
            "window beyond the context"
        );
        if self.q35d {
            assert!(ples.is_empty(), "qwen35 dense: no PLE embeddings");
        } else {
            assert_eq!(ples.len(), cols * 2048);
        }
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        if self.commit as usize > MAX_COLS {
            self.flush_wide()?;
        }
        self.tier_before(tier::TRUNK, pos, cols as u32)?;
        let quiet = params.is_none();
        if quiet && self.cmd_winq[cols - 1].is_none() {
            self.cmd_winq[cols - 1] = Some(if self.q35d {
                self.record_window35(cols as u32, true)?
            } else {
                self.record_window(cols as u32, true, false, None)?
            });
        }
        let log = !quiet && !self.q35d && self.elog_tick();
        if log {
            self.elog_cmd(cols)?;
        } else if !quiet && self.cmd_win[cols - 1].is_none() {
            self.cmd_win[cols - 1] = Some(if self.q35d {
                self.record_window35(cols as u32, false)?
            } else {
                self.record_window(cols as u32, false, false, None)?
            });
        }
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        let o = STEP_COMMIT_WORD as usize * 4;
        b[o..o + 4].copy_from_slice(&self.commit.to_le_bytes());
        // TODO R3: the lazy commit's mode and path (the previous window's) and this window's
        // per-column position offsets — the chain kernels never read these words.
        let o = STEP_COMMIT_MODE as usize;
        b[o..o + 4].copy_from_slice(&(self.commit_tree as u32).to_le_bytes());
        if self.commit_tree {
            for (i, &c) in self.commit_path.iter().enumerate() {
                let o = (STEP_COMMIT_PATH + 4 * i as u64) as usize;
                b[o..o + 4].copy_from_slice(&c.to_le_bytes());
            }
        }
        let o = STEP_WIN_TREE as usize;
        b[o..o + 4].copy_from_slice(&(tree as u32).to_le_bytes());
        if tree {
            // TODO R3: the scratch slot this window's column 2 writes; the fix-up of a pending
            // [0, 2] commit reads the other one (see STEP_WIN_SLOT).
            let o = STEP_WIN_SLOT as usize;
            b[o..o + 4].copy_from_slice(&self.tree_slot.to_le_bytes());
            self.tree_slot ^= 1;
        }
        for c in 0..toks.len() {
            let off = if tree { Self::TREE_POS[c] } else { c as u32 };
            let o = (STEP_WIN_POS + 4 * c as u64) as usize;
            b[o..o + 4].copy_from_slice(&off.to_le_bytes());
        }
        for (c, t) in toks.iter().enumerate() {
            let o = STEP_WIN_TOK as usize + 4 * c;
            b[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_WIN_PLE as usize;
        for (i, v) in ples.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (c, p) in params.unwrap_or(&[]).iter().enumerate() {
            let o = (STEP_WIN_PARAMS + c as u64 * STEP_WIN_PARAMS_STRIDE) as usize;
            b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let (cmd, res) = if quiet {
            self.cmd_winq[cols - 1].as_ref().unwrap()
        } else if log {
            self.elog.as_ref().unwrap().cmd_for(cols)
        } else {
            self.cmd_win[cols - 1].as_ref().unwrap()
        };
        let t = self.gpu.run(cmd)?;
        let res = *res;
        if ktrace() {
            self.ktrace_window(cols, pos, quiet, res);
        }
        if log {
            self.elog_read_window(cols);
        }
        self.win_last = (cols as u32, res);
        self.win_pos = pos;
        self.h_src = HSrc::Lost;
        self.commit = 0;
        self.awaiting = cols as u32;
        Ok(t)
    }
}
