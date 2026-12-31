//! A round in its parts: what it drafts, its window, the accept rule (TODO MA3). A generation with
//! the decoder to itself runs them in one go (`solo.rs`); two that share a window run them side by
//! side (`spec/pair.rs`).

use super::*;

/// A round between [`Gen::round_begin`] and [`Gen::round_end`].
pub struct Round {
    pub(super) t_round: Instant,
    pub(super) id_last: u32,
    pub(super) pos0: usize,
    /// MTP drafts to ask for (0 with a suffix proposal, or when nothing may be drafted: the MTP
    /// cache still takes this position's cell when speculation is on).
    pub(super) n_mtp: usize,
    /// Most drafts this round verifies.
    pub(super) cap: usize,
    pub(super) full_two: bool,
    adaptive: adaptive::Choice,
    pub(super) proposal: Option<suffix::Proposal>,
    bridge_cap: usize,
    bridge_k: u8,
    dpol: Depth,
    /// Filled by [`Gen::round_window`].
    drafts: Vec<u32>,
    drafted: usize,
    pub(super) depth: usize,
    margins: Vec<f32>,
    /// MTP rounds: the head that proposed draft 1's second candidate (TODO O1), 0 when it had none
    /// or the round is not an MTP one.
    alt1: u32,
    /// MTP rounds: the head's second candidate at position 2 (TODO R3 step 1), 0 when it had none.
    alt2: u32,
    /// TODO R3: the round verified the tree window `[id, d1, d1', d2]` (drafts 1 and 2 are the
    /// window's columns 1 and 3, the head's second candidate of draft 1 is column 2).
    pub(super) tree: bool,
    pub(super) draft_s: f64,
    pub(super) gpu_us: f64,
}

/// What a round's window decodes ([`Gen::round_window`]).
pub struct Columns {
    pub toks: Vec<u32>,
    pub ples: Vec<f32>,
    pub params: Vec<SampleParams>,
}

impl<'a> Gen<'a> {
    /// Ends the rounds: the generation's time is booked.
    pub(super) fn rounds_done(&mut self) {
        self.st.gen_s = self.t_gen.elapsed().as_secs_f64();
        self.st.host = self.tl;
        self.phase = Phase::Done;
    }

    /// The start of a round: `None` when the generation is over (enough tokens, an end token, the
    /// request cancelled) — otherwise the checkpoint that is due inside the answer and what this
    /// round drafts. `most` = the most drafts the round may verify (a round that shares its window
    /// has fewer columns); `ckpt` = false: no checkpoint (the decoder's fields are another
    /// sequence's: the second one of a shared window takes its checkpoint when it is alone again).
    pub fn round_begin(
        &mut self,
        dec: &mut Decoder,
        most: usize,
        ckpt: bool,
    ) -> Result<Option<Round>> {
        assert_eq!(self.phase, Phase::Rounds);
        let (np, cfg, spec) = (self.np, self.cfg, self.spec);
        if self.seq.len() - np >= cfg.n || self.eog || self.cancelled || self.gone() {
            self.cancelled |= !(self.seq.len() - np >= cfg.n || self.eog);
            // Ignore small output caps when forecasting longer responses.
            if !self.private_side && cfg.n >= 256 {
                dec.expert_answer_length(self.produced());
            }
            self.rounds_done();
            return Ok(None);
        }
        let t_round = Instant::now();
        let pos0 = self.pos0;
        let id_last = self.seq[pos0];
        // ... and somewhere inside the answer: keep points there too
        if ckpt && cfg.ckpt_gen > 0 && pos0 - self.last_ck >= cfg.ckpt_gen {
            let t = Instant::now();
            checkpoint(dec, &mut self.st, pos0, spec.then_some(id_last), &self.keep)?;
            self.tl.ckpt_s += t.elapsed().as_secs_f64();
            self.last_ck = pos0;
        }
        let left = cfg.n - (self.seq.len() - np);
        let room = dec.ctx as usize - pos0;
        assert!(room > 0, "context full");
        let depth = cfg.depth.drafts().min(left - 1).min(room - 1).min(most);
        let mut r = Round {
            t_round,
            id_last,
            pos0,
            n_mtp: 0,
            cap: 0,
            full_two: false,
            adaptive: adaptive::Choice::Bypass,
            proposal: None,
            bridge_cap: most.min(dec.verify_cols() - 1).min(room - 1).min(left - 1),
            bridge_k: 0,
            dpol: cfg.depth,
            drafts: Vec::new(),
            drafted: 0,
            depth: 0,
            margins: Vec::new(),
            alt1: 0,
            alt2: 0,
            tree: false,
            draft_s: 0.0,
            gpu_us: 0.0,
        };
        if depth == 0 {
            return Ok(Some(r));
        }
        // TODO C3: a long enough earlier match proposes the drafts instead of the MTP block
        r.proposal = cfg.suffix.and_then(|pol| {
            self.region = pol.track(self.region, &self.seq[self.index.len()..]);
            self.index.feed(&self.seq[self.index.len()..]);
            let kmin = pol.min_k[self.region as usize]?;
            self.index
                .propose(r.bridge_cap)
                .filter(|p| p.k >= kmin)
                .filter(|p| {
                    !self.long_answers
                        || self.region != suffix::Region::Answer
                        || self.index.confirm_answer_match(p.k)
                })
        });
        r.dpol = cfg
            .suffix
            .map_or(cfg.depth, |p| p.depth(self.region, cfg.depth));
        r.cap = r
            .dpol
            .drafts()
            .min(MAX_COLS - 1)
            .min(left - 1)
            .min(room - 1)
            .min(most);
        // the online cap (Stats::adapt): stop asking for MTP drafts whose positions barely survive;
        // suffix proposals keep their own length, gated by the policy's minimum
        if r.dpol.is_adaptive() && r.proposal.is_none() {
            r.cap = r.cap.min(self.st.adapt.cap(r.cap));
        }
        // with a proposal the MTP cache still takes this position's cell (and the last window's
        // accepted columns), so that a later MTP round finds it level with the sequence
        r.n_mtp = if r.proposal.is_some() { 0 } else { r.cap };
        r.adaptive = self
            .adaptive
            .choose(r.n_mtp, self.region == suffix::Region::Call);
        if r.adaptive == adaptive::Choice::Short {
            // Reserve the one-draft round for MTP. A bridge would undo the backoff.
            r.n_mtp = 1;
            r.cap = 1;
            r.bridge_cap = 1;
        }
        Ok(Some(r))
    }

    /// Whether the round is a plain step in a generation of its own: nothing may be drafted.
    pub(super) fn plain(&self, r: &Round) -> bool {
        r.cap == 0 && r.proposal.is_none()
    }

    /// The round's window: the token to decode and the drafts behind it (`d` = what the MTP block
    /// drafted, [`Round::n_mtp`] of them), their PLE rows and sampler parameters.
    pub fn round_window(
        &mut self,
        r: &mut Round,
        d: &[crate::sample::Pick],
        hooks: &mut Hooks<'_>,
    ) -> Columns {
        let cfg = self.cfg;
        let mut t = Instant::now();
        let mut mg = [0f32; MAX_COLS - 1];
        let (mut drafts, drafted, n_margins, depth) = match r.proposal.as_ref() {
            Some(p) => {
                let n = p.tokens.len();
                self.st.suffix_rounds += 1;
                (p.tokens.clone(), n, 0, n)
            }
            None if r.cap == 0 => (Vec::new(), 0, 0, 0),
            None => {
                // MAD-FWSP: an empty pick (n = 0: the sampler saw no candidate, token = 0xFFFFFFFF)
                // is not a draft — feeding it to the window would embed an out-of-vocabulary row.
                let d: Vec<crate::sample::Pick> = d
                    .iter()
                    .filter(|o| o.n != 0 && o.token < crate::sample::N_VOCAB)
                    .copied()
                    .collect();
                let d: &[crate::sample::Pick] = &d;
                let drafts: Vec<u32> = d.iter().map(|o| o.token).collect();
                for (m, o) in mg.iter_mut().zip(d) {
                    *m = o.margin;
                }
                // TODO O1: draft 1's head second candidate (0 = none): the tree question is whether a
                // rejected draft 1 landed on it
                r.alt1 = match d.first() {
                    Some(o) if o.alt != u32::MAX => o.alt,
                    _ => 0,
                };
                r.alt2 = match d.get(1) {
                    Some(o) if o.alt != u32::MAX => o.alt,
                    _ => 0,
                };
                // a doubtful draft is not worth its window column
                let depth = r.dpol.verify(&mg[..d.len()]).min(r.cap);
                // TODO R3: the tree window [id, d1, d1', d2] (tree.rs) — only the full depth-2
                // round with a second candidate converts; every other round keeps the chain
                if let Some(td) = tree::tree_drafts(cfg.tree && r.cap == 2 && depth == 2, d) {
                    r.tree = true;
                    self.drafts_log.push((r.pos0 as u32, td.to_vec()));
                    (td.to_vec(), 3, 3, 3)
                } else {
                    self.drafts_log.push((r.pos0 as u32, drafts.clone()));
                    (drafts, r.cap, d.len(), depth)
                }
            }
        };
        drafts.truncate(depth);
        // Keep the existing suffix and margin choices. A bridge only extends
        // a complete MTP prefix in spare solo columns. Pair rounds allow one
        // draft, so they cannot qualify.
        if n_margins > 0
            && n_margins == depth
            && depth < r.bridge_cap
            && let Some(pol) = cfg.suffix
            && let Some(min_k) = pol.min_k[self.region as usize]
            && self.bridge
        {
            let stop = |t: &u32| cfg.eog.contains(t) || pol.marks.is_some_and(|m| m.contains(t));
            if !drafts.iter().any(stop)
                && let Some(p) = self.index.bridge(&drafts, min_k, r.bridge_cap)
            {
                drafts.extend(p.tokens.into_iter().take_while(|t| !stop(t)));
                if drafts.len() > depth {
                    r.bridge_k = p.k as u8;
                }
            }
        }
        let drafted = drafted + (drafts.len() - depth);
        let depth = drafts.len();
        if let Some(f) = hooks.tamper.as_mut()
            && !self.plain(r)
        {
            f(self.st.rounds, &mut drafts);
            assert_eq!(drafts.len(), depth);
        }
        self.tl.compare_s += lap(&mut t);
        // window [id_last, d_1..d_n]
        let mut toks = vec![r.id_last];
        toks.extend(&drafts);
        let mut ples = std::mem::take(&mut self.window_ple);
        // TODO R3: the tree's columns key their PLE rows on the tokens before them in the sequence,
        // not on the columns before them — d1' sits at d1's position, d2 follows d1
        if r.tree {
            gather::window_tree(self.w, &self.seq, r.pos0, &toks, &mut ples);
        } else {
            self.hints
                .window(self.w, &self.seq[..r.pos0], &toks, &mut ples);
        }
        let dp = lap(&mut t);
        self.st.ple_s += dp;
        self.tl.ple_s += dp;
        // one random draw per column from a copy of the stream; only the taken ones are consumed
        // column c samples the token after toks[c]: its penalty history ends with the drafts before it
        let params: Vec<SampleParams> = if r.tree {
            // TODO R3: the draws by depth and the histories on the sequence's tokens (tree.rs)
            self.tree_params(&drafts, hooks)
        } else {
            column_draws(hooks.rng.as_deref(), toks.len())
                .into_iter()
                .enumerate()
                .map(|(c, rnd)| with_hist(cfg.params, rnd, &self.seq, &drafts[..c]))
                .collect()
        };
        self.tl.params_s += lap(&mut t);
        (r.drafts, r.drafted, r.depth) = (drafts, drafted, depth);
        // the tree's margins repeat draft 1's for the column it shares its position with
        r.margins = if r.tree {
            vec![mg[0], mg[0], mg[1]]
        } else {
            mg[..n_margins].to_vec()
        };
        Columns { toks, ples, params }
    }

    /// The end of a round whose window gave `samples` (one per column of [`Gen::round_window`]):
    /// the accept rule, the sequence, the statistics, the token callback. `col0` = the round's first
    /// column in the decoder's last window; `second`: the columns are the second sequence's of a
    /// shared window ([`Decoder::pair_window`]). `trunk_s` / `gpu_us`: the window's wall seconds and
    /// GPU microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn round_end(
        &mut self,
        dec: &mut Decoder,
        r: Round,
        samples: &[u32],
        (col0, second): (u32, bool),
        trunk_s: f64,
        gpu_us: f64,
        hooks: &mut Hooks<'_>,
    ) -> Result<()> {
        let (np, cfg) = (self.np, self.cfg);
        let (depth, drafts) = (r.depth, &r.drafts);
        self.st.trunk_s += trunk_s;
        let mut t = Instant::now();
        let experts = dec.take_expert_ids();
        self.st.gpu_s += 1e-6 * (r.gpu_us + gpu_us);
        if self.seq.len() == np {
            self.st.first_s = self.t0.elapsed().as_secs_f64();
            if cfg.first_logits {
                self.first_logits = Some(dec.window_logits(col0)?);
            }
            lap(&mut t);
        }
        let source = match (&r.proposal, self.plain(&r)) {
            (Some(_), _) => DraftSource::Suffix,
            (None, true) => DraftSource::None,
            (None, false) if r.bridge_k > 0 => DraftSource::Bridge,
            (None, false) => DraftSource::Mtp,
        };
        // TODO R3: the tree round walks its own accept rule; it brings the commit path (the window
        // columns whose tokens joined the sequence) and its round-log rejections from the walk
        let (taken, confirmed, rejected, eog_hit, path, rej1, rej2) = if r.tree {
            let v = tree_verdict(drafts, samples, cfg.eog);
            (
                v.taken,
                v.confirmed,
                v.rejected,
                v.eog,
                Some(v.path),
                v.rej1,
                v.rej2,
            )
        } else {
            let v = verdict(drafts, samples, cfg.eog);
            let (rej1, rej2) = tree::chain_rej(&v, source);
            (v.taken, v.confirmed, v.rejected, v.eog, None, rej1, rej2)
        };
        for n in &mut self.st.drafted_at[..taken.len().min(depth)] {
            *n += 1;
        }
        for n in &mut self.st.accepted_at[..confirmed] {
            *n += 1;
        }
        // the online cap measures the same reached/confirmed counts, MTP rounds only
        if cfg.depth.is_adaptive() && source == DraftSource::Mtp {
            self.st.adapt.observe(taken.len().min(depth), confirmed);
        }
        // the shortlist is still the one the drafts came from: the ring takes new tokens below
        let short_miss = matches!(source, DraftSource::Mtp | DraftSource::Bridge)
            && confirmed < r.margins.len()
            && rejected.is_some_and(|tk| dec.in_shortlist(tk) == Some(false));
        self.st.short_miss += short_miss as usize;
        // MAD-FWSP: an out-of-vocabulary token here means the target sampler saw no candidate
        // (all logits NaN); fail cleanly instead of pushing it into the token stream.
        if let Some(&bad) = taken.iter().find(|&&t| t >= crate::sample::N_VOCAB) {
            return Err(gpu::Error::Missing(format!(
                "the target sampler produced no candidate (all logits NaN?); bad token {bad:#x} at pos {}",
                self.pos0
            )));
        }
        self.tl.compare_s += lap(&mut t);
        // columns that became part of the sequence: id_last and the confirmed drafts before the last
        // sample — on a tree round they are the commit path's columns, not a prefix (TODO R3)
        let n_cols = taken.len();
        assert!(!second || !r.tree, "a tree round does not share its window");
        if second {
            dec.pair_accept(n_cols as u32);
        } else if let Some(path) = &path {
            dec.accept_path(path);
        } else {
            dec.accept(n_cols as u32);
        }
        // the produced tokens used plain's first `n_cols` uniforms (the tree's draws are by depth)
        commit_draws(hooks.rng.as_deref_mut(), n_cols);
        if self.full_two.enabled {
            self.finish_full_two(&r, source, &taken, eog_hit);
        }
        if source == DraftSource::Mtp {
            self.adaptive.commit(r.adaptive, n_cols - 1);
            self.st.mtp_short += usize::from(r.adaptive == adaptive::Choice::Short);
            self.st.mtp_probes += usize::from(r.adaptive == adaptive::Choice::Probe);
        }
        if source == DraftSource::None {
            self.st.plain_steps += 1;
        } else {
            self.st.rounds += 1;
            self.st.drafted += depth;
            self.st.accepted += n_cols - 1;
        }
        if source == DraftSource::Suffix {
            self.st.suffix_accepted += n_cols - 1;
        }
        if source == DraftSource::Bridge {
            self.st.bridge_rounds += 1;
            self.st.bridge_drafted += depth - r.margins.len();
            self.st.bridge_accepted += (n_cols - 1).saturating_sub(r.margins.len());
        }
        self.eog = eog_hit;
        for &t in &taken {
            dec.shortlist_add(t);
        }
        self.seq.extend(&taken);
        dec.observe_experts(experts.as_ref(), n_cols, self.produced())?;
        self.pos0 += n_cols;
        self.tl.commit_s += lap(&mut t);
        if let Some(f) = hooks.on_tokens.as_mut() {
            self.cancelled = !f(&taken);
        }
        self.tl.stream_s += lap(&mut t);
        let round_s = r.t_round.elapsed().as_secs_f32();
        self.st.round_s.push(round_s);
        if cfg.round_log {
            self.st.log.push(RoundLog {
                pos: (self.pos0 - n_cols) as u32,
                source,
                drafted: r.drafted as u8,
                verified: depth as u8,
                accepted: (n_cols - 1) as u8,
                match_k: r.proposal.as_ref().map_or(r.bridge_k, |p| p.k as u8),
                region: (source != DraftSource::None)
                    .then_some(())
                    .and(cfg.suffix.map(|_| self.region)),
                margins: r.margins.clone(),
                short_miss,
                alt1: r.alt1,
                rej1,
                // the wide-tree pricing fields stay on the chain rounds (TODO R3)
                alt2: if r.tree { 0 } else { r.alt2 },
                rej2,
                tree: r.tree,
                draft_ms: (1e3 * r.draft_s) as f32,
                verify_ms: (1e3 * trunk_s) as f32,
                round_ms: 1e3 * round_s,
            });
        }
        if let Some(e) = experts {
            self.st.experts.push(ExpertRound {
                pos: (self.pos0 - n_cols) as u32,
                cols: e.cols as u8,
                taken: n_cols as u8,
                distinct: e.distinct(),
                trunk_s: trunk_s as f32,
                round_s,
            });
        }
        Ok(())
    }

    /// Books a draft call of `r`'s round that took `wall` seconds (`gpu_us` on the card).
    pub(super) fn drafted(&mut self, r: &mut Round, wall: f64, gpu_us: f64) {
        r.draft_s = wall;
        self.st.draft_s += wall;
        r.gpu_us += gpu_us;
    }

    pub(super) fn timeline(&mut self) -> &mut Timeline {
        &mut self.tl
    }
}

/// The seconds since the last call, booking the new now (the round's timing helper; the machine's
/// other parts reach it through [`super`]).
pub(super) fn lap(t: &mut Instant) -> f64 {
    let now = Instant::now();
    let d = (now - *t).as_secs_f64();
    *t = now;
    d
}
