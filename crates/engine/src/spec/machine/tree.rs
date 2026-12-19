//! The tree round's host wiring (TODO R3): what joins the window, the sampler parameters of its
//! columns and the chain round's log bookings — kept apart from [`super::round`] so that file stays
//! within its line budget. The accept rule itself is [`crate::spec::tree`].

use super::*;

/// The tree round's drafts `[d1, d1', d2]` (TODO R3): the head's second candidate of draft 1 joins
/// the window at draft 1's position, so a rejected draft 1 can still convert into two tokens.
/// `Some` only for a full depth-2 round (`enabled`) whose draft 1 has a second candidate; `None`
/// keeps the chain (a cut margin gate, the generation tail, no alt).
pub(super) fn tree_drafts(enabled: bool, d: &[crate::sample::Pick]) -> Option<[u32; 3]> {
    (enabled && d.len() >= 2 && d[0].alt != u32::MAX).then(|| [d[0].token, d[0].alt, d[1].token])
}

impl<'a> Gen<'a> {
    /// The tree window's sampler parameters: one draw per column, assigned by **depth, not by
    /// column** — produced token k must use plain's k-th uniform or the stream stops equalling
    /// plain decoding, so the two candidates of one position share its uniform (columns 1 and 2
    /// both draw `u[1]`). Each column's penalty history ends with the tokens before it in the
    /// sequence, not with the columns before it: `d1'` sits behind `id`, `d2` behind `d1`.
    pub(super) fn tree_params(&self, drafts: &[u32], hooks: &Hooks<'_>) -> Vec<SampleParams> {
        let u = tree_column_draws(hooks.rng.as_deref());
        let d12 = [drafts[0], drafts[2]];
        let hist: [&[u32]; 4] = [&[], &[drafts[0]], &[drafts[1]], &d12];
        [u[0], u[1], u[1], u[2]]
            .into_iter()
            .enumerate()
            .map(|(c, rnd)| with_hist(self.cfg.params, rnd, &self.seq, hist[c]))
            .collect()
    }
}

/// The chain round's round-log rejections (TODO O1 / R3 step 1): the token the trunk sampled when
/// draft 1 itself was rejected (`rej1 == alt1`: the tree would have converted), likewise draft 2
/// (`rej2 == alt2` prices the wide tree's conversion); 0 on every other round.
pub(super) fn chain_rej(v: &Verdict, source: DraftSource) -> (u32, u32) {
    let rej1 = if source == DraftSource::Mtp && v.taken.len() == 1 {
        v.rejected.unwrap_or(0)
    } else {
        0
    };
    let rej2 = if source == DraftSource::Mtp && v.taken.len() == 2 {
        v.rejected.unwrap_or(0)
    } else {
        0
    };
    (rej1, rej2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pick(token: u32, alt: u32) -> crate::sample::Pick {
        crate::sample::Pick {
            token,
            n: 1,
            margin: 0.5,
            alt,
        }
    }

    /// TODO R3 P1: the tree drafts join only on the full depth-2 round with a second candidate;
    /// every other shape keeps the chain.
    #[test]
    fn tree_drafts_need_the_full_round_and_a_second_candidate() {
        let d = [pick(5, 6), pick(7, 8)];
        assert_eq!(tree_drafts(true, &d), Some([5, 6, 7]));
        // a cut round, a tail round or a shared window: the chain
        assert_eq!(tree_drafts(false, &d), None);
        // draft 1 without a second candidate: the chain
        assert_eq!(tree_drafts(true, &[pick(5, u32::MAX), pick(7, 8)]), None);
        // a single draft: the chain
        assert_eq!(tree_drafts(true, &[pick(5, 6)]), None);
        // no drafts at all: the chain
        assert_eq!(tree_drafts(true, &[]), None);
    }

    /// The chain's log bookings: position 1's rejection on `rej1`, position 2's on `rej2`, nothing
    /// on a non-MTP round.
    #[test]
    fn chain_rejections_book_the_first_rejection_only() {
        let v = Verdict {
            taken: vec![1],
            confirmed: 0,
            rejected: Some(9),
            eog: false,
        };
        assert_eq!(chain_rej(&v, DraftSource::Mtp), (9, 0));
        let v = Verdict {
            taken: vec![1, 2],
            confirmed: 1,
            rejected: Some(9),
            eog: false,
        };
        assert_eq!(chain_rej(&v, DraftSource::Mtp), (0, 9));
        let v = Verdict {
            taken: vec![1, 2, 3],
            confirmed: 2,
            rejected: None,
            eog: false,
        };
        assert_eq!(chain_rej(&v, DraftSource::Mtp), (0, 0));
        assert_eq!(chain_rej(&v, DraftSource::None), (0, 0));
    }
}
