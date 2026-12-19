//! The accept rule of the tree window `[id, d1, d1', d2]` (TODO R3), apart from the decoder so it
//! can be tested on the CPU — the same standing as [`crate::spec::accept`]. The tree verifies the
//! head's second candidate at the rejected position beside the chain; the produced tokens are the
//! plain ones token for token (the parity test below is the box's gate on the host).
//!
//! The walk and the draws-by-depth rule are documented on [`tree_verdict`] and
//! [`tree_column_draws`]; the build decomposition is `patches/draft-tree-r3.md`.

use super::*;

/// The draws of the tree window `[id, d1, d1', d2]` (TODO R3), by **depth, not by column**: the
/// token produced at depth k must be sampled with the request's k-th uniform or the produced stream
/// stops equalling plain decoding (`spec_equals_plain` is the box's gate). Columns 1 and 2 are the
/// two candidates of one position (depth 1) and share its uniform; column 3 sits at depth 2. The
/// copy reads the three uniforms the walk can use; [`commit_draws`] hands back the unused ones.
pub fn tree_column_draws(rng: Option<&Mt19937>) -> [f64; 3] {
    let mut ahead = rng.cloned();
    let u = |a: &mut Option<Mt19937>| a.as_mut().map_or(0.0, |r| r.uniform());
    [u(&mut ahead), u(&mut ahead), u(&mut ahead)]
}

/// The accept rule of the tree window `[id, d1, d1', d2]` (TODO R3): `drafts` are the three drafted
/// tokens (`d1`, the head's second candidate `alt` at the same position, `d2` behind `d1`),
/// `samples[c]` the sample after column c (four of them, each with its [`tree_column_draws`] value).
/// The walk: `t1` settles position 1 — `d1` confirmed and the chain continues on `d2` (column 2
/// idles), or `alt` confirmed and column 2's sample becomes the next token (the conversion that
/// pays the tree), or neither and `t1` alone is committed. `d2`'s branch dies with `d1`. The
/// produced tokens are the plain ones token for token; `confirmed` counts the drafts the walk
/// confirmed (`alt` included), `rejected` the sample that differed from `d1` when it differed.
pub fn tree_verdict(drafts: &[u32], samples: &[u32], eog: &[u32]) -> Verdict {
    assert_eq!(drafts.len(), 3, "the tree drafts d1, alt, d2");
    assert_eq!(
        samples.len(),
        4,
        "one sample per column of [id, d1, d1', d2]"
    );
    let (d1, alt, d2) = (drafts[0], drafts[1], drafts[2]);
    let (t1, s1, s2, s3) = (samples[0], samples[1], samples[2], samples[3]);
    let e = |t: u32| eog.contains(&t);
    if t1 == d1 {
        let mut taken = vec![t1];
        if e(t1) {
            return Verdict {
                taken,
                confirmed: 1,
                rejected: None,
                eog: true,
            };
        }
        taken.push(s1);
        if s1 != d2 || e(s1) {
            return Verdict {
                taken,
                confirmed: 1 + (s1 == d2) as usize,
                rejected: (s1 != d2).then_some(s1),
                eog: e(s1),
            };
        }
        taken.push(s3);
        Verdict {
            taken,
            confirmed: 2,
            rejected: None,
            eog: e(s3),
        }
    } else {
        let mut taken = vec![t1];
        if e(t1) {
            return Verdict {
                taken,
                confirmed: 0,
                rejected: Some(t1),
                eog: true,
            };
        }
        if alt == t1 {
            taken.push(s2);
            return Verdict {
                taken,
                confirmed: 1,
                rejected: Some(t1),
                eog: e(s2),
            };
        }
        Verdict {
            taken,
            confirmed: 0,
            rejected: Some(t1),
            eog: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::accept::tests::{draft, plain, sample, target};

    /// The synthetic head as a pair: (first candidate, runner-up). Aligned (most positions): the
    /// first is the mode, the runner-up the second best. Wrong (every fifth position): the first is
    /// the wrong token, the runner-up the mode — the shape the conversion lives on (the trunk
    /// samples the mode, `alt` is the mode).
    fn draft2(seq: &[u32]) -> (u32, u32) {
        let p = target(seq);
        let mut order: Vec<usize> = (0..8).collect();
        order.sort_by(|&i, &j| p[j].total_cmp(&p[i]));
        let (mode, second) = (order[0] as u32, order[1] as u32);
        if seq.len().is_multiple_of(5) {
            ((mode + 1) % 7, mode)
        } else {
            (mode, second)
        }
    }

    /// The [`speculative`] loop with tree rounds `[id, d1, d1', d2]` while the room for three
    /// drafts lasts, and chain rounds of the remaining depth at the tail — the same cap keeps the
    /// sequence from overshooting `n`. Returns (sequence, rounds, confirmed, conversions).
    fn speculative_tree(seed: u32, n: usize) -> (Vec<u32>, usize, usize, usize) {
        let mut rng = Mt19937::new(seed);
        let mut seq = vec![3u32];
        let (mut rounds, mut confirmed, mut conv) = (0, 0, 0);
        while seq.len() - 1 < n && *seq.last().unwrap() != 7 {
            let left = n - (seq.len() - 1);
            if left >= 3 {
                let mut ctx = seq.clone();
                let (d1, alt) = draft2(&ctx);
                ctx.push(d1);
                let d2 = draft(&ctx);
                let draws = tree_column_draws(Some(&rng));
                let mut c1 = seq.clone();
                c1.push(d1);
                let mut c2 = seq.clone();
                c2.push(alt);
                let mut c3 = seq.clone();
                c3.extend_from_slice(&[d1, d2]);
                let samples = [
                    sample(&target(&seq), draws[0]),
                    sample(&target(&c1), draws[1]),
                    sample(&target(&c2), draws[1]),
                    sample(&target(&c3), draws[2]),
                ];
                let v = tree_verdict(&[d1, alt, d2], &samples, &[7]);
                // a conversion: d1 rejected, alt confirmed, column 2's sample became a token
                if v.taken.len() == 2
                    && v.confirmed == 1
                    && v.rejected.is_some()
                    && samples[0] != d1
                {
                    conv += 1;
                }
                commit_draws(Some(&mut rng), v.taken.len());
                seq.extend(&v.taken);
                rounds += 1;
                confirmed += v.confirmed;
            } else {
                let depth = left - 1;
                let mut drafts = Vec::new();
                let mut ctx = seq.clone();
                for _ in 0..depth {
                    let d = draft(&ctx);
                    drafts.push(d);
                    ctx.push(d);
                }
                let draws = column_draws(Some(&rng), depth + 1);
                let mut samples = Vec::new();
                let mut s = seq.clone();
                for c in 0..=depth {
                    if c > 0 {
                        s.push(drafts[c - 1]);
                    }
                    samples.push(sample(&target(&s), draws[c]));
                }
                let v = verdict(&drafts, &samples, &[7]);
                commit_draws(Some(&mut rng), v.taken.len());
                seq.extend(&v.taken);
                rounds += 1;
                confirmed += v.confirmed;
            }
        }
        (seq, rounds, confirmed, conv)
    }

    /// TODO R3 P0: the tree speculation produces exactly the plain sampled sequence for every seed —
    /// the draws by depth keep the produced tokens on plain's uniforms, wrong drafts and the
    /// conversion branch included — and the conversion branch actually fires.
    #[test]
    fn sampled_tree_speculation_equals_plain_sampling() {
        let (mut rounds, mut conv, mut produced) = (0, 0, 0);
        for seed in 1..=200 {
            let want = plain(seed, 64);
            let (got, r, _c, k) = speculative_tree(seed, 64);
            assert_eq!(got, want, "seed {seed}");
            rounds += r;
            conv += k;
            produced += got.len() - 1;
        }
        assert!(conv > rounds / 20, "{conv} conversions in {rounds} rounds");
        assert!(produced > rounds, "{produced} tokens in {rounds} rounds");
    }
}
