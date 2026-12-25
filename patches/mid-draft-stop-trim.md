# Mid-draft stop-boundary trim (llama.cpp #32771's class, priced at IDEAS item 223)

Status: **design, not built, not gated.** Nothing here is tree code. It becomes tree code only
through the normal route: its own box in `TODO.md`, a switch beside the plain path, the parity
gates below, and a measured number.

Update 2026-12-25 (IDEAS item 241): #32771 **merged upstream in-window** — the class is no longer
an upstream PR in flight, and MAD's side of it is unchanged and still open. The merge changes
nothing about the gates below.

## The class

llama.cpp PR #32771 (server: "fix stale tokens in slot cache when generation stops inside an
accepted draft"): when several draft tokens are accepted at once and a stop condition fires
partway through the group, the whole group stays in the slot cache — the next request on the slot
starts from tokens the user never saw, and on hybrid/recurrent models that can force reprocessing
of a large part of the prompt. The PR trims the cache once per round after the stop check,
restoring cache parity between speculative and draftless requests.

## MAD's cross-check (2026-12-22, thirty-ninth pass)

Read against `crates/engine/src/spec/{accept.rs,machine.rs,machine/round.rs,machine/solo.rs,
session.rs}`, `crates/server/src/api/chat/sink.rs` and `crates/server/src/engine_worker/run.rs`:

1. **EOG is already cut.** `verdict()` / `tree_verdict()` stop `taken` at the first EOG token —
   nothing beyond an EOG is ever booked. The EOG half of the class is absent.
2. **A stop-string or client disconnect inside an accepted group is not.** In
   `machine/round.rs` (`self.seq.extend(&taken)` runs *before* `hooks.on_tokens(&taken)`, whose
   `false` return only sets `cancelled`), and identically in `machine/solo.rs`, the group's tail
   past the sink's stop boundary is already in `self.seq`. `machine.rs::finish()` books
   `sess.seq = self.seq.clone()` gated only on `!cut` (`cut` is the prefill-side external cancel),
   so the tail — up to the draft depth tokens the user never saw — lands in the session.
3. **The damage is bounded, not corrupting.** MAD's session is one live sequence plus checkpoints
   (`ckpt_every` prompt tokens, `ckpt_gen` generated tokens, plus the prompt-end checkpoint), and
   a request resumes from `seq`'s end only when its prompt contains all of it. A re-rendered
   assistant turn is trimmed, so the extra tokens drop out of the common prefix and the next
   request falls back to the latest checkpoint — a bounded re-decode, not wrong output. Two real
   costs remain:
   - the stats count the group's tail as generated (over-count ≤ depth per stopped request);
   - the MTP cache was kept in step with the whole group (`sess.spec`), so any commit-side trim
     must stay consistent with the checkpoint / MTP rollback machinery.

## Why this is a patch and not tree code

The fix changes engine-core commit semantics — the `OnTokens` contract, `finish()`'s booking, and
the interaction with the append-only MTP cache — and it owes the parity gates a run before it
ships. Writing it blind would risk exactly the session-state regressions the long-context and
needle suites exist to catch.

## Design A — boundary-aware hook + boundary checkpoint (the complete fix)

Change the streaming hook from "continue or not" to "continue, or stop after k tokens of this
group":

```rust
// crates/engine/src/spec.rs
pub enum Streamed {
    Continue,
    /// The consumer stopped after `k` tokens of the group it was handed (k <= group len).
    StopAt(usize),
}
pub type OnTokens<'a> = &'a mut dyn FnMut(&[u32]) -> Streamed;
```

In `machine/round.rs` (and the `solo.rs` twin), where the group is booked:

```rust
let group_start = self.pos0;          // before the extend
self.seq.extend(&taken);
self.pos0 += taken.len();
...
if let Some(f) = hooks.on_tokens.as_mut() {
    match f(&taken) {
        Streamed::Continue => {}
        Streamed::StopAt(k) => {
            let boundary = group_start + k;   // absolute position the consumer saw
            self.seq.truncate(boundary);
            self.pos0 = boundary;
            self.cancelled = true;
            // The decoder state and the MTP cache advanced past `boundary` with the group.
            // The session contract is "the decoder holds the state of seq[..fed]", so the
            // state must come back to the boundary: reuse the prefill-cancel shape at
            // machine.rs (~line 275), "the committed state at the cancel point becomes a
            // checkpoint":
            checkpoint(dec, &mut self.st, boundary as u32, mtp_at_boundary, &self.keep)?;
        }
    }
}
```

Server side (`engine_worker/run.rs`): the `on` closure returns `Streamed::StopAt(k)` where the
thinking tracker's `k` (or the sink's own stop boundary in the plain path) marks the cut; the
plain path needs the sink to report the in-group boundary, which `ChatSink::tokens` can compute
from `text.stopped()` + the visible delta length it already produces.

### Open questions (must be answered before this ships)

- **MTP rollback at an arbitrary position.** The MTP cache is append-only (TODO Q3);
  `checkpoint(dec, st, p, mtp, keep)` takes an `mtp` argument, so the machinery exists for
  prompt-end and `ckpt_gen` positions — whether an arbitrary mid-group position is supported is
  the first thing to verify. If not, Design A degrades to Design B for the MTP half.
- **`shortlist_add`** already saw the whole group; a shortlist entry for an unseen token is
  harmless (it only biases future sampling that never happens on this sequence) but should be
  noted in the box.
- **The suffix index / `plan.mark`** run at `finish()` on the trimmed seq — confirm the trimmed
  seq marks cleanly (the index is `Option` and only built with `cfg.suffix`).
- **`Generated.tokens`** becomes the visible stream exactly (stats over-count fixed for free).

## Design B — stats-only trim (the minimal variant)

Leave the engine's commit semantics alone; fix only the observable over-count: the server tracks
the visible token count (it already does for the budget path's `g.tokens.truncate`), and the
report counts that instead of `stats.predicted_n` on a sink-stopped finish. The session keeps the
bounded tail and the checkpoint fallback stays as-is. This is a server-report change, far smaller,
but it does not restore cache parity — it only stops the meter from over-counting. Ship-worthy
only with the same gates minus the session ones.

## Gates (before either design becomes tree code)

1. `spec_equals_plain` — the speculative and plain paths agree token-for-token.
2. **Stop-string parity** (the shape of #32771's own test): identical requests with a stop string
   set, with and without speculation (`--spec` off / MTP sidecar on), must leave the same session
   state — on master today about half of stop words differ on a hybrid model per the PR's report;
   MAD's equivalent: same next-request prompt-cache hit and same continuation output with and
   without speculation.
3. Long-context quality suite (`tools/long_quality.py` cohort) — the session-state change must
   not move a single quality number.
4. `cargo check --workspace` + `./check.sh` green; the engine runs only inside a
   `tools/card-cycle.sh` cycle.
5. Round-time A/B at 20K: expected ≈ 0 (the change is bookkeeping), but the R3 tree work will
   touch the same files — sequence this after the R3 box, not beside it.

## Priority

Low relative to the plan. The exposure is bounded (one group's tail per stopped request, recovered
by the checkpoint fallback), and the plan stands unchanged: **R3 tree → S5(c)**
(`patches/draft-tree-r3.md`). This item joins the session-state family next to TODO 7.0/7.6.