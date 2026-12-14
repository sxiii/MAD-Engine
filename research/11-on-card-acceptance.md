# 11 — On-card acceptance: the per-round host stall of the speculation loop

Written 2026-12-14 from reading source; **nothing was built or run**. Citations are at the current
master unless marked `rad:` (radiance, codeberg `StillDeadcode/radiance`, shallow clone of 2026-12-14,
read in full: `spec.md` §10 and `core/sched/advance.h`) or "derived" (my own arithmetic). The prior
audits of the decode path are [2026-12-12-local-decode.md](2026-12-12-local-decode.md) and
[2026-12-12-tier-and-submit.md](2026-12-12-tier-and-submit.md); this document is a design, not a
measurement.

## 0. The claim

radiance keeps speculation bookkeeping on the card so the host never blocks between passes:

> "Why on the card: every pass after a verify depends on how many drafts it accepted (the draft head
> continues from the accepted position, the next verify starts after it). Deciding that on the host
> costs a readback and a sync per step with the card idle. On the card it is a compare of a few
> integers per sequence, so the host can stage and issue every pass of a step, and the next step,
> before any of them runs." — `rad: core/sched/advance.h:1-8`

Its state is one device-resident `StepSlot` per sequence slot (`rad: advance.h:28-50`): where the
next verify starts (`ctx`), what it committed (`n_acc`, `acc`), the verify's input tokens (`tok[]`),
the draft head's continuation point (`head`). The accept step writes the slot; every later pass reads
it. `rad: spec.md:1359-1368`: acceptance is core sampler logic, per-position acceptance feeds a
head-depth controller that maximises expected tokens per measured step time.

## 1. Where this engine stalls today

One solo round (`crates/engine/src/spec/machine/solo.rs:9-26`):

```
round_begin   host: suffix proposal, depth cap (Depth::verify on margins)
dec.draft     GPU:  MTP drafts            → synchronous (Gpu::run waits, exec.rs:113-152)
round_window  host: PLE gather, per-column params, margin gate, drafts truncate
dec.window    GPU:  trunk verify window   → synchronous
samples       host: readback (window_out, window.rs:274-278)
round_end     host: verdict (accept.rs:28-49), dec.accept, seq.extend, shortlist_add,
              suffix feed, on_tokens callbacks, round_log
```

Two facts make the loop serial:

1. `Gpu::run` submits and then blocks on a fence (`wait_for_fences(&[fence], true, u64::MAX)`,
   `crates/gpu/src/exec.rs:113-152`). The polling primitive already exists — the wait loop checks
   `get_fence_status` (exec.rs:143) — it is simply never returned early.
2. The code relies on "the GPU is idle between steps (run waits for completion)" for unsafe access
   to the step buffers (`crates/engine/src/decode/window.rs:276`). This invariant is load-bearing:
   every `step.bytes_mut()` site assumes it.

So per round the card idles through: PLE gather + params (host), the readback sync, and the whole
`round_end` (verdict, commit bookkeeping, callbacks) before the next round's draft is even recorded.

**The verdict itself is the cheap part.** `accept::verdict` (accept.rs:28-49) is a pure integer
compare of the trunk's samples against the drafts — exactly radiance's "compare of a few integers".
The sampling draws stay host-side (`column_draws`, accept.rs:54-60) and acceptance never touches
them, so a device-side compare is bit-identical to the host's by construction (derived).

## 2. What is measurable today (stage 0, before any code)

The gap is already instrumented; no new code needed to size the prize:

- `--round-log FILE`: per round, `draft_ms` + `verify_ms` vs `round_ms`
  (`crates/engine/src/spec/stats.rs`, RoundLog fields). The difference is host work + sync.
- `Stats::host` timeline (`spec/timeline.rs:32-34`): `compare_s`, `commit_s`, `ple_s`, `params_s`
  per generation.
- B7 numbers (README): round medians 7.7-8.4 ms at 271-456 tok/s decode.

Gate for the whole project: the gap must be ≥ ~1 ms/round on the workloads that matter (copy and
tool-call especially, where acceptance is 92-96% and rounds are short). If it is not, stop here —
`--spec-adaptive` and `--mtp-q4k` (both 2026-12-14) attack the same rounds from the cost side and
are the cheaper lever.

## 3. The design, in three stages

### Stage 1 — async execution in the gpu crate

`Gpu::run_async(&Commands) -> Running` (submit, no wait) plus `Running::poll() -> bool` /
`Running::wait()`. The fence-polling loop of exec.rs:139-152 becomes the shared body. No engine
change yet; the existing suite is the gate (bit-identical, nothing overlaps yet). The value is the
primitive and the audit of invariant 2 below.

### Stage 2 — device acceptance, host as oracle

A compare kernel (new `kernels/` .comp, ~30 lines): per layer-slot, compare `samples[i]` against
`drafts[i]`, stop at the first mismatch or EOG, write `{confirmed, taken[]}` into a device
StepSlot (radiance's, minus the tree fields — this engine's drafters are chains: MTP and suffix).
`round_end` keeps computing the host verdict and asserts equality in tests; the device count is
what production reads. `Config::tamper` still works: it edits drafts host-side before the window,
and the device sees the same drafts. Gate: every spec test plus the B7 workloads token-identical.

### Stage 3 — pipelined rounds

The next round's draft depends only on `id_last` and `pos0` — both derivable from the device slot
(`ctx`, `head`). Record round N+1's draft and window from device-resident state while the host
processes round N's commit (seq, callbacks, shortlist, suffix feed — the suffix index may lag one
round; it is fed committed tokens only, spec/suffix.rs:4). Reconcile on the fence: if the device
verdict and the host's ever disagree (they cannot, §1), fall back to the host path and report.
`Decoder::draft` grows a device-anchor form of `id_last`/`pos0`; the pair window (pair.rs, shared
columns) stays un-pipelined at first.

Gate: B7 A/B on the XTX, expected payoff = the stage-0 gap.

## 4. Risks

- **Invariant 2** (window.rs:276): every `step.bytes_mut()` / `win_out` site must be re-audited
  against double-buffering or scoped waits. This is the bulk of stage 1's review.
- **RADV fences**: polling behaviour on Mesa is the reason the audits note "polling waits" as a
  setting; stage 1 must measure fence latency, not assume it.
- **Callbacks**: `on_tokens` streams tokens to the client as they are taken; pipelining must keep
  the order and the cancellation semantics (round_end's `cancelled` check).
- **Park / checkpoint**: `round_begin` can checkpoint mid-answer; a pipelined round must not
  checkpoint state the card still reads.

## 5. Stage-0 result (2026-12-14, RX 7900 XTX): the gate fails, the project stops here

Measured on the XTX with `bench-endpoint` (copy 1307 / long 19505 / reason 407, 5 seeds each),
server without the 2026-12-14 flags, `--round-log` on. Per MTP round (jq over the round log,
grouped by prompt):

| Workload | rounds | round_ms | draft_ms | verify_ms | gap_ms | gap % |
| --- | --- | --- | --- | --- | --- | --- |
| copy (1307) | 1120 | 7.492 | 0.718 | 6.765 | **0.009** | 0.1 |
| long (19505) | 219 | 7.806 | 0.760 | 7.037 | **0.009** | 0.1 |
| reason (407, short) | 26 | 8.383 | 0.890 | 7.466 | **0.027** | 0.3 |

`bench-endpoint`'s own per-round timeline agrees: of a 7.48 ms round, `draft_wait` 711 µs +
`trunk_wait` 6736 µs is the card, and every host phase together (ple 4.9, params 0.3, write 1.7,
sync 0.4, readback 10.1, compare 0.2, commit 0.2, stream 1.9 µs) is ≈ 20 µs.

**The gap is 0.1–0.3% against a 1 ms gate (§2). There is no host stall to hide.** The loop is
already GPU-bound; stages 1–3 are not worth their risk. Verdict: STOP, as §2 anticipated.

Two corrections to §1 and §3 fall out of the same data:

- `draft_wait` (0.71 ms, 9.5% of the round) is not expert-bound: eight experts at ~2.1 MB each
  over ~500 GB/s is ≈ 25 µs per draft (derived). It is the MTP attention over the context and
  `eh_proj`. So `--mtp-q4k` is a VRAM saving (~100 MB), not a speed lever here — the Strata recipe's
  +6–8% came from a drafter whose bytes were expert-dominated; this one's are not.
- `trunk_wait` (6.7–7.1 ms, ≈ 90%) is the verify window's trunk forward. That is the lever the
  data points at, and it is kernel work, not host work: radiance's WMMA split-K verify attention
  (`research/04` survey, §10) and hipfire's Q8X int8-activation verify GEMV are aimed exactly
  there. A separate design would be needed; this document's pipeline does not apply to it.

The same run with `--mtp-q4k --spec-adaptive --prefill-chunk 2048` showed no decode or prefill
change within noise (copy 303.4 vs 302.9 tok/s median, long TTFT 4264 vs 4266 ms): the adaptive
cap never fires at ~75% acceptance by design, and the repack is the VRAM saving above.

## 6. Closure

The stage-0 gate (§5) was measured on the XTX and fails by a factor of ~40: the host stall this
document was written to remove does not exist in this engine's loop. Stages 1–3 are cancelled; no
code was written for them, and none should be. The document stays as the record of why: the flow
analysis (§1), the design that would have been (§3), and the measurement that killed it (§5).

The lever the data points at instead — the verify window's `trunk_wait`, ≈ 90% of a round — is
kernel work (WMMA split-K verify attention, int8-activation verify GEMV) and deserves its own
design document if pursued.