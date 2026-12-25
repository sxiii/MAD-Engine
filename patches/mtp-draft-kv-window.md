# MTP draft KV window (stew675 r626/PR #632's class, priced at IDEAS item 240)

Status: **design, not built, not gated.** Nothing here is tree code. It becomes tree code only
through the normal route: its own box in `TODO.md`, a switch beside the plain path, the parity
gates below, and a measured number.

## The class

stew675/llama-cpp-rdna-boosts r626 (2026-12-24, PR #632, block 0014) bounds the **drafter's KV by
a sliding window** on `qwen4exp` — exactly MAD's model family. The observation: at long contexts
the MTP/draft side carries a KV (or checkpoint-derived state) proportional to the prompt, while the
draft itself only ever looks back a few windows; the drafter's share of traffic and cache at depth
is therefore mostly dead weight. Upstream folds it default-on with a numerics-assurance note; on
llama.cpp the drafter is a separate graph, so bounding its cache does not touch the target's
arithmetic.

## What MAD would have to change

MAD's drafter is the dense MTP block over a checkpoint cache (`crates/engine/src/mtp35.rs`,
the `mtp_in`/`mtp_kv35` kernels, `crates/server/src/engine_worker.rs`'s round assembly). A draft
KV window here is **not** the trivial upstream shape:

1. The target's verify is exact (verify-every-draft), so any change here can only move *which
   tokens get drafted*, never what gets committed — the exactness rule is preserved by
   construction **only if** the draft window is a pure drafter-side input change. That must be
   proven, not assumed: the MTP block reads the checkpoint state, and a windowed view of that
   state is a different input than the full one.
2. The window boundary interacts with the GDN state: the checkpoint cache carries recurrent
   state, and the LW3 box's lesson (item 239's neighbours, `bench/results/LW3-*`) is that
   state-at-depth is the delicate part. A draft window that truncates state history is a
   distribution change on the draft side only — acceptable under the exactness rule, but it must
   be measured, not waved through.
3. The payoff is at depth: the current band (285–456 tok/s) is measured on workloads where the
   round is 7.7–8.4 ms and nearly prompt-independent (item 162's arithmetic). A draft KV window
   does **not** shorten the plain round; it only helps where the drafter's own read scales with
   context. Before building, `round_profile` must show the drafter's share at 80K/128K/240K —
   if it is inside noise, this is a null and the box closes at the premise check.

## Gates it must pass, in order

1. **Premise**: `round_profile` A/B at 80K/128K/240K showing the drafter-side share is worth
   more than its kernel cost (else: close the box, record the number).
2. **Draft-distribution gate**: teacher-forced top-1/KL of the windowed drafter vs the full-state
   drafter on the bench workloads — the acceptance number may move; it is reported, not hidden.
3. **`spec_equals_plain`**: committed tokens identical with and without speculation on every
   workload (the verifier is untouched; this proves the window stayed drafter-side).
4. **Endpoint A/B**: med tok/s on copy/long/reason/tool-call at 20K and one deep context, clocks
   pinned, `tools/card-cycle.sh`, repeat noisy results, per `bench/PROTOCOL.md`.
5. Default-off switch beside the plain path until the measured number says otherwise.

## What this is not

Not a KV-eviction idea for the **target** — the target's q8_0 KV ships full-window and the
eviction-seam family is closed by ReSink (arXiv:2612.32186, IDEAS item 242): evicting target KV
under retained recurrent state drives hybrids into repetition loops. This design bounds only the
drafter's view, never the target's committed state.
