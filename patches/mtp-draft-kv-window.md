# MTP draft KV window (stew675 r626/PR #632's class, priced at IDEAS item 240)

Status: **design, not built, not gated.** Nothing here is tree code. It becomes tree code only
through the normal route: its own box in `TODO.md`, a switch beside the plain path, the parity
gates below, and a measured number.

**Status delta, 2026-12-25 (forty-fourth pass, IDEAS item 252):** stew675 r630 (06:17 UTC 12-25)
fixed fork issue #635 inside block 0014 — the same draft-KV-window block: with the overlapped KV
stage, **a second long prompt could be answered from the first one's stale pinned mirror** (the
mirror is filled when the spill boundary advances and never moves back; a prompt switch overwrites
the spilled cells without a slide). 21/24 correct where whole-KV and `LLAMA_KV_STAGE=0` get 24/24 —
the window arithmetic tested clean while the mirror was wrong, and the wrong answers looked normal.
The fix marks the mirror dirty when a batch writes below the spill boundary. Two consequences for
this note: the design below gains a named invalidation requirement (point 4), and the failure is
the **fifth independent sighting** of the submission-boundary-sensitive cached-state class (after
AR4's radv wedge, #33871's CUDA race, r626's graph-capture bug, #35848's Gen9.5 watchdog).

**Status delta, 2026-12-25 (forty-ninth pass, IDEAS item 279):** SelfRef/llama.cpp-rdna (an
RDNA3-only Vulkan fork on exactly MAD's card class) carries a measured rejection of
"Reapply `common: use full checkpoints for MTP rollback`": on their 7900 XTX the full-checkpoint
rollback path costs **−23 % prose / −24 % json and changes the greedy output** on a path supposed
to be lossless, while draft acceptance *rises* (53 % vs 44 %) — the rollback pays on every accepted
token. This is the first outside pricing of the rollback-granularity family against MAD's
checkpoint-cache rollback, and it sits beside the Crimson #25 restore-semantics read (IDEAS item
277). One design requirement joins the list below: **a rollback-path change is a distribution
change gated by output identity (greedy match against the plain path), not by acceptance —
acceptance can rise while the round loses.** The gate order below stands; output identity is read
first of all of them for anything that touches the rollback path.

**Status delta, 2026-12-25 (fifty-second pass, IDEAS item 297):** kindlingai/tessera #4473 fixes
two runner staging regressions — async staged uploads that were not tracked by the queue fence,
and bounded-KV slot-bias uploads that bypassed the staged path and went direct. The failure shape
is this class again: a bounded view over a cached state whose **upload path is not fenced or
routed** can answer from a mirror the fence does not know about. That is the **sixth independent
sighting** of the submission-boundary-sensitive cached-state class (after the forty-fourth pass's
five). MAD is one engine worker behind one queue with no multi-slot KV staging, so there is no
counterpart today; the sighting reinforces point 4's invalidation requirement for any future
draft-KV-window build — a bounded draft view must define its upload, fence and invalidation paths
together, not only its arithmetic.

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
3. **Invalidation on overwrite-without-slide is part of the design, not an implementation detail**
   (r630/#635's lesson, IDEAS item 252): any bounded draft view over a cached state must define
   what invalidates it when cells are overwritten without a slide — prompt switch, re-prefill,
   checkpoint rollback — because r630 shows the stale-mirror failure mode answers from the previous
   prompt while the window arithmetic itself tests clean. MAD's checkpoint cache and the window
   kernels' scratch are the exposed copies; `window_vs_steps` is the gate that catches a stale
   mirror, and the gate list below must not be read as sufficient without it.
4. The payoff is at depth: the current band (285–456 tok/s) is measured on workloads where the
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

## Status delta, fifty-fifth pass (2026-12-25)

The seventh sighting of the boundary-sensitive cached-state class (IDEAS item 308): stew675
r631 integrates PR #634 — a slot/state restore under `--kv-window` wrote the whole restored
extent into fresh VRAM instead of sliding the resident window first, so at the VRAM limit the
mapping was refused, the range guard refused the writes, and the restored sequence answered
with unwritten cells (14 refused writes / 28 error lines pre-fix on their repro; 0 and a
byte-identical restored prefix post-fix, restore 5.20 s → 0.18 s). The fix is the shape this
file's point 4 already demands of a bounded view: the restore slides the window exactly as the
next batch's `apply()` would, commits the padded steady footprint plus a slide reserve, and
the region layer pre-takes and refcounts the reserve per device. With #635/r630's stale mirror
(fifth sighting) and tessera #4473's staged-write fence (sixth), the rule now has seven
outside prices: **any path that writes or restores into a windowed/cached state must define
its own boundary arithmetic — slide, fence, reserve, or invalidate — or the state answers from
a copy the boundary does not know about.** MAD's exposed copies remain the checkpoint cache and
the window kernels' scratch (point 3); the engine's session-persistence surfaces (ckpt park/
ahead, seat fork) have no slot save/restore over a windowed KV view today, so there is no
counterpart to fix — the sighting stands as a design requirement for this patch's restore path
if it is ever built, beside the pending Crimson #25 restore read (item 277). No gate added.

## Status delta, fifty-sixth pass (2026-12-25)

The eighth sighting of the boundary-sensitive cached-state class (IDEAS item 314): llama.cpp
#35873 — under `--kv-unified` with several slots, a short request takes a long chat's slot, the
chat's next turn arrives before the short request starts, and the slot still holds the old cells,
so the prompt-cache restore finds no room (`state_read_meta: failed to find 40828 available
cells`); #30997's retry clears only *idle* slots, which the taken-over slot no longer is. The fix
clears a waiting slot before the restore retry when the new task shares under half its old prompt
(41K-token chat: 26.9 s → 1.4 s). The shape is the rule's eighth price: **the restore path meets
cached state its own accounting does not know about, and must define how to clear, slide or
reserve around it — or the restore fails on cells the boundary does not know about.** MAD's
multi-slot axis is absent by construction (one engine worker, one queue, one stream — no slot
takeover to fence), and the exposed copies remain the checkpoint cache and the window kernels'
scratch (point 3); the sighting stands as a design requirement beside the seventh, no gate added.

## Status delta, fifty-eighth pass (2026-12-25)

The ninth sighting of the boundary-sensitive cached-state class (IDEAS item 327), and its first in
**crash form**: llama.cpp #35876 — `lfm3`'s integrated-SWA cache answers `Compute error. ret = -3`
once a single prefill crosses ~21–22K tokens, deterministically at the start of a batch boundary
(`off = 0`), identically on CPU and on Vulkan (a Maxwell), with the threshold moving under `-b`/`-ub`
(11×2048+1, 42×512+1) but never removable, the sliding-window KV itself tiny (1.95/4.0 GiB at
`-c 65536`) so not memory, and `--swa-full` failing even earlier, at the first batch boundary — the
reporter's own read points at the integrated-SWA handling when one prefill spans many ubatches. The
eight earlier prices (items 308/314 and this file's fifth–eighth) answered from cells, a mirror or a
mapping the boundary arithmetic did not know about; this one **ends at the boundary itself** — a path
that spans a cache boundary across batch boundaries without defining the arithmetic dies in a hard
compute error instead of answering a wrong token. The architecture is not MAD's (lfm3's integrated
SWA + shortconv `l_cache`, not qwen4exp's tiered cache + GDN state) and the backends are not MAD's
(CPU + Maxwell), but the axis is: MAD's tiered K/V cache (T2) and window kernels are the same class
of path, and MAD polices their **answer side** with the `window_vs_steps`/`mv_cols` bit-gates while
the **crash side** rests on the per-shape censuses and the parity suite alone. The sighting stands
as a design requirement beside the eighth — any path that spans a windowed/cached state across
batch boundaries must define the boundary arithmetic or it fails there — no gate added, no code.

## Status delta, fifty-ninth pass (2026-12-25)

The **tenth sighting** of the boundary-sensitive cached-state class (IDEAS item 332): llama.cpp
#35879 — `server_prompt::get_reuse` clamps `pos_min_thold` to 0 when the prompt is shorter than
`n_swa`, and the live-state condition `pos_min < pos_min_thold` then reads `0 < 0` and is never
true, so the **live state is never accepted** and the reuse path falls back to the newest
checkpoint before the media/split boundary (a 973-token prompt with a 960-token shared prefix
reports `cached_tokens = 456`; a text-only 644-token prompt the same at Muse-Glimmer's
`n_swa = 2048`; the one-line extension `pos_min < pos_min_thold || (n_swa > 0 && pos_min == 0)`
restores 456 → 964/633 with answers unchanged). The rule's shape holds: **the reuse path meets
live cached state its own clamp arithmetic does not know about, and the checkpoint filter already
accepted `pos_min == 0` while the live-state check did not** — two acceptance rules for the same
boundary, disagreeing at the edge. MAD's counterpart surface is absent by construction on the
axis (one engine worker, one queue, one stream — no concurrent slots, no prompt-cache restore
over a windowed view), so the sighting stands as a design requirement beside the ninth, no gate
added.

Beside it, the class's **lifetime-side price** (IDEAS item 334): rdna-boosts r636 (block 0012) —
the `MUL_MAT_ID` sort/scatter fallback in the CUDA backend constructed stack-local per-expert
`src1_slice` views over transient pool buffers and the dense MMVQ launcher **registered them in
the Q8_1 activation cache**; the inserting node was skipped via `old_count`, so a later node's
invalidation walked the dead stack slot's `view_src` and faulted (SIGSEGV on the first forward
pass, gfx1201/ROCm), with a pointer-ABA false-hit risk across two `MUL_MAT_ID` nodes as the
silent half. The fix resolves and stores root/root-data identity **at insertion** while the
caller's tensor is live, and the invalidation never dereferences a cached `ggml_tensor *`. That
is the same family from the lifetime side: a cache entry that outlives the tensor it points at
answers from cells (here: addresses) the boundary does not know about. MAD carries no activation
cache — the hand-written Vulkan kernels' inputs are arena-owned buffers with kernel-declared
lifetimes — so there is no counterpart; the rule widens to: any cache that stores a view of
someone else's buffer must store the identity resolved at insertion, not the pointer.

## Status delta, sixty-eighth pass (2026-12-25)

The class's **lifetime side, second price** (IDEAS item 378): llama.cpp #30954 — RPC + Vulkan tensor
splitting (two Polaris10 workers, `-sm tensor`; layer splitting unaffected) reproducibly segfaults
the worker. `rpc_server::comm_allreduce()` submits a temporary reduction graph whose tensors belong
to the function-local `ggml_context_ptr`; the Vulkan backend records pointers to those temporary
tensors in its `unsynced_nodes_read`/`unsynced_nodes_written` dependency sets; the function returns
and frees the context; the next `ggml_vk_build_graph()` dependency check dereferences the dead
metadata. One synchronization call before the context dies fixes it. Same family as r636's
stack-local activation-cache views, from the other side of the same rule: a recorded pointer
outliving the buffer it points at. MAD carries neither axis — no RPC (one engine worker, one queue,
one device) and no graph dependency tracking on the hand-written Vulkan path — so the sighting
stands as the rule's widening beside r636's: a recorded dependency set must not outlive the context
that owns it. No gate added, no code.
