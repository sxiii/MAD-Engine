# Notes: R3 draft-tree verification — NOT BUILT

Status: notes only, 2026-12-19. R3 is an open box in `TODO.md` (section R)
reopened 2026-12-16 by O1's measurement; this file only records what a web pass
(EAGLE-3-style trees) adds to it. The box itself owns the work.
**Status delta 2026-12-25 (IDEAS item 248):** PlateauTree (arXiv:2612.40521) prices this
note's three failure modes from the outside (uniform-width acceptance loss, the
write-then-repair conversion class, the per-branch GDN snapshot blocker); the design that
answers them is recorded in `patches/draft-tree-plateau.md`. R3's ship decision (default
off, closed on the 2026-12-22 sweep) stands; the plateau note is the referee a future
re-cut designs against, not a reason to reopen `--spec-tree`.

**Build progress (2026-12-19):** P0 landed (b922229 — `tree_verdict` + depth-mapped
draws in `spec/tree.rs`, parity test green); P1 landed (host wiring behind
`--spec-tree`, flag-off byte-identity gated by check.sh — `TreeVerdict` commit
path + rej bookings, `HSrc::Win` last column, `accept_path` + the step-buffer
commit mode/path/position words, `window_tree`, per-column PLE contexts and
penalty histories, draws-by-depth params, round-log tree fields). P2 landed and
**card-green** (the GDN/PLE parent map: `gdn_delta_win` per-column state
snapshots with parents `[—, 0, 0, 1]` + the commit-path walk, `gdn_conv_win` /
`ple_mix_win` / the fused `gdn_conv_ba` per-branch conv taps; the isolated
bit-gate `tests/tree_win.rs`). The card gates (step15) passed 6/6: `tree_gdn_vs_chain`
and `tree_ple_vs_chain` bit-identical along each branch, the `[0, 2]` conversion
commit path walk green, `window_vs_steps` 0 differing positions on F16 and Q8_0,
`mv_cols` bit-identical. The first run tripped on a test-side indexing bug (the
comparison read the chain buffer at the tree's column index), fixed in 751f5d9.
The tree path is dead code until P3, so flag-off stays bit-identical by
construction. Two findings recorded below at P2/P3.

**P3 built (2026-12-19, attention kernels)**: per-column attention is live —
prep/score/topk/sparse read the tree marker (word 13) and the per-column
positions from words 14–17 (`[0, 1, 1, 2]`), guarded `col < 4` (prefill has
more columns; its own pstep never sets the marker, and its prep grid stays 23
workgroups). The conversion fix-up is folded into `attn_prep` as workgroup 23
(window dispatch `[24, cols]`): it fires iff the step stream carries a `[0, 2]`
commit (word 3 = 1, word 2 = 2, path `[0, 2]`) and copies the alt's scratch K/V
into cell pos0+1, respecting the HOT ring and Q8_0. Two findings from the
kernel work: (1) **the pooled-block collision** — at pos0+1 ≡ 3 (mod 4)
columns 1 and 2 close the same pooled block b\*, and column 1 must keep
pooling it with d1's key (d2's branch scores against it) while column 2 must
score it with the *alt's* key; the fix is the alt's K/V + pooled block + raw
key in a 4 KiB scratch slot (`AttnScratch::tkv`), column 2 never writing the
ring, and the score kernels overriding the pooled read for column 2 at that
block (`pooled_x`). The alt's raw key goes through a volatile scratch reference
to keep the compiler from folding f32→f16→f32. (2) **word hygiene** — the step
buffer is not zeroed and prefill/pair/split use their own headers, so every
plain run now clears the tree marker before and the commit mode after
(`tree_words`), and the step buffer starts zeroed in both words; a plain step
keeps flush's word 3 through the run so the pending fix-up fires exactly once.
Sparse reads the alt's cell through a magic `SCRATCH_CELL` redirect. Gate: the
tree-attention bit test + `window_vs_steps` (chain invariance) — pending.

**P4 + the parity hunt (2026-12-19/20)**: the endpoint A/B landed (ff47adf) and
with it the tree end-to-end gate (8a2e7d4), which failed: the tree arm's tokens
diverge from the chain's at the first `[0, 2]` conversion. Fixed along the way:
the head's catch-up tokens and the conversion's stale ring slot (c39a698), and
the `[0, 2]` fix-up racing the new window's alt stash — the scratch double-
buffered by the `STEP_WIN_SLOT` parity (fb05f81). Then `MAD_STATE_TRACE`
(1f165f0, a763099, 9539f72, b2853e1, dded7cb): per-round per-cell K/V hashes,
the boundary cell's raw plane bytes, the step words and the stash slots as the
trunk read them. Two trace-side bugs first — the resident arena never writes the
stash (BUG#1: the resident `tkv` now aliases the window arena's, 1b832e3), and
the resident dump panicked picking an arena by address instead of containment
(b2853e1). The r3 trace then pinned the root cause: **the tree-stash slot was
shared by all ten attention layers.** `PrepArgs.tkv` is one `AttnScratch.tkv`
for every layer and the slot is `tkv + parity*4096` — no layer index — so each
layer's tree-window column 2 overwrote the previous layer's stash, and the next
window's fix-up copied the LAST layer's (c9, il 39) alt K/V / raw key / pooled
block into EVERY layer's cell. The evidence is decisive: at the first divergence
(committed 176) caches c0..c8's boundary cells, pooled block 43 and ring slot 7
all diverged while their K/V raw bytes were IDENTICAL across layers and matched
one stash entry — impossible for real per-layer weights — and c9's cell 175 was
the only one NOT diverging, because nothing overwrote its own stash last. GDN
states were clean throughout (the mixer is unaffected); the later divergence
segments were propagation of the wrong cells. The matvec `cols=4` hypothesis
was a dead end — exonerated by the same finding.

**The fix (6595498)**: one `TKV_LAYER_BYTES` (8 KiB, two parity slots) region
PER attention layer. `build.rs` scales the scratch entry by the attention-layer
count (10 × 8 KiB; the window arena ×4 columns = 320 KiB, negligible), and the
recorders take the layer's base (`tkv + attn_i * TKV_LAYER_BYTES`) — threaded
through `record` / `record_cols` / `record_cols_seqs` and computed per layer in
`decode/window.rs` and `decode/step.rs` (the fix-up can land on a plain step,
whose `v[18]` carries the last tree window's parity, so the plain path needs the
per-layer base too). The kernel is unchanged: the in-slot layout, the parity
flip and the fix-up gates are all correct — the collision was cross-LAYER within
one submission, which the two-slot design never covered. Tree and split/pair are
mutually exclusive (`window_tree` passes no split), so one region per layer
suffices. The trace dump is now per-layer (10 × 2 slots × K/Q8V/raw-key).
**Follow-up (b062546)**: the scaling first reached only the resident layout —
`Scratch::alloc` (the verify-window arena and the `text_buffers` budget) still
laid out with the unscaled bytes, so the window's tkv entry was 4 × 8 KiB while
the bases reach 80 KiB: layers 4–9's column-2 stashes spilled into the next
window-arena buffers (the MoeScratch logits), which every round's writes
clobber before the `[0, 2]` fix-up reads them back — garbage K/V into the cells,
NaN logits (the tree arm's warm-up died at pos 176). One `attn_scratch_bytes`
helper now scales the resident layout, the window arena and the budget alike.
Latent finding on the way: `attn_dense.comp` has no `SCRATCH_CELL`/tree
handling at all — fine today (dense = indexer-less models, never tree-tested),
must be fixed or asserted against before dense trees.

**Parity re-run green (2026-12-20, b062546 + 89bc823)**: step 17b — both
seeds' 128-token logs identical between the chain and tree arms (the tree did
not move tokens; warm-up passes on both arms now). Step 17d `MAD_STATE_TRACE`
re-run — every state segment identical at all common positions through the run
(chain-only/tree-only committed rows are commit granularity, not divergence;
8 `[0, 2]` conversions across the two seeds, all clean). The host gate
`spec_equals_plain` with `SPEC_TREE=1` still wants a text console (Wayland
skips it), then the P4 A/B decides. Bench numbers and the ship decision land
below.

**The gate and the A/B (2026-12-20)**: the text-console gate (step 17e)
passed — tree == plain across greedy / sampled / penalties, reason + copy,
forced rejections on. The P4 A/B (step 17, 5 seeds × 512 per class) then
failed its parity gate on the long class: 3 of 10 long rows produced different
tokens in the two arms (long80k s5, long128k s3, s4); every smoke / patch /
short row was identical. Step 17f re-ran the three rows against a plain server
with token logs: **chain == plain on all three — the tree moved the tokens**,
first at token 102 / 287 / 106 (nv 16 348 / 32 071 / 32 026), each right
behind a `[0, 2]` conversion (matching `rej1`, tree `acc 1` where chain
`acc 0`, then a different committed token). That is exactly the corner fb05f81
left open: it retired the pooled-block-staleness hypothesis only for nv ≤ 134,
where top-k = 512 selects every block; at nv > 512 top-k selects a subset, so
a stale pooled key can change the selection and the alt column's attention
with it. The fix-up's repair (ring slot + re-pool of the closing block) is
evidently incomplete for the indexer's subset selection — not root-caused
further, because the bench numbers below settle the box regardless.

**The bench says no**: median inside tok/s, tree against chain — long128k
267.0 vs 292.9 (−8.9 %), long80k 293.9 vs 327.2 (−10.2 %), qwen-patch 318.0
vs 329.8 (−3.6 %), copy 276.5 vs 302.8 (−8.7 %), reason 284.1 vs 313.9
(−9.5 %). The 4-column verify costs +13–16 % wall per round (trunk_wait 8 307
vs 7 221 µs on long80k; rounds 9.43 vs 8.15 ms) and the extra column never
buys more than ~2.5 % more tokens per round (2.664 vs 2.636 on long80k, 2.325
vs 2.274 on reason) — the tree loses even on the short prompts where the chain
is weakest, so the +3.54 % headroom theory is refuted on this card.

**The ship decision: default off, R3 closed with the measurement.** The tree
stays behind `--spec-tree` (off unless asked, needs `--spec 2`), documented
here as measured-slower on every class on the 7900 XTX and with a known
long-class parity bug (nv > 512, the fb05f81 corner) that must be root-caused
before the flag is ever enabled by default or class-gated. No class gating:
there is no class where the tree wins. The Sequoia-style fallback the risks
section described is what landed: the headroom stays on the books, unreclaimed.

## The number already in hand (O1, 2026-12-16)

- 3,508 MTP rounds over copy / long / reason / qwen-patch, 5 seeds × 512:
  699 draft-1 rejections (19.9 %), 43.3 % of them landing on the head's own
  second candidate → a `[id, d1, d1', d2]` window commits **+3.54 %** tokens
  per round (copy +5.04, reason +3.83, qwen-patch +2.59, long +1.84 %).
- The headroom follows draft-1 rejections: it pays where the chain is weakest —
  the short prompts. `tools/tree-headroom.py` recomputes it from any round log.

## What the external literature adds

- EAGLE-3's tree attention verifies a whole draft tree in one pass with a
  tree mask; the accept step walks the tree, not a chain. The acceptance
  distributions there (2–3× over chain at equal draft cost) match O1's shape:
  the value is in the *second candidate at a rejected position*, which is
  exactly what O1 measured.
- Nothing external changes the two obstacles the records already name:
  1. tree verification needs the TreeWY form of the window;
  2. the GDN state commits the accepted prefix lazily without snapshots — a
     tree commits per branch.

## First steps if the box is picked up (measurement, not mechanism)

1. The round log already carries `alt1` and `rej1` (since O1). Before any
   mechanism: count from the existing four-workload logs how the conversions
   split by *column position* inside the window — a tree pays most where the
   rejection is early (deep columns are cheap to cut).
2. Cost model before build: the tree window is 2–3 columns wide in the worst
   case; Z1's 4th column is ≈ 1.33 ms today. A `[id, d1, d1', d2]` window that
   converts +3.5 % of rounds must not pay more than ≈ +2 % of the round; the
   `bench/s5_replay.py` pattern replays gates from logs offline.
3. Only then: TreeWY + per-branch GDN commit, behind `--spec-tree`, default
   off, `spec_equals_plain` as the gate (the tokens cannot move — the Rules).

## Verdict

The web adds no mechanism MAD has not weighed; it confirms the tree is the
right shape and that the first step is positional analysis of logs already on
disk. Do not build before 1–2 above.
## Prior-art addendum, 2026-12-19 (fifth web pass — Graft, arXiv:2605.20104)

Graft (May 2026) breaks the prune-vs-dense-tree tradeoff the other way: prune
marginal branches, then *graft retrieved tokens* into the positions pruning
opens, so coverage is recovered at near-zero cost. Training-free and lossless
by construction (the verifier is untouched — same exactness argument as
ReAnchor, IDEAS.md item 19). Up to +21.8 % over EAGLE-3 average on Qwen3-235B;
a preliminary section extends grafting to DFlash-style block drafting.

Why it matters here: R3 buys tokens/round by *widening* the window (more
columns → more unique experts, the MoE-Spec concern), while Graft buys them by
*refilling* a pruned/wide window from a retrieval source. They compose. Before
building either, the shared first move is step 1 above (positional analysis of
the O1 `alt1`/`rej1` logs): Graft only pays where the rejected position has a
predictable retrieved token, which the logs can bound without a card run.
Open question, not built: what retrieval source fires on the four bar workloads
(code prose, long-context needle) — if none does, Graft reduces to ReAnchor's
class and this note closes with it.

## Gate note, 2026-12-19 (sixth web pass — batch invariance on gfx1100)

Kintsugi-27B's released RDNA3 build shipped with a spec-decode bug that is this
box's future counterexample (professorpalmer/Kintsugi-27B issue #43): verify
batches above 16 rows switched kernel path, so a row inside a batch computed
differently from the same row alone — 35 of 49 identity cells failed on the RX
7900 XTX, and the shipped fix was one kernel for 2–48 rows plus turning the
non-batch-invariant MMA decode path off by default on RDNA3. R3 widens the
window with the tree, so its gate list must say explicitly: the MoE verify
dispatch (`MVR_DEDUP` grouping) and the GDN window kernel must stay
bit-identical across *column counts* — `spec_equals_plain` and
`window_vs_steps` at every tree width the box ships, not only the current
2–8. The cost model (step 2 above) should also count unique experts per column
count, the MoE-Spec diagnostic (IDEAS.md item 14), now that the shape question
has an external precedent.

Also from the same pass: `tools/tree-position.py` implements step 1 — it splits
the O1 conversion by the position that lost the round and reports the
position-2 draft-margin proxy for the alternative-candidate question. Run it on
the four-workload round logs as soon as the next card session writes them
(`tools/bench-b7.sh` already passes `--round-log`).

## Gate/cost addendum, 2026-12-19 (seventh web pass)

Two external shapes for R3's cost model and gate, from the Dec 2026 MoE-spec
literature:

- **LoopSeer** (arXiv:2612.10513) locks a *hardware-matched expert-load budget*
  on its draft forest: wide trees stall once expert loading outweighs accepted
  tokens, so the tree width is bounded by measured expert-load cost, not by
  drafter confidence. That is R3's gate shape in external form — the tree ships
  only at a width whose unique-expert count keeps the verify inside the round
  budget. With the sixth pass's batch-invariance note, R3's gate list now has
  both halves: shape-invariance across column counts *and* an expert-budget
  bound on the width.
- **The expert-bytes model** (arXiv:2610.34440) derives the best draft length
  as a monotone staircase in acceptance from bytes/bandwidth + fixed step time,
  and warns that dedup's margin is thin exactly in the 5–8-token band
  (measured bandwidth ratio r = 0.32–0.75 on other engines) — MAD's window is
  in that band. Step 2 of the cost model should use the staircase shape, and
  `tools/expert-bytes.py` (seventh pass) is its host-side reader: it fits the
  fixed term and effective bandwidth from the bench `per_window` dump, which
  are the two inputs the staircase needs. Run it on the O2 card session's
  output before choosing R3's tree widths.

## Cost-model addendum, 2026-12-19 (eighth web pass)

Two external pieces for step 2's cost model and for the width decision, from
the eighth sweep (IDEAS.md items 45, 47):

- **The speculation-bound theory** (arXiv:2609.22156, "The Limits of
  Speculation"): on a Qwen3-Coder + EAGLE-3 pairing, rejected candidates form
  a strict linear boundary in marginal-delta space, and the optimal budget is
  locally governed by ΔE[Cost]/ΔE[a] — marginal expert-load cost per unit of
  expected acceptance. With LoopSeer's budget lock and the expert-bytes
  staircase, that is the third independent shape for the same rule: the tree
  width is decided by measured marginal cost/progress, never by drafter
  confidence alone. MAD does not need the paper's Oracle — the round log
  (`tools/tree-position.py`) and the `per_window` dump (`tools/expert-bytes.py`)
  already carry both axes.
- **The Sequoia counterweight** (xyzzing/qwen-rdna3-optimization-ledger, same
  card, Strata lineage): tree verification was closed *without building* —
  hedge-rescue rate 0/10 (the drafter's runner-up never matched the target),
  and every topology measured 1.0000× linear at S=8, i.e. wider verify bought
  nothing and cost linearly. Their own guide's rule applies: the percentages
  do not transfer across drafters, the decision procedure does. MAD's O1 +3.5 %
  is measured on this drafter, so the counterweight does not close R3 — but it
  says exactly what the failure mode looks like, and step 1
  (`tools/tree-position.py`) is the measurement that tells which side of it MAD
  is on. Read the positional split before choosing any width, and let the
  unique-experts-per-width column (the R3 gate, above) price the linear part.

## Step 1 ran (2026-12-19 evening, host-only, on the day's round logs)

`tools/tree-position.py` on today's card-session spec-2 serving logs (the original O1 copy/reason
logs are gone from /tmp; this set covers long / long80k / long128k / qwen-patch on the current
build — four classes, two prompt-length regimes):

| log | MTP rounds | pos-1 rejects | `rej1 == alt1` | tokens/round |
| --- | --- | --- | --- | --- |
| long + long80k + qwen-patch | 2224 | 277 (12.5 %) | 129 (46.6 %) | **+2.15 %** |
| long128k + long (filler) | 2036 | 285 (14.0 %) | 160 (56.1 %) | **+3.09 %** |

The shape matches O1's +3.54 %: conversion ≈ half of the position-1 rejections, the longer-prompt
set converting at the higher rate. **Sequoia's failure mode (hedge-rescue 0/10) is absent on this
drafter** — the second candidate lands at 46.6 / 56.1 %, not 0/10.

Position 2 is a second, unpriced pool: 5.1–5.9 % of rounds stop at draft 2, and draft 2's margin
is weaker than draft 1's in 84/113 and 89/120 of them. The log did not carry the head's second
candidate at position 2, so the wide tree `[id, d1, d1', d2, d2']` could not be priced. **The host
half shipped the same evening**: `alt2`/`rej2` round-log fields (`Pick.alt` was already computed
for every draft position by the head kernel — only position 1 was booked), `check_log` rules
(`rej2` only on MTP rounds with `accepted == 1`), and `tree-position.py` reports the pos-2
conversion. The next card session's round logs price it; old logs degrade gracefully.

## Step 2: the cost model (host, from the O2 per-window log and I2's endpoint table)

- **Unique experts per width** (O2 `windows.jsonl`, Σ distinct over the 40 layers): 2col ≈ 510–543,
  3col ≈ 677–701, 4col ≈ 934 — ≈ +33 % per column, linear. Expert bytes 865–925 / 1153–1195 /
  ≈ 1591 MB/round → 0.9 / 1.2 / 1.65 ms at the 960 GB/s ceiling. **LoopSeer's budget lock is
  satisfied at 4 columns**: the byte term is 6.8–15.1 % of the round (the `expert-bytes.py` fit),
  and width does not blow the round budget.
- **The measured wall marginal per column is above the byte marginal**: trunk +680 µs (2→3col)
  and +1600 µs (3→4col, qwen-patch, n = 10) — the extra wall is compute / barriers / scheduling,
  not expert bytes. The staircase's bandwidth term is the cheap part here.
- **The endpoint price of widening is already measured — by I2**: the 4-column chain (depth 3)
  versus the 3-column chain nets +5.6 % (long80k) and +4.0 % (long128k) but **−4.1 % on
  qwen-patch** (acceptance collapse 79.7→66.1 %). The tree's `d1'` column is exactly the shape
  that avoids that collapse: it converts at 46–56 % of position-1 rejections without requiring
  d2/d3 acceptance, at the same 4-column width.

**Decision shape (the Sequoia decision procedure, applied)**: GO for a 4-column tree
`[id, d1, d1', d2]` gated per workload class — long-form code first (where I2's widening is net
positive and the conversion adds on top), short agent replies stay at depth 2 until an A/B says
otherwise. Gates: `spec_equals_plain` + `window_vs_steps` at every width shipped (the sixth
pass's batch-invariance rule), the expert-budget bound above, default off behind `--spec-tree`.
What remains before the mechanism: the pos-2 price (the `alt2` log, one card run) decides whether
the shipped shape is the 4-column tree or the wide one; TreeWY + per-branch GDN commit is the
build itself.

## Step 14 ran (2026-12-19 night): O1 reproduced exactly, the wide tree priced — build the 4-column tree

The O1-shaped run on the `alt2` build (four bar workloads, 5 seeds × 512, serving config,
`~/card-20261219/r3.*`):

- **O1 reproduced to the unit**: 3508 MTP rounds, 699 position-1 rejections (19.9 %), 303
  conversions (43.3 %) → **+3.54 %** committed tokens/round. The `alt1`/`rej1` fields are
  card-verified; the log-only change is safe (no hash mismatches, tok/s inside the baseline band,
  `check_log` green on every round).
- **The position-2 price, first time measurable**: 308 pos-2 rounds (8.8 % of MTP), 120 of them
  (39.0 %) land on draft 2's second candidate → **+1.40 %** more committed tokens/round for the
  wide `[id, d1, d1', d2, d2']` tree, on top of the pos-1 conversion (the two pools are disjoint
  round sets).

**Verdict: the build target is the 4-column tree `[id, d1, d1', d2]` (+3.54 %). The wide tree is
priced out**: its extra +1.40 % of tokens would buy one more column at the measured wall marginal
(+0.7…+1.6 ms ≈ +10…+20 % of the round) — a ratio no acceptance rate on these workloads repairs.
The 4-column tree's own width price is I2's depth-3 endpoint table (+5.6 / +4.0 % long-form,
−4.1 % patch replies), and the tree's conversion is the shape that does not depend on the
acceptance the chain lost — hence the per-class gating, long-form code first.

The mechanism (TreeWY + per-branch GDN commit, behind `--spec-tree`, default off) is the build;
the gates are `spec_equals_plain` + `window_vs_steps` at the shipped width and the expert-budget
bound (satisfied: 4-column unique experts ≈ 677–701, byte term ≈ 15 % of the round).

## Build decomposition, 2026-12-19 night — the 4-column tree, piece by piece

Read against the code, not the papers: `spec/accept.rs` (the accept rule and its draws),
`decode/window.rs` + `decode/commit.rs` (the window and the lazy commit), `gdn/record.rs` +
`kernels/inc/gdn_delta_win.glsl` (the state scan), `attn/record/cols.rs` (the column contract),
`decode/layout.rs` (the step buffer).

### The mechanism, from the code

- The window is `[id, d1..dn]`, `MAX_COLS = 4`, and 4-column windows already exist end to end
  (`window_vs_steps` covers 1..4 with forced rejections). Column c sits at position `word0 + c`
  — the whole pipeline assumes contiguous positions.
- GDN: `gdn_delta_win.glsl` carries the state row in registers (`vec4 s` per lane) and walks the
  columns in order — column i's update reads column i−1's `s`. The lazy commit re-derives the
  accepted prefix from the per-column conv outputs (`st_qkv`/`st_ba` stores, step word 2 = count).
  Per-column update arithmetic is identical to `gdn_delta.comp` — that is the bit-identity.
- Attention: "column c scores only the blocks complete at its position and attends only cells up
  to it, so each column is bit-identical to decoding the tokens one by one"; rejected columns'
  cells are rewritten before anything reads them.
- Accept: every column samples with its own draw; the generator moves on by the produced tokens
  only, rejected columns' draws handed back — the produced tokens use **the same draws, in the
  same order, as plain decoding** (`sampled_speculation_equals_plain_sampling` proves it on CPU).

The tree `[id, d1, d1', d2]` (column 2 = `Pick.alt`, already computed per position):
`t1 = samples[0]`; `d1 == t1` → the chain continues on columns 1 and 3 (`d2` vs `samples[1]`,
free token `samples[3]`) — column 2 idles; `d1 != t1` and `d1' == t1` → commit `t1` **and**
`samples[2]` (the distribution after `d1'` — the conversion, the +3.54 %); both wrong → commit
`t1` only. `d2`'s branch dies with `d1`. The committed token sequence equals the chain's token
by token — the tree converts rejections into tokens, it does not change the distribution.

**The decisive subtlety — draws by depth, not by column.** For the produced tokens to equal
plain's, produced token k must use plain's draw k. On the conversion branch the produced tokens
are `t1` (column 0's sample) and `samples[2]` — the second produced token must be sampled with
plain's *second* uniform. Column-indexed draws would give it uniform #2 (the third) and the stream
diverges: `spec_equals_plain` dies silently. The fix is host-side and pure: assign each column's
draw by its depth in the tree (column 0 → draw 0; columns 1 and 2 → draw 1; column 3 → draw 2);
`commit_draws(taken.len())` then returns exactly the unused ones. This is the one place the tree
can break the Rules, and it is provable on CPU before any kernel exists.

### The pieces (one per commit, each gated)

- **P0 — host, no behaviour change**: `tree_verdict` + depth-mapped draws in `spec/tree.rs`
  (new file; `accept.rs` was at its line limit), with
  the parity unit tests (the synthetic-target harness extended to the tree: tree speculation
  equals plain sampling for every seed; conversions counted). Dead code until P1; the rule-
  critical logic proven first. Gate: `check.sh`.
- **P1 — host wiring**: `--spec-tree` (Config + server arg, default off); tree draft assembly in
  `round.rs` (insert `alt1` between `d1` and `d2`); step-buffer words for per-column position
  offsets `[0, 1, 1, 2]` and the commit path (words 3–15 are free before `STEP_PLE = 256`);
  `accept(path)` in `commit.rs`; tree fields in the round log. Flag off → behaviour byte-
  identical. Gate: `check.sh` + the spec tests with the flag off.
- **P2 — GDN kernels (card)**: the parent map in `gdn_delta_win.glsl` — keep per-column `s`
  snapshots (`vec4`, register-cheap), column i's update reads `s_post[parent[i]]`; the chain's
  parent is `i−1`, so the chain's arithmetic order is untouched → bit-identical by construction.
  The commit phase walks the path list instead of `0..n`. Same parent map for `gdn_conv_win` and
  `ple_mix_win`. Gate: `window_vs_steps` + `mv_cols` (chain unchanged) + a new tree-window test
  (each column's `o` bit-identical to plain decoding along its branch).
- **P3 — attention kernels (card, the hard piece)**: per-column positions in score/topk/sparse/
  rope; and the KV-cell collision — `d1` and `d1'` share position p+1. `d1'` appends its K/V to
  a private scratch slot and reads itself there; `d2`'s path keeps reading `d1`'s intact cell
  (position-based masking already excludes the p+2 cell from `d1'`). Per-column (pos, slot)
  addressing through `attn_score_win` / `attn_topk*` / `attn_sparse` / promote. P1 finding:
  the conversion also needs a cell fix-up — after a `[0, 2]` commit, cell P+1 must hold `d1'`'s
  K/V, but the window wrote `d1`'s there (`d1'` went to the private scratch slot) and nothing
  rewrites it afterwards (the next window starts at P+2); the fix-up (copy scratch → cell P+1 at
  commit/flush, possibly folded into `attn_promote`) belongs to P3. Gate:
  `window_vs_steps` at every width + the tree-attention bit test + the sixth pass's
  batch-invariance rule (per-row arithmetic invariant across column counts).
- **P4 — endpoint (card)**: `round_profile` + bench A/B per class, long-form first. I2's table
  prices the 4-column width (+5.6 / +4.0 % long-form, −4.1 % patch replies for the depth-3
  chain); the tree's token profile is depth-2's plus the conversion, so the per-class verdict is
  an endpoint question, not a model question. Ship decision: default off, class-gated, or close.

### What does not change

MoE / router / expert kernels (columns are independent; the dedup grouping is column-agnostic),
`sample_max2` (the alt is already per position), the draft head, prefill, the PLE host half —
with one correction found in P1: PLE rows are content-hashed (token + the 2 previous tokens,
`ple.rs::mix`), so the tree gather must key each column on its own context; `fill` reads only the
last 2 history tokens, so the tree gather is done with history slices (`machine/gather.rs::
window_tree`: col 0 `seq[..pos0]`, cols 1/2 `seq[..pos0+1]`, col 3 `[id, d1]`) — no model-crate
change after all.
The expert budget holds: 4-column unique experts ≈ 934 (O2's qwen-patch windows), ≈ 1.65 ms of
bytes ≈ 20 % of the round — inside LoopSeer's lock at this width.

### Risks and the fallback

- P3 touches the most kernels; if the private-slot addressing cannot be made bit-clean, the tree
  cannot ship at all (the conversion needs `d1'` at p+1) — the fallback is closing the box with
  the measurement, Sequoia's way: the +3.54 % stays on the books as headroom, unreclaimed.
- The 4th column's wall marginal is compute, not bytes (step 2) — the endpoint may reject the
  patch class like I2 did; the answer is class gating, not a rebuild.
- The draw-by-depth rule is the silent-failure candidate; P0's parity tests are its gate.
- External data point (2026-12-20, IDEAS item 99): llama.cpp #33673 reports CUDA illegal memory
  accesses with `draft-mtp` at depth ≥ 2 on `qwen4exp` — the recurrent/PLE-conv state replay at
  `n_pend = n_max + 1` is the suspect class. Different backend (CUDA) and trigger (two slots,
  which MAD's one-sequence decoder does not have), but it is the same shape: deep speculation
  replaying recurrent state. It prices the R3 gates as load-bearing, not ceremony.

## Status delta, fifty-fourth pass (2026-12-25)

NInferno #1772 (IDEAS item 303) is the second outside pricing of the column-invariance
class this file's gate note (item 31's transfer) carries. Inkling 2's attention splits a
token's keys by a count derived from the call's columns and the card's SMs (16 parts at one
column, 3 at eight, a different sum shape in prefill), so under `--activations exact` a
token's bytes move with how many columns its call carries — 1–2 of 8 columns and 10–17 of
70 differing bit-for-bit versus the token's own call, on an op test inside their invariant
route profile. Their own reading names the three identities it breaks: the same request
alone vs beside others, a prompt prefilled whole vs behind a prefix-cache frontier, and —
directly this file's concern — "a speculative verify round would not give the bytes of the
decode steps it replaces". MAD's carry is unchanged and already in place: fixed column
specialisations (`NUM_COLS`, `TUNE_DELTA`), the `window_vs_steps` and `mv_cols`-at-1…=8
bit-gates that exist to catch exactly this class, and the gate note's rule that R3's
widened window must stay shape-invariant across column counts. #1772 adds no new gate —
it prices the existing one from outside, on a kernel that did not read its invariant
profile. The R3 ship decision (default off, closed on the 2026-12-22 sweep) stands.

## Status delta, fifty-fifth pass (2026-12-25)

llama.cpp #35693 (IDEAS item 312) is the third and fourth outside sighting of the
shape-invariance class this file's gate note (item 31's transfer, item 303's #1772) carries:
CPU flash attention answers the same prompt differently at temperature 0 when only the thread
count changes — the split-KV decode path divides KV rows into one slice per thread, so the
partial sums regroup with `-t` and the low bits move; the reporter's fixed-size 256-row slices
with a fixed merge order restore identical text at 4 and 8 threads, deterministically per
thread count. The class is identical to #1772's and item 31's: **a token's bytes must not depend
on the call shape that carries it** — and the reporter's own suspicion (split-KV grouping) is
the decode-side twin of R3's verify-round concern, since a verify round is exactly a decode
step re-carried in a different shape. MAD's carry is unchanged: single-stream Vulkan with
fixed-shape kernels per call, the `window_vs_steps`/`mv_cols`/`moe_cols` bit-gates, and the
gate note's rule that R3's widened window stays shape-invariant across column counts. No new
gate; the existing one is priced from outside a third time. The R3 ship decision (default off,
closed on the 2026-12-22 sweep) stands.

## Status delta, fifty-seventh pass (2026-12-25)

NInferno #1786 (IDEAS item 322) is an outside example of this file's shape-invariance invariant
*enforced by design* rather than broken: their Volta tensor-core tile reads all twenty GGUF block
formats straight into matrix fragments across four ≤8-column call shapes and one >32-column
chunked form, and states the invariant outright — "a token's bytes stay the same at every width of
a call" — with the whole-file compile (not relocatable) keeping the register cost predictable
(10–30 registers a thread). That is the same law the gate note (item 31's transfer) and the
#1772/#35693 sightings (items 303/312) price from outside, now from the enforcing side: a kernel
family that varies its arithmetic by call shape must prove the bytes do not move, and the cheapest
proof is the one #1786 ships — one fragment-fill path per format, widths varying only in how many
fragments a call carries. No new gate; the existing one gains an enforcement example beside its
three violation sightings. The R3 ship decision (default off, closed on the 2026-12-22 sweep)
stands.

## Status delta, sixty-second pass (2026-12-25)

Two outside prices on this file's tree-cost family, neither reopening the ship decision
(default off, closed on the 2026-12-22 sweep): **SpecFit** (IDEAS item 349, arXiv:2610.15417)
searches ancestor-closed draft subtrees by *predicted throughput* — committed tokens minus a
predicted per-layer expert-union cost — instead of acceptance length, on offloaded experts where
the tree's H2D cost is the bottleneck; the offload premise is declined on the VRAM-resident rule,
and the decision half is the adaptive-depth family I1/S3 closed. **EVICT** (IDEAS item 350, EMNLP
2026 Findings) truncates the draft tree before verification to a cost-effective prefix using
drafter signals plus an **offline-profiled verification cost** — lossless by construction, since
the target verifies whatever is kept. Its profiled-cost ingredient is the one piece worth keeping:
if a tree ever reopened (the long-class parity bug root-caused and the A/B rerun), the truncation
gate would want per-candidate verification cost, and the per-window unique-expert counts the built
expert log records (`ExpertIds::distinct`, `--expert-windows`) are exactly the input such a
profile is built from. No new gate; the existing closures stand.
