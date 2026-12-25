# Design: the GDN window-kernel fusion set (Strata-0007 shape) — CLOSED, measured

Status: closed 2026-12-19 (card session). Pieces 1–2 were built and measured flat (verdict
addendum below; `docs/PROGRESS.md` Step 5b and piece-2 sections); pieces 3–4 closed by premise
check against MAD's own kernels. The design below is kept as written — the record of what was
planned, built, and measured.

Original status: design only, 2026-12-19, from `research/2026-12-11-kernel-tuning.md`
§3c and `research/2026-12-12-*` (open lever 1 of the 2026-12-14 session note).
No code here. This becomes tree code only kernel-by-kernel, each behind its
own switch, each bit-identical to the incumbent before it is measured.

## Why

At ≤ 20K the GDN family is the largest share of `trunk_wait` (38–42 %;
1,335 µs at 15K), and MAD records the conv, the delta rule, the gated norm and
the store copy as separate dispatches per GDN layer per window
(`crates/engine/src/gdn/record.rs`, `record_window` / `record_window_seqs`;
kernels `gdn_conv*`, `gdn_delta*`, `gdn_gnorm`). Strata's patch 0007 validated
the same fusion shape on RDNA3 in HIP: 100 % bit-exact, 279 tok/s peak. The
mechanisms transfer as shape, not code (HIP vs Vulkan GLSL).

## The four pieces, in the order to build them

1. **2D-grid beta/alpha product** (Strata: `grid(2*h_v, T) × 32`, 512
   workgroups over 96 CUs, no VGPR spill, 4.5× on the 30-layer a/b, 0.608 →
   0.135 ms). In MAD the a/b product is the `gdn_ba` matvec (labelled since
   `d16a813`). Sketch: map the 64-row product over a 2D grid so each workgroup
   owns one (head, row-block) pair instead of a flat sweep; same arithmetic
   order per row, so the bits cannot move. Q35's 128-float `ba` slot
   (`2c54b17`) keeps its stride.
2. **conv + a/b fusion into one launch** (Strata: −30 graph nodes, 0 bit
   diffs). In MAD: `gdn_conv_win` (61 lines) followed by the `gdn_ba` matvec;
   fusing removes one barrier and one round trip of the conv output through
   device memory. The conv output layout (`st_qkv` / `qkv` buffers, 8192 floats
   per column) is the contract — do not change it, only who writes it.
3. **Split rec kernel** (separate `red_kv` / `red_o`, −2 barriers per token)
   applied to `gdn_delta_win` (`kernels/inc/gdn_delta_win.glsl`, grid (4, 32),
   128 threads, rows in registers). The lazy-commit structure (one state read +
   write per layer and round, `n = min(step.v[2], 4)`) is invariant — the split
   only re-shapes the reductions inside a window.
4. **128-thread out-norm** (`gdn_gnorm`, Strata: −384 idle threads per
   workgroup, 4× occupancy). MAD's `norm` runs at `[32, 1, 1]`; the shape
   change is threads-per-row, the arithmetic per row is untouched.

## Rules this design is bound by

- **Bit-identity first.** Every piece keeps the same arithmetic order per row;
  `window_vs_steps` (F16 and Q8_0) and `mv_cols` must stay bit-identical. This
  is what separates the project from the WMMA attention variant that needed the
  KL gate and still did not ship.
- One piece per commit, each with the `MVR_Q4B`-style env switch, default off,
  plain path kept (`TODO.md`, Rules).
- No grid-wide spin barrier (guide p.7).
- Measurement after each piece: `round_profile --depths 19000 --prompt long`
  (the ≤20K regime, the target of this set) and once more at the serving depth
  (`--depths 262144 --prompt long250k`) to prove no regression at 240K, where
  GDN falls to ≈ 6 % of the window and the fusion could only lose.
- Expected payoff, from the records: up to ≈ 2.5 ms of a ≈ 7.8 ms round at
  20K — which is the difference between ≈ 300 and ≈ 450+ tok/s on the prose
  workloads at today's acceptance, i.e. one of the two legs of the 600 goal
  (`IDEAS.md`).

## What is deliberately not in this design

- The chunked/WY parallel scan (C1, section E): changes arithmetic, parked.
- Anything touching the state format or the commit rule (R1/R2 closed: state
  traffic is ≈ 4 % of a round).
- Q35 paths beyond keeping `2c54b17`'s strides intact.
## Harvest addendum, 2026-12-19 (third web pass — two candidate pieces, NOT BUILT)

From the `lxe/inference-optimization` technique corpus (cross-checked in
`IDEAS.md`, item 17). Both are bit-exact-or-nothing candidates for after
piece 3; neither has been run on this card, and both keep the rules above.

5. **Gate-scalar hoist** (corpus: `gdn-decode-decay-hoist-barrier-cut`,
   q4x/RTX 3090, GDN 5.39 → 4.60 ms at T=8): compute each token's `beta` and
   `decay` once per (head, column) in one thread and broadcast through LDS
   instead of recomputing the transcendentals per lane. **Check first:**
   MAD's `gate()` in `kernels/inc/gdn_delta_win.glsl` runs per thread over its
   owned (column, j) — q4x's win came from 127 of 128 threads recomputing the
   same scalar; if MAD's ownership already makes each `gate()` call unique,
   this piece is dead and should be dropped before any code. If it lives:
   same f32 `precise` arithmetic, same order, broadcast only — bits cannot
   move. The corpus also cut barriers per token 5 → 3 by giving the two block
   reductions separate buffers and skipping the trailing barrier on the last
   token; MAD's `subgroupAdd` reductions have no block barriers to cut, but
   the "skip the last token's work when no next token follows" shape may still
   apply to the `o` store.

6. **Non-temporal state store check** (corpus:
   `gdn-decode-one-token-nontemporal-state`, project-maya/gfx906: state store
   moved off L2 with glc/slc, 15.25 → 12.84 µs cold, −15.8 %, bit-exact):
   verify whether gfx1100 exposes an equivalent L2-bypass / streaming store
   hint for the GDN state write, and whether MAD's state footprint overruns
   L2 the way maya's 113 MB working set did. **Gate:** bit-identity plus a
   cold-run measurement; the corpus's own negative results (LDS staging +5.9 %,
   store-behind-commit +41 %, prefetch premise from a store-less
   microbenchmark) say every variant around the store must be measured, not
   assumed. Same stop rule as the rest of the set: if the ≤ 20K round does not
   move, the piece is dropped.

Deliberately excluded from this addendum, for the record: F16 state storage
(corpus `gdn-state-half-precision-storage-fp32-math`, error ≤ 1.1e-3 vs
reference) — lossy, violates the exactness rule, same class as the WMMA
attention variant above.

## Geometry addendum, 2026-12-19 (fifth web pass — check BEFORE the pieces)

From vLLM PR #60400 (tested on RDNA/gfx1201): the GDN register-resident state
tile on RDNA needs enough warps that the per-thread state slice stays under
the VGPR ceiling — vLLM's 2–4-warp candidates exceeded 256 VGPRs and spilled,
and the autotuner only picked 8 warps once warmup ran at the real shape.

MAD's analogue: `kernels/inc/gdn_delta_win.glsl` is 128 threads = 4 waves × 8
rows with state rows in registers, and `TUNE_DELTA` already specializes
`local_size_x` (with `ROWS` as a `constant_id`). The `window_ab` suite in
`tools/tune/manifest.tsv` (rule: `window`, i.e. window-vs-steps identity) is
the referee.

**Check (card session, before piece 1):** run the `TUNE_DELTA` sweep over the
local-size/ROWS grid on gfx1100 and record **VGPR and spill counts per
config**, not just timings — a faster-but-spilling config is a false win on
RDNA. If the currently shipped geometry spills, retuning it is a free change
with no arithmetic movement (same threads, same order per row), and it must
land *first* so the fusion pieces are measured against a non-spilling base.
This is the GDN-specific instance of item 18's occupancy knob (verify-pass
GEMV), sourced from IDEAS.md item 27.

## Evidence addendum, 2026-12-19 (seventh web pass — external confirmation)

Two independent sources found this pass confirm the patch's premise from the
other side of the stack (llama.cpp class, both on/beside gfx1100, same model):

- **HybridSpec** (arXiv:2611.04055) profiles a Qwen3.6-35B-A3B-class GDN-MoE
  target and measures verify time growing **71 % from length 4→16, almost
  entirely in GDN and MoE layers** (vs 4–6 % on a dense target) — the fusion
  set's thesis (verify time lives in GDN+MoE, so fusing GDN is the right
  target) with a measured external growth law. Their block-parallel accepted-
  state reconstruction (1.54–4.04× vs per-token defaults at lengths 4–16) is
  the shape MAD's window kernel + lazy commit already implement; the patch is
  not chasing a shape MAD lacks.
- **IdioticRemi/qwen-rdna3-exp** (llama.cpp profiling workspace, gfx1100) ships
  a fused GDN pre-ops kernel — q/k L2-norm + β sigmoid + gate softplus-mul
  *inside the scan launch* (−210 dispatches, 775 → 244 µs) — and a
  `gdn_mega_step` split into branchless N=1 + register-resident N=2..4 (74
  VGPRs, 0 spills). The mega-step split is MAD's window shape built elsewhere;
  the pre-op fusion is **piece 5 extended**: not only hoisting the gate
  transcendentals to one thread, but folding the q/k norms and the β sigmoid
  into the same launch. Same redundancy-check-first rule applies (the fold is
  only exact if every thread currently computes them identically — verify in
  the GLSL ownership map before writing it), and `window_vs_steps` still
  referees. Their standing `VGPR_SPILLS = 0` / `SCRATCH = 0` gate matches the
  geometry addendum above: MAD's `shaderstats.sh` already extracts the same
  numbers through RADV's null winsys, so run it on every fusion candidate.

## Evidence addendum, 2026-12-19 (eighth web pass)

Two more external rows for the patch's gate discipline, from the xyzzing
qwen-rdna3-optimization-ledger (same card, Strata lineage, ~85 paired
negatives):

- **"Kernel that wins in isolation measured −1.75 to −3.34 % end-to-end"** —
  their standing rule is that a component win against a baseline nobody runs is
  not a win; the fusion pieces must be judged at the endpoint, which is what
  this patch's B7/endpoint gates already require. The piece-level µs numbers
  are for ordering, never for shipping.
- **The phantom-writes trap**: their byte ledger "cleared" a fused-boundary bar
  only by pricing 30,720 B/entry of writes that never reach global memory on
  that deployment. Before any fusion piece is costed, its byte table must be
  checked against what the kernel actually moves on this stack (an intermediate
  that stays on-chip is not a global-memory byte). `tools/expert-bytes.py` is
  immune by construction (it prices routed reads only); the fusion pieces get
  the same rule by hand.

And one exactness reject recorded beside the parked F16-state variant:
**FastRebase** (arXiv:2612.28739) compresses the recurrent state to a hybrid
low-rank form online (67–87 % less state traffic) — "closely matching" is the
paper's own word; any state compression moves bits, so it cannot pass
`window_vs_steps` and joins the KL-gate-or-nothing class with item 22's
pre-scale form.

## Evidence addendum, 2026-12-19 (ninth web pass — the same idea shipped elsewhere, and how)

`stew675/llama-cpp-rdna-boosts` (MIT, HIP, gfx1100/gfx1151/gfx1201) shipped
**PR #534 / r538 (261215.021)**: eight bit-identical launch folds on the GDN
verify step with `--spec-type draft-mtp`, on Qwen4-35B-A3B and Flash-Next —
the same model class this patch targets. Read 2026-12-19 from
`patches/README.md` and `benchmarks/2026-12-15-pr534-gdn-verify.md`; nothing
run here.

**The fold list, mapped to this patch's pieces where one exists:**

1. direct conv reads the CONT window transposed and launches at the CONT —
   shape change only (piece 2's family: who writes the conv output);
2. tail store into the cache row — elides a store + a hop; **no MAD counterpart
   yet; candidate piece 7** (check `record_window`'s store copy first);
3. replay-row form reads the window straight from the cache row (history and
   window gathers elided) — **no MAD counterpart; candidate piece 8**;
4. F32 gate/beta rows + beta sigmoid in the conv launch — piece 5's extension
   (the seventh pass already extended piece 5 from IdioticRemi's pre-op fold);
5. output gated-norm scan reaching past the verify-width replay stores —
   piece 4's territory (out-norm shape);
6. Q8_0 merged gate/beta rows in the same launch — piece 5, quantised variant;
7./8. pending-input gather batch copied by the conv launch — gather elision,
   candidate piece 8's second half.

Every fold is a **launch-boundary move, not an arithmetic move** — the same
bit-identity rule this design is bound by, applied at dispatch granularity.

**The gate discipline this repo uses, which this patch should copy:**

- one commit per fold, each **bit-identical by construction**;
- each fold has a **default-on kill switch** and a **census counter**;
- a single **non-vacuity gate** (their `gate-gdn-verify-folds.sh`, gate 70):
  census > 0 on the default path, every switch drops its own count to 0,
  default == all-off text, width probes `maxdiff_vs_W8=0`, GPU-fault scan clean.
  MAD's equivalent: the `window_ab` suite plus a fold census in the record layer
  and one gate script that runs all folds on/off and diffs the texts.

**The numbers, with the counterweight.** Win: +3.5 % reproduced (2-GPU tensor
MTP-3, mean 207.2 vs 200.2 t/s); the contributor's single-card **gfx1100 claim
is +4–6 %** (archived campaign, not re-measured by the maintainer). Counter-
weight from the same repo's history: the earlier GDN fusion set (PR #444 → r465,
five patches, `research/04` §B13) was **not reproduced by their own maintainer**
(+1.3 % with MTP-3 on two R9700 against the claimed +2.6 % on a 7900 XTX). Two
shipped fusion campaigns on the same model class, one reproduced at +3.5 % and
one not — which is exactly why this patch's measurement rule (endpoint, B7
protocol, one piece per commit) stays, and why the expected payoff section
above keeps its "up to" hedge.

## Evidence addendum, 2026-12-19 (tenth web pass — an external verifier profile that matches the premise)

`abddba1313-art/qwen4-7900xt-strata-tuning` (third Strata-lineage ledger on this
chip, same model, RX 7900 XT) profiles its verify window at 47K, spec 4,
~14.9 ms/window (`STRATA_VERIFY_PROFILE=1`): **verify 12.7 + draft 2.1 + commit
0.07 ms**, and inside verify — trunk GEMM/recurrence/attention **5.2 ms**,
hyper-connections (norm+down+up) **2.38**, expert compute **2.26**, output head
0.87, routing 0.58. Their own conclusion after closing every knob-level switch:
the verifier's remaining value is **kernel-level fusion, estimated +3–4 %**.

Two readings for this patch. First, the shape matches: the trunk is the largest
slice on the third engine too, which is what this patch's 38–42 %-of-`trunk_wait`
premise (≤ 20K) claims from MAD's own B7 decomposition — the fusion target is
not MAD-specific. Second, the magnitude brackets it: their whole-verify fusion
estimate (+3–4 %) is the same order as MAD's GDN-slice share once the per-piece
gates pass, and their hyper-connection share (2.38 ms, second largest) is what
MAD's K5 fused mixers already absorbed — confirmation K5 was the right early
pick, and a warning that any fusion piece which re-opens hc arithmetic is
re-doing settled work. Design and gates unchanged; nothing built.

## Evidence addendum, 2026-12-19 (eleventh web pass — the transfer rule and the head-parity check)

Two eleventh-pass findings touch this patch's measurement protocol, not its design
(IDEAS.md items 65 and 69):

1. **A step-time gain is not a tok/s gain until a free-running bench reproduces it.**
   arXiv:2612.19754 ("When Step-Level Gains Vanish"), on a sibling GDN+MoE 35B-A3B
   class model, reports forced/teacher-forced step gains of +19.7 % with the
   free-running accepted length invariant and no holdout wall-time gain. Every
   fusion piece in this patch is a step-time project; the protocol already ends at
   the B7 free-running bench, and that ending is now load-bearing: a piece that
   passes its bit-exactness and `window_ab` gates but does not move the
   free-running median at unchanged acceptance is a rejected piece, whatever the
   profiler said.
2. **The output head is not a fusion target on this card.** MAD's head GEMV
   measures 533 µs against 0.417 GB (B2 profile, `research/00` weight table) =
   ≈ 81.5 % of the 960 GB/s spec — at or above the best externally reported tuned
   head on the same chip (Carnelian `STRATA_Q6_RDNA_WIDE`, 758 GB/s / 80.6 %,
   IDEAS item 65). No fusion piece of this patch should budget any of its
   remainder to the head; the remainder lives in the trunk, which is what this
   patch already claims.

Design, piece list and gates unchanged; nothing built.

## Evidence addendum, 2026-12-19 (thirteenth web pass — the register-resident thesis, externally stated)

Two thirteenth-pass findings (IDEAS.md items 79 and 81) touch this patch's evidence
series; neither changes the design, the piece list or the gates.

1. **The "fusemaxxed" shape is this patch's thesis, stated outside the Strata
   lineage.** The FLA fused-GDN work (Alcaide/Veitner write-up + PR, H100) merges
   kkt + solve + WY into a single kernel for the inference path so the solved
   coupling matrix `A` "is computed, solved, AND consumed for the WY computation
   entirely in registers. Zero HBM traffic for `A`" — 1.26–1.40× at short sequences
   where launch overhead and HBM traffic dominate, 1.11–1.12× geo-mean. MAD's
   decode window never builds an `A` (windows of ≤ 4 columns, no coupling solve),
   so nothing ports literally; what ports is the principle this patch already runs
   on — fewer launches, intermediates that never leave the register file — now with
   a second independent engine family measuring the same payoff direction on the
   same bottleneck class (HBM round trips + launch overhead at short T).
2. **The spill budget at T=1 now has three same-week citations.** The GDN-2/
   Flash-GDN2 Blackwell suite (item 78) and the sinference R9700 delta (item 81,
   "0-spill GDN T=1") both gate their GDN decode/draft kernels on the register and
   spill budget, beside this repo's own occupancy/spill discipline (items 56, 57,
   66). Piece 3 of this patch (split rec, −2 barriers per token) is the shape that
   buys VGPR headroom; the census-before-and-after rule (`tools/shaderstats.sh`,
   item 66's toolchain-bump gate) applies to it unchanged.

The similarity-transform exp-saving half of item 79 is **not** part of this patch:
it belongs to the F21 chunked prefill experiment (`xp_gdn_chunk`), which is a
number-format experiment already; the trick stacks a second arithmetic change on
it and is filed there with the f64-oracle-then-KL gate, one referee at a time.

Design and gates unchanged; nothing built.

## Evidence addendum, 2026-12-19 (fourteenth web pass — the spill-budget premise crosses kernel families)

One fourteenth-pass finding (IDEAS.md item 85) touches this patch's evidence series;
the design, the piece list and the gates are unchanged.

1. **The register/spill budget at decode now gates kernels outside the GDN family
   too.** sinference PR #58 (R9700, merged 12-19 16:23 UTC) ships its QSA
   block-indexer decode scorer at a stated **VGPR=72, Spill=0, 0 LDS, 0 workgroup
   barriers, W/SM=16** — the same census-before-and-after discipline (items 56, 57, 66)
   that governs this patch's pieces, applied to a different kernel family (the sparse
   indexer scorer, not the GDN window). With the thirteenth pass's three GDN citations
   (items 78, 81) this is the fourth same-week statement of the premise and the first
   from outside GDN: every decode-side kernel shipped this week on RDNA carries a
   stated register/spill budget. Piece 3 (split rec) keeps its VGPR-headroom premise
   unchanged; nothing ports literally (their scorer's instruction, `OpSDot`, is RDNA4-
   only, and MAD's own indexer geometry is already audited — IDEAS item 85).

Design and gates unchanged; nothing built.

## Verdict addendum, 2026-12-19 (card session — pieces 1–2 measured, the set closes)

- **Piece 1 (`MV_COLZ`, the 2D-grid beta/alpha product): measured flat.** 20K +0.8 % / 0.0 %
  (2 / 3 col), the gdn family flat, 240K back at base after the ≤256-row gate. The 64-row product's
  grid was never the bottleneck — MAD's ba product is ≈ 12 µs of a ≈ 7 ms round. Stays off by
  default. (PROGRESS.md, Step 5b verdict.)
- **Piece 2 (`GDN_CONV_BA`, conv+a/b in one launch, commit `55a7c8d`): bit-exact, census-exact,
  measured flat.** The fused kernel reproduces the skeleton's lane arithmetic per (row, column)
  (same unit decoder, same accumulator start, same xor tree, NCOL spec constant);
  `window_vs_steps` green at F16 and Q8_0 K/V with 0 differing positions; `gdn_ba` ×60 gone,
  `gdn_conv_ba` ×60, −30 dispatches per window, barriers unchanged; `shaderstats` 96 VGPRs /
  0 spills. The endpoint did not move: round wall +1.14 / +0.29 / +0.70 / −1.39 % (20K 2/3 col,
  240K 2/3 col), the fused launch against the pair it replaces mixed within noise, the gdn-family
  ablation flat. The design's own stop rule fires. Stays off by default; the conv body is a
  verbatim copy of `gdn_conv_win`'s and must mirror any future edit to it.
- **Pieces 3–4 close by premise check, no card time.** `gdn_delta_win` has no block barriers (its
  reductions are `subgroupAdd` only — no `barrier()`, no shared memory): split-rec's "−2 barriers
  per token" has no counterpart. `gdn_gnorm` already runs 128 threads per row (32 × 128, one head
  each) with no idle threads: Strata's "−384 idle threads, 4× occupancy" is Strata's, not MAD's —
  and MAD already carries gnorm-shape trials (`norm256/512/1024`) behind `GDN_WIN`.
- **What died is the transfer, not the gates.** The set's premise — graph-node overhead, barrier
  count, idle threads — does not transfer to MAD's pre-recorded window replay: two measured
  negatives and two premise failures. The external evidence series (ninth–fourteenth passes) stands
  as designed; the eighth pass's judging rule ("piece-level µs are for ordering, never for
  shipping; the endpoint is the referee") rejected a bit-exact, census-clean fold exactly as
  intended.
- **Where the GDN mass actually is** (labels per round at 18K/2col): qkvz 1384, out 1152,
  delta 1063, gnorm 571, conv 239, ba 11.5 µs; the family ablation's share ≈ 20 % of the round
  wall at ≤20K and ≈ 5 % at 240K. The remaining levers are kernel-body geometry —
  `tools/tune/`, `TUNE_DELTA` / `TUNE_GNORM`, the `window_ab` referee, the VGPR/spill census the
  geometry addendum asked for — which is a tuning project, not a fusion project.

## Geometry addendum, 2026-12-19 (the remaining lever, measured — the theme closes)

The set's verdict left one lever: kernel-body geometry (`TUNE_DELTA` / `TUNE_GNORM`, the
`window_ab` referee, the VGPR/spill census). It was run in full on the XTX
(`bench/results/KT-20261219` + step 7 endpoint profiles).

- **Census:** all 22 GDN window configs (shipped pair, preload, 16 delta shapes, 3 norm shapes)
  are 96 VGPRs / 0 spills / 16 waves per SIMD — the sweep is pure scheduling shape; nothing is a
  spilling false win.
- **Bits:** every one of the 19 shapes reproduced every output bit in both A/B processes
  (`check_delta`, 4,873,728 values per shape); the fastest qualifier passed `mv_cols` and
  `window_vs_steps` (Q8_0 K/V) with 0 differing positions.
- **Window:** pass rule qualified `32x2`, `32x8`, `128x2`, `256x2`; `64x2` (best 3-col, 1.46 %)
  was vetoed by its 1-column delta; all norm shapes vetoed by 1-column; `128x8` control −0.27 %
  (noise floor). Winner `256x2`: −1.26 / −1.34 % at 3 columns.
- **Endpoint:** `gdn_delta_win` −3…−4.8 % in all four cells, `gdn_gnorm` +5…+10 % in all four
  (unchanged kernel — unresolved interaction), round wall mixed inside its band (+0.74 / −0.20 /
  −0.30 / −0.63 %). The stop rule fires again: bit-exact, window-real, endpoint-flat.

The shipped geometry stays (128 × 8, grid `[4, 32, 1]`); `256x2` remains benchmark-only behind
`kernel-tuning`. With this, the whole `GDN_WIN` trial space is measured end to end and the GDN
theme closes: three measured negatives (MV_COLZ, GDN_CONV_BA, 256x2), each bit-exact, each
rejected by the endpoint referee. The remaining GDN mass would need kernel-body work with a
different premise, not launch fusion or workgroup geometry. (PROGRESS.md, geometry-sweep verdict.)

## Status delta, sixty-fourth pass (2026-12-25)

One outside price on this file's family, not reopening the closure: **SelfRef/exllamav3-rdna**
(IDEAS item 359, last push 12-06) is an exllamav3 fork for RDNA3 on **ROCm** carrying measured
gfx1100 tunings on the 7900 XTX — shared-input/sliced projection bundles as one launch (−3.7 %),
act/gnorm folded into the next matmul's input transform, and the GDN b/a projection's per-token
4-byte re-read of the 1 MB weight fixed to one packed pass (~34 → ~5 µs per call). The launch-
folding premise is the one this file's verdict already rejected on MAD's side (three bit-exact
negatives rejected by the endpoint referee, the trial space closed 2026-12-19, "piece-level µs are
for ordering, never for shipping; the endpoint is the referee"), and the b/a re-read buys nothing
here: MAD's own round mass table puts `ba` at 11.5 µs per round — the fork's win is priced against
upstream's kernel shape, which MAD never carried. The family stays open with Strata's recipe as the
one candidate and the referee unchanged; the backend difference (ROCm vs MAD's hand-written Vulkan)
keeps this a price, not a port. No new gate.

## Status delta, sixty-seventh pass (2026-12-25)

One more outside price on the GDN kernel family, again not reopening the closure: **llama.cpp
#35618** (open, 2026-12-23) — a `GATED_DELTA_NET` regression from #35036 that the NV compiler did not
fold when the reduction was written as scalar `subgroupAdd`s, fixed by switching to a **vector
`subgroupAdd`** (one subgroup reduction per token). The lesson is a codegen one, and MAD's side of
the same axis is already past it: `kernels/inc/rows_q8_0.glsl`'s `rows_walk()` — the row walk the
GDN output and `ssm_out` share — reduces each lane's block dot with an explicit five-step
`subgroupShuffleXor` tree into shared memory and lets one lane per row add the four wave sums, i.e.
the hand-written form of "one reduction per token" rather than a chain the backend compiler has to
reassemble; and MAD compiles Vulkan through shaderc/SPIR-V into RADV/ACO, so the NV-compiler-specific
folding failure has no counterpart here. No new gate, no candidate: the file's verdict stands (three
bit-exact negatives rejected by the endpoint referee, the trial space closed 2026-12-19), and the GDN
theme's remaining mass still needs kernel-body work with a different premise. (IDEAS item 375.)
