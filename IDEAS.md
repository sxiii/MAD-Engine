# IDEAS — the road to 600 tok/s (web survey of 2026-12-19)

A survey of what is out there (web + papers) for making Qwen4-35B-A3B faster on
this engine, checked line by line against the records (`TODO.md`,
`TODO-history.md`, `research/`) before anything was written down or built.
The honest headline: **the external landscape is almost fully absorbed already**
— sections I, O, N, D and Z of `TODO.md` are exactly this kind of survey, and
the records close most published tricks by measurement. What follows is what a
fresh web pass adds, what it confirms, and where the remaining distance to
600 tok/s actually lives.

## The arithmetic of 600

From `research/00` and B7 (`bench/results/B7-20261210-051932/`):

- round time is nearly prompt-independent: 7.7–8.4 ms; the spread between
  workloads (284.6 … 456.0 median) is draft acceptance, not kernel speed;
- the bandwidth ceiling with perfect acceptance is ≈ 740 tok/s; at the measured
  acceptances the physical bound is ≈ 440–500 for the current round shape;
- **600 tok/s needs both**: the round shorter (≈ 5 ms at today's tokens/round)
  *and* acceptance/depth better (trees, per-region depth), because no single
  lever left on the table is worth more than ≈ +5–10 % on its own.

## What the web pass found, and what the records say

| # | Idea (source) | Records say | Verdict / action |
| --- | --- | --- | --- |
| 1 | MTP / multi-token-prediction heads as the drafter (Qwen3-Next blog, HF docs, Unsloth guide) | Built and measured: MTP depth 2 + margins 0.5/1 is the serving config; the MTP update of 2026-12-07 moved copy 243 → 269 | built (M1) |
| 2 | Hybrid GDN + sparse attention speedups (Bojie Li, Skywork, "10× inference") | This engine *is* that architecture; the 10× is vs dense-attention transformers, not reachable further here | n/a |
| 3 | Speculation on fine-grained MoE beats prediction: verified tokens overlap in routing, few unique experts per window, L2/Infinity Cache absorbs co-routed experts (arXiv:2610.38981, cited in `research/04`) | The paper's own open step — "measure unique experts per window" — was never done on this machine. The aggregate half is answerable today from `--expert-heat` | **host half done this session** (below); per-window log = new open item |
| 4 | EAGLE-3-style draft trees, more candidates at weak positions (EAGLE-3 write-ups, spheron.network) | Measured headroom already in hand: O1 — a `[id, d1, d1', d2]` window commits +3.5 % more tokens/round on the four bar workloads; R3 is open with the number, blocked on TreeWY + per-branch GDN commit | open box R3 → `patches/` design note |
| 5 | Chunked/WY parallel delta-rule scans for GDN (flash-linear-attention, TreeWY papers) | Parked twice (section E, C1): bit-identity of window vs steps is the hard rule; the WY form changes arithmetic | parked; only the bit-exact Strata shape may ship → `patches/` |
| 6 | GDN kernel fusion for the ≤20K regime (Strata-0007 recipe via `research/12` §3c — 2D-grid a/b, conv+a/b fusion, split rec, out-norm occupancy; up to ≈ 2.5 ms/round at 20K, 38–42 % of `trunk_wait`) | The one concrete kernel project that survived triage (session note 2026-12-14, open lever 1); needs the card for its gates | **`patches/` design** (kernel work cannot be verified without the card) |
| 7 | int8-activation GEMV for 2–4-row verify (`v_dot4_i32_iu8`, Strata `gemv_q8x`, §3b) | Closed twice by measurement: K9 (prologue dominates), N3 (s8 dot at f16 rate) | closed — do not rebuild |
| 8 | Cross-layer expert warming dispatch into the Infinity Cache (PolyStrata / MoE-offloading write-ups) | Open box O2 — measure first. `--expert-heat` exists; no consumer existed | **host half done this session** (`tools/heat-report.py`): aggregate concentration is real (top-32/layer covers 47 % of picks) but neighbour-layer hot sets barely overlap (Jaccard 0.02–0.12) — a warming dispatch cannot guess the next layer's experts from this one's; it would have to read the router. This lowers O2's expected value but does not close it |
| 9 | Overlap draft submission with verify / pipeline the rounds (general spec-decoding tutorials, mlq.ai) | Measured dead: no host stall (9–27 µs of a round, `research/11`), and a second draft in its own submission was dropped (old 6.6) | closed |
| 10 | Adaptive/spec-scheduler depth control (SGLang/vLLM-style controllers) | Built (`--spec-adaptive`, I1) and measured: never fires where acceptance is healthy, ± 0.25 % noise; oracle headroom (+6.4 %) is not predictable from decision-time signals (S3) | closed by measurement |
| 11 | KV quantisation / tiered caches for long context (vLLM ROCm discussions) | Q8_0 KV shipped; tiered cache shipped (T2); int8 KV with rotation parked in X | parked (X) |
| 12 | Prefill: bigger chunks, fused WMMA expert GEMMs, block-major L3 (Carnelian, research/09) | Prefill is at ≈ 4.5K tok/s, target ≈ 6K; lever 3 documented, not decode-relevant for the 600 goal | rides lever 3 |
| 13 | Persistent kernels / megakernels (general RDNA3 lore) | P measured the ceiling: dispatch is 0.52–0.80 µs; a grid-wide spin barrier is forbidden by the rules | parked (X/P) |

## Done this session (safe, no engine behaviour change)

- **`tools/heat-report.py`** — the consumer `--expert-heat` never had. Runs the
  aggregate routing profile (any `heat.json`-shaped file) and reports per-layer
  concentration (top-K shares, effective expert count, participation ratio),
  resident-set coverage and neighbour-layer hot-set overlap. Numbers from the
  local 2,694-window profile: mean effective experts 135.8 of 256 per layer;
  resident top-32 covers 47.2 % of picks; neighbour Jaccard 0.016–0.123.
  Host-only, reads a file, touches no engine code. Feeds O2's decision.
- **`patches/`** — the two ideas that could break the engine if written wrong
  now live there as designs, not in the tree: the GDN fusion set (item 6) and
  the draft-tree verification (item 4). Neither is built; both carry their
  gates.

## What a card session should run, in order (the actual road)

1. **O2 first, cheaply**: `tools/heat-report.py` already says the aggregate is
   favourable but unpredictable across layers. The remaining question needs one
   server run with a per-window expert log (a few lines beside
   `decode/experts.rs`'s heat booking) + `--expert-heat`; the bar stays O2's
   (≥ 1 ms of routed load waits per window at 131072).
2. **GDN fusion set** (`patches/gdn-fusion-strata-0007.md`): the largest single
   kernel share left at ≤ 20K (38–42 % of `trunk_wait`); bit-exact-first, the
   `window_vs_steps` gate is the referee.
3. **R3 tree** (`patches/draft-tree-r3.md`): +3.5 % measured headroom, blocked
   on TreeWY and per-branch GDN commit — a project, not a patch.
4. **I2 / S5(c)**: depth 3 on code prose and the `long` acceptance gap — pure
   measurement runs that already have their scripts and replay tools.

None of these alone reaches 600; 2 + 3 together are the plausible path to
≈ 550–650 at the current round shape, and the records' own stop rule
(`TODO.md`, guide p.11) applies: measure the next bottleneck after each.
## Re-check pass, 2026-12-19 (second web sweep)

A second DuckDuckGo pass over "MoE speculative decoding 2026", "on-device MoE
self-speculation" and "MoE expert prefetching". Three items the first pass
did not have; all were checked against the rules in `TODO.md` before any
verdict:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 14 | **MoE-Spec — verification-time expert budgeting** (arXiv:2602.16052): cap the unique experts loaded per layer during tree verify, drop the long tail; +10–30 % over EAGLE-3 baselines | The paper's own abstract: it *drops* experts and "trades accuracy for further latency" — the output distribution changes. The engine rule is exact: "Speculation never changes the target distribution" (`TODO.md`, Rules). Unusable as-is. But its diagnostic premise — a bigger draft tree activates many more unique experts, and expert bandwidth is what eats the tree's speedup — is precisely the open question R3 and O2 need measured (unique experts per window). It raises O2's per-window-log item from "nice to have" to the measurement R3 must gate on | **not built**; folded into the R3/O2 row of the card-session list below |
| 15 | **MoE-SpAc — speculative utility estimator for expert demand** (NeurIPS 2026): track which experts will be needed, prefetch/partition workload accordingly | This is the router-reading variant that item 8's Jaccard result implied a warming dispatch would have to become. Same host-side data gap as O2 (needs per-window routing to evaluate); no engine change possible without it | **not built**; a candidate consumer of the same per-window expert log |
| 16 | **Self-speculative decoding for on-device MoE** (ACM, 2026-04): draft from fewer routed experts, confidence-gated verify depth | Both halves already exist here in stronger form: the drafter is the dense MTP block (draft step ≈ 0.5 ms, not expert-bound), and confidence-gated depth is `--spec-adaptive` (I1), closed by measurement (S3: oracle headroom is not predictable from decision-time signals) | closed — nothing to add |

Net effect of the re-check: no new shippable lever. The 600 plan is unchanged
(O2 per-window log → GDN fusion → R3 tree → I2/S5(c)); MoE-Spec adds a reason
R3's gate must count unique experts per window, not just tokens/round.

### Card-session list, amended

Item 1 (O2) below now also feeds R3: when the per-window expert log is added,
record **unique experts per window per layer** — the number that decides
whether an R3 tree (more columns → more unique experts) pays on this card at
all. The stop rule still applies after each step.
