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

## Third pass, 2026-12-19 (the technique-corpus harvest)

A third sweep went past papers into an engine-harvest corpus — `lxe/
inference-optimization` on GitHub, ~900 technique pages from real engines
(DSX, q4x, pocket-engine, project-maya, switchyard…), each with hardware,
measured deltas, negative results and confidence. Every candidate below was
checked against the records and against the current kernels before a verdict.

| # | Idea (corpus page) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 17 | **GDN decode micro-technique set** (`gdn-decode-decay-hoist-barrier-cut`, `gdn-decode-transposed-zero-barrier`, `gdn-decode-amd-gfx942-layouts`, `gdn-decode-one-token-nontemporal-state`, `gdn-decode-register-resident-state`): hoist the per-token gate scalars to one thread + LDS broadcast; split reduction buffers to cut barriers; wide per-thread column groups so reductions stay wave-local; non-temporal / L2-bypass state stores; state in registers with the gated norm fused in | The engine already has the two biggest ones: `kernels/inc/gdn_delta_win.glsl` reduces with `subgroupAdd` (wave-local, the gfx942 lesson) and the lazy commit does one state read + write per layer and round — stronger than any per-token snapshot scheme (so "skip the last rollback snapshot" has no counterpart here). Still open: (a) hoisting the gate transcendentals (`gate()` runs per thread; q4x measured a win where 127 of 128 threads recomputed — needs a redundancy check in MAD's column ownership first); (b) non-temporal state stores (gfx906 evidence −15.8 % cold; gfx1100 ISA support to verify); (c) F16 state storage — lossy, violates the exactness rule, excluded like the WMMA variant | **harvested into `patches/gdn-fusion-strata-0007.md`** as candidate pieces 5–6 with sources; not built |
| 18 | **Verify-pass expert GEMV tuning** (`verify-pass-expert-gemv-tuning`, DSX/MI325X: one k-unit in flight per wave for VGPR/occupancy; k-split output buffers zeroed inside the grouping kernel, removing a memset launch; batched LM head; router/activation-once prologue; 19.8 → 18.2 ms from the occupancy knob alone) | The engine's equivalent of the grouping is `MVR_DEDUP` (built, gated, TODO.md old-K rows); the batched LM head is inherent to the window verify. The two genuinely new knobs — the zero-in-grouping fuse and the k-units-per-wave occupancy cap — are kernel retunes with a card gate (the K9/N3 closures were about int8 activation, not occupancy) | recorded; a card-session candidate beside the fusion set; no code |
| 19 | **ReAnchor** (`reanchor-drafts-from-rejected-rows`: after a rejection, reuse the target's argmax at the rejected row and the already-projected drafter K/V to run extra drafter blocks anchored there; +13.4 % speed, verifier unchanged so greedy output is unchanged) | The engine's drafter is the dense MTP block over a checkpoint cache; a rejection rolls back to the checkpoint and the next window starts fresh. Whether the rejected row's MTP-side projections exist to be reused is a code question; whether the extra blocks pay is a card question. Exactness is preserved by construction (verifier untouched) | **new open box**, R3-adjacent (it is another way to buy accepted tokens/round without a full tree); not built |
| 20 | **Predictive expert prefetch** (`predictive-expert-prefetch`) plus project-maya's negative result: a GDN state prefetch across the MoE block cost +0.32 ms in 2/2 rounds, and its premise came from a microbenchmark that had omitted the state store | Independent negative evidence for O2-style warming without the per-window log, and a methodology warning the records already follow (premise from a measured in-engine number, not a copy) | supports O2's measure-first bar; no code |
| 21 | **Router bias / tail skip** (`router-bias-toward-resident-experts`, `route-tail-skip-missed-experts`): nudge the router toward resident experts or skip the routing tail | Both change which experts run or how they are weighted → the output distribution moves. Same exactness violation as MoE-Spec (item 14) | rejected — recorded, not built |

Net effect of the third pass: the corpus confirms the two open legs (GDN
fusion, draft-side tokens/round) and adds two sourced candidate pieces to the
GDN fusion design, one new occupancy knob for the card list, and one new
speculative box (ReAnchor). The 600 plan is unchanged:
**O2 per-window log → GDN fusion set → R3 tree → I2/S5(c)**, with ReAnchor
slotting in wherever R3's tree turns out not to pay.

### Card-session list, amended again

- The GDN fusion session should also try, after piece 3 (split rec): the gate
  hoist (piece 5 in the patch) and the non-temporal store check (piece 6) —
  both bit-exact-or-better, both gated by `window_vs_steps` like the rest.
- The verify-MoE session should measure `MVR_DEDUP`'s kernel with one k-unit
  per wave and the zero-in-grouping fuse before any new GEMV work.

## Fourth pass, 2026-12-19 (model-specific literature + the contest GDN report)

A fourth sweep went after this exact model's deployment literature and the
newest GDN kernel work. One genuinely new arithmetic candidate, one record
correction, three confirmations.

| # | Idea (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 22 | **MSInfer — GDN decode/prefill at the MLSys 2026 FlashInfer Contest** (arXiv:2607.16831): the shared algebraic simplification `out = qᵀ(gS) + δ(qᵀk)` replaces the second full dot against the *updated* state; V-splitting, warp-local reductions, cp.async staging; the lesson "decode was shape-dispatch, prefill was structural" | The engine's window kernel takes the output from the updated state (`o_r = (Σ s·q)/√128` after `s += k·d`, `kernels/inc/gdn_delta_win.glsl`), so the pre-scale form is new here. But it re-associates float additions → the bits move → `window_vs_steps` cannot referee it and the KL gate must. The V-split/warp-local half is already in the engine (`subgroupAdd`). The shape-dispatch lesson is the fusion set's own thesis | **`patches/gdn-prescale-form.md`** — design only; expected win modest at ≤4 columns (one reduction per column, not a bandwidth class); built after the fusion set or inside R3 |
| 23 | **Qwen4-35B-A3B on One H100** (arXiv:2612.17856): deployment study of this exact model on H100 NVL — vLLM+MTP 355 tok/s single user; MTP depth 2 beat 3 in every cell; KV precision changes decode by a few percent; prefix caching is a concurrency lever | Every finding confirms a config the engine already made: depth-2 MTP (M1), q8_0 KV shipped, single-user decode focus (the 600 goal is single-stream, so prefix caching and the NVFP4 pool are out of scope). The engine's ~456 peak / 285–370 stable is already above the H100 single-user number | confirmed — no new lever |
| 24 | **GSQ-RCO mixed-precision GGUF family** (HF `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, arXiv:2604.18556 / 2605.00649): per-tensor precision allocated by gradient search under a size budget; Q3_K (3.5 bpw) recommended, "no meaningful difference vs Q4_K_S" on their benchmarks | The routed experts are 17.45 GB of the 2.66 GB/token read; a Q3_K-family build would cut expert bytes per round and raise the physical ceiling — but it is a model change: new tensor types the `mvr_*` kernels do not all know, a quality decision the KL gate (and the user) must own, exactly the class QM/kt-xtx card gates judge | recorded; a card-session candidate *after* the kernel work, needs user decision — not an engine-code idea |
| 25 | **TokenSpeed** (lightseekorg, the H100 paper's third engine): speculative-decoding roadmap with EAGLE-Harness sampled-tree recursive rejection and a dense draft-prob chain rule for MTP/EAGLE3 step drafters | The dense chain rule is the engine's MTP path (built); the sampled tree is R3's class of problem, and TokenSpeed's own H100 cells show MTP not helping it — no reusable mechanism for gfx1100/Vulkan | recorded — R3-adjacent prior art, nothing to build |
| 26 | **L2 residency / persistence control** for expert warming (CUDA `l2PersistingCache`-style APIs surfaced while checking O2's cache ideas) | NVIDIA-only API class; gfx1100 under Vulkan exposes no user-set L2 residency. O2's warming question stays a real-cache measurement, not a cache-partitioning one | rejected — not available on this stack |

**Record correction (the per-window expert log).** The third pass wrote the
O2 gate as "a few lines beside `decode/experts.rs`'s heat booking" — the
machinery is already there: `ExpertLog` samples every Nth window, `round_end`
books it, and `ExpertRound` already carries `distinct[40]` per window
(`crates/engine/src/spec/stats.rs`, consumed by `bench --expert-every`). What
was missing is that bench only *aggregates* the series. **Done this session
(safe, bench example only):** `expert_json` now emits a `per_window` array —
taken, trunk/round µs, and the 40-layer distinct vector per sampled window,
in round order. Additive JSON key, no engine-library or kernel change, off
unless `--expert-every` is set. The server-side `--expert-heat` path still
writes only the aggregate; if O2's card run wants per-window data from the
server rather than the bench endpoint, that remains a small server-side task.

### Card-session list, amended (third time)

- Step 1 (O2) can now be run from the **bench endpoint** with `--expert-every`
  and read straight out of `per_window`; no code needed first. The server-side
  per-window dump is optional now.
- The GDN fusion session gains one more candidate *after* piece 6: the
  pre-scale output form (`patches/gdn-prescale-form.md`), with the f64-oracle
  + KL referee instead of bit-identity.
- New at the end of the list, not the start: the GSQ-RCO Q3_K build question
  (item 24) — user decision + KL gate, and it re-bases every bandwidth number
  in `research/00`, so it rides after the kernel work, not before.

The 600 plan is unchanged: **O2 per-window run (bench-ready now) → GDN fusion
set → R3 tree → I2/S5(c)**.

## Fifth pass, 2026-12-19 (RDNA geometry, Graft, FlashQLA, sglang prefill)

A fifth sweep aimed at what the previous four had not: RDNA-specific GDN
kernel geometry (vLLM's own gfx1100/gfx1201 work), the newest tree-construction
literature, the Qwen team's FlashQLA kernel write-ups, and sglang's Qwen3-Next
AMD tracking issue. One geometry lesson for the card list, one new R3-adjacent
prior art, two prefill-side notes that ride lever 3. Nothing shippable without
the card; the 600 plan is unchanged.

| # | Idea (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 27 | **RDNA GDN VGPR geometry lesson** (vLLM PR #60400, nemanjaudovic, Oct 2026, tested on R9700/gfx1201): the GDN state tile needs 8 warps on RDNA — with 2–4 warps it needs more than 256 VGPRs and spills; and autotuners must be warmed up at the real prefill shape, not a 64-token stub, or the winning config is never picked | The engine's window kernel is 128 threads = 4 waves × 8 rows with the state rows in registers (`kernels/inc/gdn_delta_win.glsl`), and there is already a `TUNE_DELTA` local-size specialization plus a `window_ab` suite in `tools/tune/manifest.tsv` with the `window` identity rule. The transferable lesson is exactly vLLM's: on RDNA the register-resident state geometry is the occupancy cliff, so any TUNE_DELTA sweep on this card must record VGPR/spill counts per config, not just times — a fast-but-spilling config is a false win. Same class as item 18's occupancy knob but GDN-specific | **recorded; appended to `patches/gdn-fusion-strata-0007.md`** as a geometry check to run *before* the fusion pieces (it retunes the existing kernel, changes no arithmetic, and the `window_ab` rule already referees it); card-gated, no code now |
| 28 | **Graft — prune-then-graft hybrid trees** (arXiv:2605.20104, May 2026): dynamic-depth pruning frees compute budget; retrieved tokens are grafted into the positions pruning opens, filling topological gaps at near-zero cost; training-free, lossless (verifier untouched → the output distribution is the target's); +21.8 % over EAGLE-3 average on Qwen3-235B, with a preliminary extension to DFlash-style block drafting | The engine's draft side is the dense MTP block over a window; O1's `[id, d1, d1', d2]` result is already "a second candidate at a rejected position". Graft's mechanism is a *source* of graft candidates (retrieval) rather than another drafter head, and its losslessness is by construction — the same exactness argument ReAnchor (item 19) has. Whether a retrieval source exists that fires on this workload (code prose, long-context needle) is the open question; it is a different bet than ReAnchor (re-anchor from the rejected row) and could compose with it | **new open box, R3-adjacent** (sits beside ReAnchor as the second "buy tokens/round without a full tree" candidate); noted in `patches/draft-tree-r3.md`; not built |
| 29 | **FlashQLA techniques for GDN** (Qwen team, MIT-licensed; write-up via netra.sh, Jul 2026): (a) gate-decay history truncation — split a sequence once accumulated log-gate passes −10 (surviving state ≈ 4.5e-5, below bf16 resolution) so one prefill runs as parallel segments; (b) "same numerics, fewer SFU ops" — gate cumulative sums computed once per chunk and folded into operands, triangular inverse solved once and reused; (c) warp-specialised producer/consumer fused kernels (512 threads, 1 producer + 3 consumer warpgroups) | (a) is a *prefill* lever and is lossy by design (truncation error, however small) — it violates the bit-identity referee and would need the KL gate like item 22; the engine's prefill is lever 3's ≈ 4.5K → 6K tok/s story, not the 600-decode goal, and the idle-GPU framing is a TP/multi-GPU problem this single-stream engine does not have. (b) is partly absorbed already: the "compute gate scalars once" half is the fusion patch's piece 5 (gate hoist), with the same redundancy-check-first rule. (c) is a Hopper/TileLang scheduling shape; gfx1100 has no warp-specialisation primitive of that class, and the fusion set's own thesis is fewer, not bigger, kernels | **recorded, not built**; (a) filed under lever 3 as a long-context prefill candidate with a KL gate; (b)/(c) confirm the existing design |
| 30 | **Fused QKV+ZBA split/reshape for GDN prefill** (sglang issue #19196 / PR #18917, MI300X): ~120 µs saved per GDN layer on prefill, ~5–6 ms total TTFT across 44 layers; the decode path already has its fused kernel | Prefill-side only; decode is what 600 is made of. The engine's decode prologue is already fused into the window shape (the conv output feeds `st_qkv` directly). Rides lever 3's prefill work; relevant only if TTFT becomes the goal | **recorded; lever 3 note, no code** |

**What the fifth pass did not find.** No new decode-side kernel lever beyond
what items 17–18 and the fusion set already hold, and no new speculation
mechanism beyond R3/ReAnchor/Graft. The distance to 600 still lives where the
first pass put it: round shape (GDN fusion, 38–42 % of `trunk_wait` at ≤ 20K)
plus accepted tokens/round (R3's +3.5 %, ReAnchor, Graft).

### Card-session list, amended (fourth time)

- **Before** the fusion pieces: run the `window_ab` / `TUNE_DELTA` sweep with
  VGPR and spill counts recorded per config (item 27) — if the shipped config
  spills on gfx1100, that is a free retune the fusion set would otherwise
  confound.
- Graft (item 28) joins ReAnchor as an R3-adjacent candidate: evaluate which
  retrieval/re-anchor source fires on the four bar workloads before building
  either; the O1 positional log analysis in `patches/draft-tree-r3.md` step 1
  is the shared first move.
- FlashQLA's decay-truncation split (item 29a) and sglang's fused QKV+ZBA
  prefill (item 30) file under lever 3 (prefill), after the decode work.

## Sixth pass, 2026-12-19 (batch invariance on gfx1100, AMD Vulkan spec decode, two MoE papers)

A sixth sweep went after what the previous five had not reached: the batch-invariance track record
on llama.cpp's own AMD/Vulkan stack (this engine's backend class and this card family), a freshly
closed six-patch gfx1100 series on a llama.cpp-based 35B-A3B engine, and the newest MoE inference
papers (arXiv API, Dec 2026; DuckDuckGo flaked mid-session, finished via direct GitHub/arXiv API
pulls). One item is external validation of the engine's gate class plus one gate note for R3; one
is external evidence for a card-list knob; two papers land in existing boxes. The 600 plan is
unchanged.

| # | Idea (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 31 | **Kintsugi-27B amd-v1.1 — the six RDNA3 patches and the batch-invariance bug they exposed** (professorpalmer/Kintsugi-27B issue #43, Dec 4–10 2026; llama.cpp-based MIT engine, shipped in v1.2.6; tested on RX 7900 XTX *and* RX 9070 XT): long-context attention (MMA path from KV 512), GDN decode + chunked MMA prefill, control-vector projection fusion; +83 % decode at 127K (24.6 → 45.0 tok/s) in the contributor's env, −1…+8 % at 4K, −736 MiB VRAM | The instructive half for MAD is not the patches but the bug story: the engine's *released* build verified drafts in batches whose kernel path switched past 16 rows — a row inside a big batch computed differently from the same row alone; 35 of 49 identity cells failed on both cards, tokens moved with drafting on/off. The fix: one kernel for 2–48 rows, and the non-batch-invariant MMA decode path off by default on RDNA3 (`GGML_CUDA_FA_MMA_DECODE_MIN_KV=256`). MAD's gate class already covers exactly this: `window_vs_steps` (window vs steps, F16 + Q8_0), `spec_equals_plain`, `mv_cols`/`moe_cols` at 1…=8 columns, `tier_equals_plain` across the tier boundary, and the 2026-12-12 record that the `RSTEP`/`TUNE_DELTA` row specialisations are bit-identical at every value. No new MAD bug found. The transfers: (a) R3 widens the window with the tree — the MoE/GDN verify dispatch must stay shape-invariant across *column counts*; the >16-row path switch is the counterexample → gate note appended to `patches/draft-tree-r3.md`; (b) the +83 % is attention-at-depth at 127K, confirming the NR3/NR4 indexer line for the long bar workloads (MAD's window `attn_topk` already measured 379–393 → 138–139 µs at 20K); (c) the GDN chunked-MMA prefill rides lever 3 | **recorded; R3 gate note written into `patches/draft-tree-r3.md`** — no engine code. The engine source is MIT (a llama.cpp fork), so code would be reusable with attribution, but MAD's kernels are custom Vulkan — only the ideas transfer |
| 32 | **llama.cpp PR #25666 — "vulkan: do not enable MMVQ for speculative-decode steps on AMD"** (open, Jul 2026; Strix Halo gfx1151, 35B-A3B MoE, MTP `--spec-draft-n-max 2`, ~33K ctx): at spec-step size (n = 2–3) the Q8_1-activation batch matvec is both slower than the f16 dot path and perturbs the logits, so draft and target disagree on tokens they should agree on — acceptance 72–75 % → 83–85 % and TG 75.2 → 84.9 tok/s (+12.9 %) from treating a spec step as decode, not as a batch | MAD already treats every spec step as decode: the window verify runs f16 activations, and the int8-activation GEMV class was rejected twice (K9, N3) and by the exactness rule, so neither half of the PR can fire here — `spec_equals_plain` is the standing proof that no verify-path logit perturbation exists. What the PR adds is external AMD-Vulkan evidence for item 18's card-list knobs: at small n the f16-dot shape beats the quantised batch shape, the premise of the "one k-unit per wave" / zero-in-grouping retunes | **recorded, no code**; joins item 18's card-session evidence. Related upstream track record: PR #32081 (batch-invariance support), PR #28109 (GDN batch-invariance test — `window_vs_steps` is the same gate), issue #25618 (MTP greedy divergence, still open) |
| 33 | **ExpertFetch** (arXiv:2612.27039, Dec 16 2026): a neural expert predictor plus prefetch controller beside the GPU L2, near-memory online adaptation, deterministic residency; targets exactly the on-chip expert-load bottleneck O2 measures | Same class as MoE-SpAc (item 15) and predictive prefetch (item 20): its premise — "predictable routing" — is what O2's per-window log exists to test, and project-maya's negative result (item 20) is the methodology warning. The bench endpoint's `per_window` dump (fourth pass) is the input its predictor would consume | **recorded**; another candidate consumer of O2's per-window log, after the measurement bar; no code |
| 34 | **NuXS — null-cycling adaptive-compute MoE** (arXiv:2612.27681, Dec 17 2026): one extra router row per layer can select a null expert; null-aware kernels process only real routes while keeping static shapes for graph replay; wall-time savings still lag FLOP savings | The model-change half disqualifies it here: MAD's model is a fixed IQ4_XS GGUF with 256 real experts, and a null row changes which experts run → the distribution moves (exactness rule, the same class as items 14 and 21) unless the null expert is a trained exact no-op, which a post-hoc GGUF cannot be. The "static shapes for graph replay" half is already MAD's shape: fixed window columns, `TUNE_DELTA` specialisations, no data-dependent dispatch | **rejected on exactness/model-change grounds**; the static-shape half confirmed, nothing to build |

### What the sixth pass did not find

No new decode-side speed lever. The batch-invariance record (items 31–32) is the strongest external
confirmation yet that MAD's gate set is the right shape — and it is also the reason none of the
three MoE papers (items 14, 33, 34) can ship without the O2 measurement first. The 600 plan stands:
**O2 per-window run (bench-ready) → GDN fusion set → R3 tree → I2/S5(c)**, with
`tools/tree-position.py` (below) as the first move of the R3 leg.

### Done this pass (safe, host-only — no engine code)

- **`tools/tree-position.py`** — R3's step 1 / Graft's shared first move, implemented. Splits MTP
  draft rejections by the window column that lost them: position 1 (draft 1 rejected,
  `accepted == 0`) and position 2 (draft 1 accepted, draft 2 rejected, `verified >= 2`). Reports
  the O1 conversion (`rej1 == alt1`) at position 1 with the projected tokens/round, and — the piece
  the log cannot yet carry — the draft-2 margin distribution and its draft-1-beating rate as the
  weak-position proxy for a position-2 alternative. Handles pre-O1 logs (no `alt1`/`rej1`: split
  reported, conversion marked n/a), margin-gate-cut rounds, suffix/plain rounds, and per-region
  splits. Verified on the local pre-O1 log (`bench-local-rounds.jsonl`: 1,236 MTP rounds — 22.3 %
  position-1 rejections, 7.8 % position-2, 51.7 % both accepted; the `call` region is nearly
  rejection-free, 1 of 225) and on a synthetic O1-format log (the conversion arithmetic reproduces
  `tree-headroom.py`'s scale: +3.48 % on the test set). Host-only Python; touches no engine code;
  runs on any `--round-log` file the next card session writes.

## Seventh pass, 2026-12-19 (the same-model RDNA3 repos, verify-length theory, the expert-bytes model)

A seventh sweep went after what the six before it had not: the two public
same-model/same-card-family optimization suites for Qwen4-35B-A3B on gfx1100
that surfaced this pass, the newest theory papers on *why* verify time grows in
hybrid GDN-MoE models (arXiv API, Dec 2026), and the four MoE spec papers that
landed since the sixth pass. The headline: the external landscape is now ahead
of MAD only in theory, behind in practice — the two same-model repos top out at
136–210 tok/s (llama.cpp class) and 191–194 tok/s (bespoke HIP), against MAD's
measured 285–456; and one paper (arXiv:2610.34440) hands MAD a ready-made
host-side diagnosis for O2/R3 that this pass implements.

| # | Idea (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 35 | **HybridSpec — verification-length selection for hybrid GDN-MoE targets** (arXiv:2611.04055, Nov 2026): on Qwen3.6-35B-A3B-class targets, verify time grows 71 % from length 4→16, almost entirely in GDN and MoE layers (vs 4–6 % on a dense target); the fix picks the verification length on the GPU from draft-side acceptance estimates + measured target latency, corrects routing after the first MoE router, and reconstructs accepted GDN states with block-parallel kernels 1.54–4.04× faster than per-token defaults | The growth law is external confirmation of MAD's round-shape arithmetic (IDEAS "the arithmetic of 600": the round, not the draft, is the wall). MAD's window kernel already *is* the block-parallel reconstruction (one launch, lazy commit = one state read/write per layer-round). The novel half — per-round adaptive *width* — collides with the shape-invariance discipline the sixth pass's gate note just reinforced (batch-invariance on gfx1100): MAD's columns are fixed specialisations (`TUNE_DELTA`, `NUM_COLS`), and a data-dependent width would re-open exactly the path-switch class Kintsugi #43 caught. An adaptive width could only ship as a dispatch *among* the invariant specialisations, and MAD's acceptance is already healthy enough that adaptive depth (`--spec-adaptive`, I1/S3) never fired | **recorded, not built**; the 71 % growth number goes into `patches/gdn-fusion-strata-0007.md` as external evidence for the fusion set's premise (verify time is GDN+MoE, so fusing GDN is the right target) |
| 36 | **The expert-bytes step-time model** (arXiv:2610.34440, Oct 2026): step time = bytes/effective-bandwidth + fixed; the best draft length is a monotone staircase in acceptance; dedup beats per-slot exactly where its byte share ū(n) is under its bandwidth ratio r(n) (measured r = 0.32–0.75 on llama.cpp Metal/CUDA and MLX → dedup pays from 5–8 tokens/pass or never); bytes fitted on one layer alone predict the saving inside the error bound, predictions made after the measurements | MAD already runs deduplicated (`MVR_DEDUP`, old-K rows) and the fourth pass's `per_window` dump (distinct[40] + round/trunk µs per sampled window) is exactly the trace this model consumes. Two of its outputs are directly usable on the host today: the bytes→time fit tells O2 whether the round is expert-load-bound *before* the card run, and the staircase tells R3's cost model (step 2 of `patches/draft-tree-r3.md`) which widths can pay at a given acceptance. The r = 0.32–0.75 caution is worth carrying: MAD's window sits in the 5–8-token band where the paper says dedup's margin is thin — the per-window fit is how MAD learns its own operating point | **host half done this pass**: `tools/expert-bytes.py` — least-squares fit of `round_us = fixed + Σ distinct × MB/expert / BW` per cols series, reporting implied GB/s vs the 960 ceiling, the fixed term, Pearson r and the byte share; `--mb-expert` overrides the 1.704 MB default (research/00: 17.448 GB / 40 / 256). Verified on a synthetic log (recovers the injected 3000 µs fixed term and 480 GB/s within noise). Host-only; touches no engine code. The per-slot and variable-width halves stay unbuildable here (MAD never ran per-slot; columns are fixed) — recorded as card-session questions |
| 37 | **LuckySpec — window-aware expert pruning at verify** (arXiv:2612.19204, Dec 2026): retain top-k_min core experts, reuse window cores at zero fetch cost, select residuals by routing utility with weight-sum-preserving renormalisation; DriftGuard relaxes acceptance with a protected-vocab mask; +18 % decode on Qwen3.8-Flash-Next | Both halves move the output distribution: renormalised expert weights change the logits, and a relaxed acceptance rule changes what gets committed. Same exactness class as MoE-Spec (item 14), router bias (item 21) and NuXS (item 34) — rejected. Its diagnostic (the distinct-expert union grows with the verify window, inflating expert traffic) is the third independent statement of R3's gate premise after MoE-Spec and MoE-SpAc | **rejected on exactness**; the union-growth diagnostic reinforces the unique-experts-per-window column R3/O2 must log |
| 38 | **RIVET — router-informed verifier-guided expert tailoring for MoE self-speculation** (arXiv:2612.01990, Dec 2026): training-free *lossless* self-speculative decoding — the drafter skips low-impact FFN layers and gets per-layer expert budgets from router statistics, the verifier is untouched so the distribution is the target's | The losslessness argument is the same construction as ReAnchor (item 19) and Graft (item 28): drafter-side approximation, verifier intact. But it assumes a self-drafter that *is* the target model with skippable layers; MAD's drafter is the separate dense MTP block, which has no layers to skip and no expert budgets to set — the mechanism has no handle here | **recorded as R3-adjacent prior art**; no code. It is the third member of the "buy tokens/round without a full tree" family (ReAnchor, Graft, RIVET-class), all gated behind the same O1 positional analysis |
| 39 | **LoopSeer — budgeted forest verification for looped MoE** (arXiv:2612.10513, Dec 2026): locks a hardware-matched expert-load budget so wide trees cannot stall when expert loading outweighs accepted tokens, allocates slots globally by survival score, verifies all passes with causal short-convolution windows | The model class (looped/shared-core MoE) is not MAD's — the drafter/stage-alignment halves do not apply. The transferable piece is the *budget lock*: an external precedent that a tree's width must be bounded by measured expert-load cost, not by drafter confidence alone — exactly R3's gate shape after the sixth pass's batch-invariance note | **recorded**; the budget-lock precedent joins the R3 gate note in `patches/draft-tree-r3.md` |
| 40 | **TableTune — measured, self-correcting draft-length tables** (arXiv:2610.38968, Oct 2026): times every (batch size, draft length) cell on vLLM's path and rebuilds the table while serving | MAD is single-user (the 600 goal is single-stream, item 23's framing) and the adaptive-depth question is closed by S3 (oracle headroom not predictable from decision-time signals); a batch-size-indexed table has no axis to vary on | **n/a — recorded, not built** |
| 41 | **Theblackcat98/rdna3-qwen4-opt** (GitHub, RX 7900 XT gfx1100 display GPU, same model, UD-IQ4_XS): a six-patch llama.cpp Vulkan series (HC_POST+RMS_NORM+MUL_MAT_SCALE fusion −300 dispatches/tok; MUL_MAT_ID_SWIGLU −80; N=2..8 multi-token verify fusions −36 % GPU verify time) reaching 136–142 tok/s code / 96–109 prose at 64K, plus a bespoke C++20/HIP engine (Wave32 sdot4, hipGraph capture, DFlash2 drafter at mean 3.5–4.1 tokens/verify) reaching 191–194 tok/s | Everything here is the llama.cpp dispatch-count story — and MAD measured dispatch at 0.52–0.80 µs with 9–27 µs of host stall per round (research/11), so dispatch-count reduction is worth ≈0.1–0.2 ms to MAD, not the 1–3 ms it is to a 1,700-dispatch llama.cpp decode. The persistent-kernel-adjacent class is already measured (P) and bounded-fusion segments partly dropped (B4, old 6.6: gate+up+SwiGLU slower at 647–673 vs 577 µs). Their DFlash2 mean 3.5–4.1 tokens/verify matches MAD's DF section (lost at 158–207 against 246–268). Their baseline finding — Vulkan beats HIP +27–34 % on this card for this model — confirms MAD's stack choice from the other side | **recorded as external confirmation**; no lever transfers. The one number worth keeping: their verify-time −36 % came from N=2..8 *fused* multi-token kernels, the same shape class as MAD's window — a third independent data point that the window shape is where verify time lives |
| 42 | **IdioticRemi/qwen-rdna3-exp** (GitHub, gfx1100 llama.cpp profiling workspace, 34 patches): a standing static-ISA audit discipline (`rga_analyze.py` via glslc + AMD RGA 2.15: VGPRs, spills, scratch, occupancy per shader, `VGPR_SPILLS = 0` as a gate), a fused GDN pre-ops kernel (q/k L2-norm + β sigmoid + gate softplus-mul inside the scan, −210 dispatches, 775 → 244 µs), and `gdn_mega_step` (branchless N=1 + register-resident N=2..4, 74 VGPRs) | The audit discipline is already MAD's: `tools/shaderstats.sh` extracts VGPRs/spills/scratch/occupancy through RADV's null winsys (no card) and rejects spilling shapes; `tools/asm-blocks.py` reads the same dumps per loop. The GDN pre-op fusion is the fusion patch's piece 5 (gate hoist) with the prologue norms folded in — same design, third source. `gdn_mega_step`'s split (branchless single-token + register-resident multi-token) is precisely MAD's window-kernel shape, built and gated | **recorded as confirmation**; no code. The pre-op-fusion detail (fold the q/k norms and β sigmoid into the scan launch, not just hoist the gate scalars) is appended to `patches/gdn-fusion-strata-0007.md` as a candidate piece-5 extension |

### What the seventh pass did not find

No new decode-side lever that survives the records. The two same-model repos are
2–3× behind MAD's measured decode (they optimise llama.cpp's dispatch structure;
MAD never had it), and the four new MoE spec papers split into exactness rejects
(LuckySpec), non-applicable drafter classes (RIVET, LoopSeer, TableTune) and —
the one that mattered — the expert-bytes model (item 36), whose host half is now
built. The 600 plan is unchanged: **O2 per-window run (bench-ready; now with
`tools/expert-bytes.py` as its host-side reader) → GDN fusion set → R3 tree →
I2/S5(c)**.

### Done this pass (safe, host-only — no engine code)

- **`tools/expert-bytes.py`** — the arXiv:2610.34440 step-time model over the
  bench `per_window` dump: per cols series, least-squares `round_us = fixed +
  expert_bytes/BW`, reporting implied effective bandwidth vs the 960 GB/s
  ceiling, the fixed per-round term, Pearson r and the byte share of the mean
  round. This is O2's pre-question answered on the host before the card run:
  byte share ≈ 1 at BW near the ceiling → the round is expert-load-bound and
  the warming/retune knobs have room; fixed term dominating → they do not.
  Default expert size 1.704 MB from `research/00` (17.448 GB / 40 / 256),
  `--mb-expert` to override. Verified on a synthetic log (recovers the injected
  fixed term and bandwidth within noise); the error path for pre-fourth-pass
  logs (no `per_window`) exits with a pointer. Host-only Python; touches no
  engine code; the card was not touched, no model was run.
- **Patch-doc addenda** (design only, nothing built): `gdn-fusion-strata-0007.md`
  gains the HybridSpec growth number and the pre-op-fusion extension (item 42);
  `draft-tree-r3.md` gains the LoopSeer budget-lock precedent and the
  expert-bytes staircase as the cost model's external shape (items 36, 39).

## Eighth pass, 2026-12-19 (the two Strata-lineage RDNA3 ledgers on the same card, the speculation-bound theory)

An eighth sweep went where the seven before it had not: the two public
optimization ledgers on the **exact same GPU (RX 7900 XTX) and the exact same
engine lineage (Strata, of which MAD-Engine is a fork)** — xyzzing/
qwen-rdna3-optimization-ledger (~129 experiments, ~20 adopted, ~85 rejected
with paired measurements) and ddk103/strata-ddkRDNA3 (14-file fork of Strata
0.1.49.1 with a measured switch record) — plus the December/September 2026
papers on the *physics* of MoE speculation (arXiv API; DDG flaked again,
finished via direct pulls). The headline: the ledgers' biggest decode win is
**premise-absent in MAD by construction**, their tree-verification result is
negative where MAD's O1 is positive (and their own guide says the decision
procedure, not the numbers, transfers), and their stacking lessons produce one
concrete card-session action: **re-pair `MVR_DEDUP` against the current
stack**. The 600 plan is unchanged.

| # | Idea (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 43 | **ROUTE_TAIL_SKIP — "skip loading experts that no token in the window routed to"** (xyzzing ledger, +14–19 % decode, their biggest single decode win; Qwen3.8-Flash-Next, Strata HIP fork, same card): an engine whose verify path loads a *superset* of the routed experts (hot-cache candidates, wider router output) reclaims the difference by skipping the never-picked ones — output-identical, since an expert no column routed to contributes nothing | The premise does not exist in MAD's verify path: the router picks 8 distinct experts per column (`crates/engine/src/decode/experts.rs`, "anything else means the copy read the …"), and the window reads exactly that routed set (K6 card run 2026-12-08 made every column read its own experts; `mv_cols`/`moe_cols` are the standing proof the read set is the routed set). There is no superset to prune, so the +14–19 % has no counterpart here — but its *shape* matters: on the same card, the single biggest decode win ever measured was cutting expert-load traffic, which is O2's question and the fusion set's premise stated by the closest external engine | **closed premise-absent, recorded**; the number reinforces the plan's ordering (O2 measures whether the round is expert-load-bound before anything else touches it) |
| 44 | **The ledger's stacking lessons** (same repo): `--lookup-chain 2` measured **−5.6 % until ROUTE_TAIL_SKIP landed, then +6.3 % @1K / +19.9 % @128K**; the prefill knobs were +5.43 % and +9.08 % individually but +13.82 % combined; their rule: **"optimization stacking is not additive — re-pair every old knob against the new stack"** | MAD has one knob whose last A/B demonstrably predates the current stack: `MVR_DEDUP` was paired once (K6, 2026-12-08 00:25 — every column reads its own experts won at 3–4 columns), and since then the stack moved: wave64 in 4-column windows by default (`8e79e2a`, 2026-12-10) and the router-parity fix (`33151a4`). The 2026-12-08 record itself notes ≈ 70 % of the shared-read workgroups served one column — the regime dedup exists for — and the wave geometry that A/B measured is not the wave geometry that ships. The knob is already an env var (`Shapes::from_env`); no code change is needed or wanted — the re-pair is a card run (`MVR_DEDUP=1` against the default through `--test mv_shapes` + endpoint) | **card-session action, recorded**; joins the verify-MoE session's list (k-unit occupancy, zero-in-grouping, and now the dedup re-pair first, since it is the cheapest and the stack moved under it) |
| 45 | **The ledger's rejected corpus** (~85 paired negatives on this exact card): Sequoia tree verification **closed without building** (hedge-rescue 0/10, every topology 1.0000× linear at S=8); DFlash2 drafter a wash (median −5 %, 3× variance); launch-ahead/megakernel — decode is serialization-floor-bound, the "unfused seams" do not exist; AdaEDL entropy gate — drafter entropy > 8 nats on every step despite 94 % top-1 acceptance, no operating point; "kernel that wins in isolation measured −1.75…−3.34 % end-to-end"; NVIDIA's Q8_0 multi-column layout −17…−22 % on RDNA3; a 22.7 %-fewer-bytes KV format −24 % on prefill; the phantom-writes trap (a byte ledger "cleared" a bar only by pricing 30,720 B/entry of writes that never reach global memory) | Every row lands on a door MAD already measured shut or gated: trees → R3's gate (below); DFlash2 → MAD's DF section lost at 158–207 against 246–268; megakernel → P (dispatch 0.52–0.80 µs, serialization floor); entropy gate → S3 (oracle headroom not predictable from decision-time signals) — a third independent statement; isolated-kernel-vs-endpoint → MAD's endpoint rule and the B7 protocol; Q8_0 layout → the `mv_cols` gate class; fewer-bytes KV → the parked int8-KV class (X); phantom writes → `tools/expert-bytes.py` is immune by construction (it prices routed expert *reads* only, from the router's own distinct counts) | **recorded as confirmation**; the corpus is a checklist of what not to re-try, and it is ~85 rows long on MAD's own card |
| 46 | **strata-ddkRDNA3's gfx1100 findings** (same card, Strata 0.1.49.1 fork): `STRATA_TSUM=1` −0.9 % decode, bitwise-equal (their own adoption bar was 2 %, so documented-not-deployed — same verdict as their ledger's TSUM row); `STRATA_SELECT_WMMA` is **not** bit-identical (cell flips past ~5K context, per upstream's own statement); the conversation cache in *host* RAM was their biggest single win (evictions 142 → 0); the iGPU-display move (+9 % decode) is machine-level, not engine-level | TSUM: MAD's reductions are already `subgroupAdd`-based and −0.9 % is under MAD's noise bar too — same verdict, no action. WMMA: external confirmation of MAD's parity stance — any tensor-core-class change on the verify path moves bits and needs the KL gate, which is why the WMMA prefill work is prefill-only (lever 3). Conversation cache: MAD's tiered K/V cache already keeps history in host RAM (T2); their number is a second data point for the same design. iGPU display: the 7900 XTX's ~1.4 GiB desktop is the reason loads are refused past ≈ 0.4 GiB more desktop (TODO K-load record) — a machine-configuration idea for the *user*, noted, out of engine scope | **recorded; no code** |
| 47 | **"The Limits of Speculation: Bounding Speculative Decoding in Mixture-of-Experts"** (arXiv:2609.22156): speculation-budget selection as an offline stochastic-shortest-path problem; on Qwen3-Coder + EAGLE-3, rejected candidates form a **strict linear boundary** in marginal-delta space, and the global optimum is locally governed by the ratio ΔE[Cost]/ΔE[a] — marginal expert-load cost per unit of expected acceptance | This is the theory shape of R3's cost-model step 2, after LoopSeer's budget lock (item 39) and the expert-bytes staircase (item 36): the third independent statement that a tree's width is decided by marginal cost/progress, not by drafter confidence. MAD need not build the Oracle — the round log + `per_window` dump already carry both axes (round µs, accepted tokens per position via `tools/tree-position.py`) | **recorded**; joins the R3 cost-model note in `patches/draft-tree-r3.md` as the external reference point |
| 48 | **Expert Coactivation** (arXiv:2609.22471): train the router for higher coactivation (balance loss + shared experts + consistency loss + autoregressive selection) so verify windows activate fewer unique experts; +21 % throughput over the MoE base | A training-time router change → model change → the distribution moves. Same exactness/model-change class as MoE-Spec (14), router bias (21), NuXS (34). Its diagnostic — coactivation up → unique experts per verify window down → wide trees get cheaper — is the **fourth** independent statement of R3/O2's gate premise (after MoE-Spec, LuckySpec, ExpertFetch) | **rejected on model-change grounds**; the diagnostic keeps O2's per-window unique-expert column mandatory |
| 49 | **FastRebase — online low-rank GDN state compression** (arXiv:2612.28739): decay-aware head selection + hybrid low-rank/residual state, 67–87 % less recurrent-state traffic, "closely matching" dense baselines on accuracy and perplexity | Lossy by design — "closely matching" is the paper's own word, and any state compression moves the bits. The `window_vs_steps` bit-identity referee cannot pass it; it is the same class as F16 state storage (item 17c) and the pre-scale form (item 22) — KL-gate-or-nothing. Its traffic-share premise (state reads are a real decode cost) is already priced into the fusion set's trunk-wait analysis | **rejected on exactness**; recorded beside item 17c |
| 50 | **TRIDENT — "When Step-Level Gains Vanish"** (arXiv:2612.19754, v2): on a hybrid block-diffusion GDN+GQA MoE, teacher-forced and microbenchmark gains **fail to transfer** to free-running outcomes (accepted length ~6.4 invariant; wall-time cut tracked trajectory conciseness, not the local gain) | A methodological confirmation, not a lever: MAD's stop rule (measure the endpoint after each change, B7 protocol) and S3 (decision-time signals cannot see the oracle headroom) are the same lesson measured independently on a different hybrid model class. Their block-diffusion machinery is out of scope (MAD is autoregressive with an exact verifier) | **recorded; no code** |

Also swept and closed in one line each: **PreGate** (makkaraayush/PreGate, RTX 5080,
predictive lookahead expert *offloading* with hidden-state routers) — the
offload class MAD does not have (the model is VRAM-resident; no PCIe stall to
pacing); another candidate consumer of O2's per-window log if one ever exists.
**Gated Delta Hyper-Connections** (arXiv:2612.29156) — a training-time
architecture change on a fixed GGUF; n/a. **Where the Interconnect Time Goes
in MoE Decode** (arXiv:2612.24012) — multi-GPU interconnect; single-card
engine, n/a.

### What the eighth pass did not find

No new decode-side lever that survives the records — the second consecutive
pass with an empty hands-down column, and this time the sweep included the two
engines closest to MAD in the world (same card, same lineage). What it added
instead: one concrete card-session action (the `MVR_DEDUP` re-pair, item 44),
one theory reference for R3's cost model (item 47), one external negative for
R3's optimism (the Sequoia row inside item 45, filed in the patch doc), and a
lengthening list of exactness rejects. The 600 plan is unchanged:
**O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**, with the
verify-MoE session's list now headed by the dedup re-pair.

### Card-session list, amended (fifth time)

- The verify-MoE session **starts** with the `MVR_DEDUP=1` re-pair (item 44):
  the knob's only A/B (K6, 2026-12-08) predates wave64-in-4-column-windows
  (`8e79e2a`) and the router-parity fix (`33151a4`); the stacking lesson says
  re-pair it before the occupancy and zero-in-grouping retunes, since it is
  one env var against the current default.
- The R3 leg's first move stays `tools/tree-position.py` — and now carries an
  external counterweight: the xyzzing ledger's Sequoia closure (rescue 0/10,
  all topologies 1.0000× linear) is what happens when the drafter's runner-up
  never matches the target. MAD's O1 +3.5 % is measured, not modeled, so the
  counterweight does not close R3 — but the positional split must be read
  before any width is chosen.

## Ninth pass, 2026-12-19 (the stew675 RDNA-boosts delta since MAD's last read: r465 → r567)

`research/04` §B12 read `stew675/llama-cpp-rdna-boosts` at its 2026-12-09 state
(six `WORKLOG.md` entries). The repo has moved since: the patch set re-based onto
upstream `8e821c729`, restructured into 21 LAYER blocks at r383, and shipped a
correctness-audit series (A1–A8, 2026-12-15) plus gfx1100 default-on work through
r567 (2026-12-19). This pass read `README.md`, `patches/README.md` (the amendment
history and block index), `COMMUNITY-CONFIG.md`, and the two benchmark records
(`2026-12-15-pr534-gdn-verify.md`, `2026-12-01-r400-mtp-4axis.md`). Same model
family (`qwen4exp`), same card (`gfx1100`), MIT — ideas and numbers only, as ever.

| # | Finding | Verdict for MAD |
| --- | --- | --- |
| 51 | **The GDN MTP verify-step launch folds** (PR #534, r538, 261215.021): eight bit-identical launch folds on the `rs_replay` GDN verify path with `--spec-type draft-mtp` on Qwen4-35B-A3B itself — transposing CONT read, tail store into the cache row, replay-row history/window gather elision, F32 gate/beta + sigmoid in the conv launch, gated-norm scan past the replay stores, Q8_0 merged gate/beta rows, and the pending-input gather batch copied by the conv launch. Every fold carries a default-on kill switch, a census counter, and a non-vacuity gate (gate 70: census > 0 by default, each switch drops its own count to 0); default == all-off text on Q4_K_XL and Flash-Next, `maxdiff_vs_W8=0` width probes, gfx1100/gfx1151 build clean with identical ON/OFF text. Win: +3.5 % reproduced (2-GPU tensor MTP-3, 207.2 vs 200.2 t/s); the contributor's single-card gfx1100 claim is +4–6 % (archived campaign). | The strongest external validation the fusion patch has: the exact idea (`patches/gdn-fusion-strata-0007.md`) shipped, gated and measured on the same model class — and note the folds are **launch-boundary moves, not arithmetic moves**, which is precisely MAD's bit-identity rule. The fold list maps onto MAD's seams (conv+gate/beta ≈ piece 2 + piece 5's extension; tail-store/cache-row and gather-elision have no MAD counterpart yet — candidates for the patch doc's piece list). The census + per-fold kill-switch + non-vacuity discipline is added to the patch doc's gate section. Counterweight recorded honestly: the same repo's earlier GDN fusion set (PR #444 → r465, already in `research/04` §B13) was **not reproduced by their own maintainer** (+1.3 % vs the claimed +2.6 %); the r538 folds were reproduced at +3.5 % on a different deployment, but the endpoint rule stands — MAD measures at the endpoint or not at all. Filed in the patch doc; no engine code. |
| 52 | **Exact INT8-WMMA on gfx11, default-on** (r557–r559, 261218.010/.012): the gfx11 16-byte fragment map for exact per-32 `Q8_1 × INT8-WMMA` kernels (`Q5_0/Q8_0/IQ4_NL/IQ3_S` dense + fused gate+up+SwiGLU, then the routed `IQ4_NL/IQ4_XS` experts with `MUL_MAT_ID`), default ON on RDNA3/3.5. On **gfx1100**: pp2048/4096 **+7.2 / +7.5 %** vs stock (r559 default extension), KLD −0.000004 / 100.000 %, greedy text identical; on gfx1151 the routed path is +12.7…+13.1 % pp vs `MMB_ROUTED=0`. Decode (MMQ) untouched — this is a prefill-path win. | External evidence for **N3** (integer cooperative-matrix products, "never run here", step 1 = our own s8 rate) and for prefill lever 3: an exact int8-WMMA path on this exact chip is not theoretical, it is default-on in a live MIT delivery with a KLD ≈ 0 record. It does not change the 600 plan (prefill is not the decode goal) but it retires the "does s8 WMMA even work exact on gfx11" question — N3's step 1 becomes a rate probe with a known-good precedent, and the F15/F8 prefill boxes gain a shape reference (BM 128/BN 128 big + BM 64/BN 32 small tiles, register prefetch). **Card-session action: N3 step 1 joins the list.** No code. |
| 53 | **The correctness-audit series A1–A8 and its rule: "a path over the limits is not a default"** (261215–261218): the fused hc mixers were audited to bit-identity against the unfused chain (A1: Q6_K fused mixer replays the chain bit for bit, default ON; A2: Q8_0-up fused mixer made bit-identical); `GGML_CUDA_MOE_KQ_F16` (the faster f16 expert path, +8.8 % pp) was **reverted to opt-in** after the audit measured KLD 0.0077 / 97.4 % on a confident in-domain point of Qwen4-35B-A3B itself — over their 0.005 / 98.0 % limits; the BF16 dense tile (KLD 0.0160 / 96.8 %) likewise reverted to opt-in. Plus the Q8_1 block-sum correction class (`d * sum(q)`, upstream #31247): every fused-path Q8_1 writer had to be re-matched to the CPU reference or the dot products diverged. | A fifth, sixth and seventh independent statement of MAD's exactness rule — and the closest one yet: a *faster-but-inexact expert path on this very model* was built, measured over the KLD limits, and reverted to opt-in by its own maintainers. MAD's KL-gate-or-nothing stance (items 14, 21, 34, 49) is confirmed from the other side of the stack. The Q8_1 correction class is **n/a here — verified this pass**: MAD writes no Q8_1 anywhere (`grep q8_1` across `crates/` and `kernels/` hits only `crates/gguf/src/types.rs`, the type definition); the KV cache is Q8_0 and the Q8_0 row sums in `rows_q8_0.glsl` already run under `precise`. **Recorded; no code.** |
| 54 | **`hc_gate_mix` generalized** (PR #515, 261215.017): the fused hyper-connection gate-mix parameterized over weight types and xn formats, RDNA3/3.5 default-on at `mmb_min_t()=512`, exact-INT8 arm RDNA4-only. On **gfx1100**: pp2048 +1.7 % (4053.80 → 4123.56 t/s), KLD −0.000002 / 100.000 %, text identical; their admission floor exists because below it the path would swap stock MMQ for a BF16 *approximation* that measurably moves text at T=389. | Confirmation for MAD's fused mixers (K5, built and kept) and for the "fused path keeps the unfused arithmetic" audit shape the patch doc already demands. Prefill-only and small (+1.7 %); MAD's hc tensors are already fused in the file. **Recorded; no code.** |
| 55 | **The rest of the delta, swept in one line each**: block `0013`'s adaptive draft depth (floor/cap/start controller in `speculative-adaptive.h`, default `n_max=3`) — MAD has `--spec-adaptive`, closed by S3, confirmation only; the r400 four-axis MTP protocol (acceptance census as a separate `-lv 4` run, `none` vs `draft-mtp` on the same build) — a cleaner acceptance-measurement shape than MAD's depth ablation, noted for the next B7 run; two-lane prefill (`0019`), streamed KV (`0014`), host/UMA expert stores (`0008`/`0015`), Meta tensor-parallel all-reduce (`0002`/`0016`) — offload, multi-GPU and long-context-serving classes: n/a (VRAM-resident single card) or already covered by T2's tiered cache. | **Recorded; no code.** |

### What the ninth pass did not find

No new decode-side lever — the third consecutive pass with an empty hands-down
column, and this one re-read the closest external repo rather than sweeping new
papers. What it added: the fusion patch's strongest external validation yet with
a concrete fold-to-seam map and a gate-discipline upgrade (item 51, filed in
`patches/gdn-fusion-strata-0007.md`); the retirement of N3's open question with
a default-on exact int8-WMMA precedent on gfx1100 (item 52); and two more
exactness rejects from the same repo's own audit history (item 53). The 600 plan
is unchanged: **O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**.

### Card-session list, amended (sixth time)

- The verify-MoE session keeps its order: `MVR_DEDUP=1` re-pair first (item 44),
  then the occupancy and zero-in-grouping retunes.
- **N3 step 1** (the s8 cooperative-matrix rate probe, kernel test without the
  model) is promoted beside them: item 52 shows the exact path exists and is
  default-on on this chip elsewhere; the probe now has a known-good precedent
  and a clear stop condition (below the f16 rate → close with our own number).
- The GDN fusion set (`patches/gdn-fusion-strata-0007.md`) gains, from item 51,
  the external fold list and the census + per-fold kill-switch + non-vacuity
  gate shape; its first piece is still the geometry/VGPR check from the fifth
  pass's addendum.

## Tenth pass, 2026-12-19 (the third Strata-lineage same-model ledger: abddba's 7900 XT record, plus two fresh same-model gfx1100 engines)

DDG flaked again (startpage/mojeek timeouts, as in the eighth pass); the sweep ran
via direct pulls — arXiv API over both MoE-speculative and GDN/linear-attention
queries, and a GitHub search over gfx1100 inference repos sorted by push date.
Three things the ninth pass did not have, and all three are on or beside the
exact stack: a **third public Strata-lineage ledger on the same model and chip**
(`abddba1313-art/qwen4-7900xt-strata-tuning`, RX 7900 XT / gfx1100, 20 sections
of wins and rollbacks, updated 2026-12-19), two more bespoke same-model engines
(`thiefyzheng/scoria`, `NemoNobody/seppia-hip`, both RX 7900 XTX / gfx1100), and
six MoE-spec papers the earlier passes had not listed. The ledger's headline for
MAD is not a new lever — it is **external prior art on two of the card-session
list's own items** (the occupancy retune and the spill gate), plus a verifier
profile whose shape matches MAD's trunk-wait analysis.

| # | Finding (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 56 | **The launch_bounds occupancy-hint scan** (abddba ledger, 2026-12-19, same day as this pass): the verify-window kernel's default build is 108 VGPR / 0 spills; forcing occupancy 16 via the second `launch_bounds` parameter drops to 96 VGPR but adds **18 spills**, and the window still wins +1.61 %; a milder occ12 hint (110 VGPR) is inside noise. Their verdict: the spill cost outweighs the occupancy gain, **default stays default**, not adopted — with the A/B harness (`bench/occ_ab.py`, VGPR dump `vgpr-occupancy-2026-12-19.txt`) in the open | This is direct external prior art on the verify-MoE session's **occupancy retune** (sixth-amendment list). MAD's own discipline already agrees: `tools/shaderstats.sh` rejects spilling shapes, so the scan's winning arm (96 VGPR + 18 spills) is a shape MAD's gate would reject before any card run. Their two data points (forced-occupancy-wins-but-spills: +1.61 %; mild-hint: noise) lower the retune's expected value from "unknown" to "likely at or below the noise bar unless occupancy is raised *without* spills" | **recorded**; the occupancy retune stays on the list but its note gains this prior art and the spill-first reading rule (a VGPR dump before any launch-hint A/B) |
| 57 | **The ATTN_LANECELL spill root-cause** (same ledger, 2026-12-18): an upstream 0.1.83/0.1.84 int8 lane-cell kernel showed "+17–29 %" over their build — root-caused to **256 VGPR / 584 spills** in the upstream build vs 108 / 0 in their self-built 0.1.73 from the same source; their build with the feature on is 2–3 % *faster*. A build-config artifact, not an algorithm | External confirmation of MAD's static-ISA audit gate (`tools/shaderstats.sh`, `VGPR_SPILLS = 0`-class rejections) as load-bearing: the same source produces different verdicts depending on the build's register budget. Second member of the "a number without a spill census is not a result" class MAD's shaderstats gate exists for | **recorded as confirmation**; no code |
| 58 | **The hipBLASLt per-shape tuning table** (same ledger, §1, with two independent upstream reproductions): the shipped 32-row table was all Inkling shapes — zero Qwen4 rows — so Qwen4's 2048/8192-hidden GEMMs silently fell back to rocBLAS; adding 32 measured rows gave **+30.6 % prefill / +5.7 % decode**, the maintainer's second card +34–40 % pp with `fallbacks=0` and greedy-identical text, and a third user's merged 94-row table +55–60 % pp. Method: `STRATA_HIPBLASLT_VERBOSE=1` on a real prompt to harvest fallback shapes, then per-shape t-bucket scans; engine picks the nearest-T row with no distance cap | **n/a to MAD's hot path — verified, not assumed**: MAD is the Vulkan hand-written-kernel stack (`crates/gpu` = "Vulkan compute layer … recorder with timestamps"; research/02 §0 chose HIP kernels vs Vulkan compute and the shipped tree is Vulkan), with no library GEMM to mis-select and no fallback tier to census. What transfers is the *shape of the method* for lever 3 (prefill): a per-shape census first (`launches=N fallbacks=0`-class check against MAD's own kernel selection), then measured per-shape specialisations, each gated greedy-identical — which is what the WMMA prefill work (F15/F8, N3) already does per shape. Their "nearest-T row, no distance cap" is also a warning for MAD's fixed-specialisation dispatch: a shape-indexed table must bound its match distance or it silently serves the wrong geometry | **recorded; no code** (the census-first step is already lever 3's shape) |
| 59 | **The DFlash2 content split and the retrained draft weights** (same ledger, §2/§5/§6): DFlash2 beats MTP by 32 % on code, MTP wins 8 % on prose; the only drafter change that measured is the **Cyber-Frost retrained DFlash2 weights** (same architecture — 5 layers / 2048 / 16 heads / 2 KV / block 8 / taps 19,23,27,31,35, 81 tensors): +4.3/+7.2 % prose and +6.3 % code at temp 1.0, noise at temp 0; width beyond spec 4 pays only at strict greedy (+6.5 % at temp 0), and their kDrafts=7 window uses 4 because acceptance past the 5th drops faster than verify cost (~1.6 ms per extra row for +0.07 tokens) | MAD's DF section (TODO §DF, built 2026-12-10) already carries the RadixArk-derived drafter and **lost at 158–207 against MTP's 246–268** — the same prose-side loss their MTP-wins-prose row predicts, and ~40 %, which a +5 % weight swap cannot close. The weight swap itself is exactness-safe (a drafter never changes what commits) and the pack shape matches MAD's loader (81 tensors, same arch, `--dflash FILE`), so it is a legitimate drop-in candidate — but on MAD's measured gap it is a footnote, not a lever. Their "acceptance past the 5th drops faster than verify cost" is the drafter-side twin of R3's expert-bytes staircase (item 36) | **recorded**; DF stays closed at MAD's measured deficit; the weight-swap SHA and source go into the record in case the DF section is ever reopened |
| 60 | **The verifier profile** (same ledger, §8, `STRATA_VERIFY_PROFILE=1`, 47K, spec 4, ~14.9 ms/window): verify 12.7 + draft 2.1 + commit 0.07 ms; inside verify — trunk GEMM/recurrence/attention 5.2 ms, hyper-connections (norm+down+up) 2.38, expert compute 2.26, output head 0.87, routing 0.58. Their conclusion: every knob-level switch is checked with no headroom left (hc Q8 weights default-on, decode shapes all-hit hipBLASLt), and **the verifier's remaining value is kernel-level fusion, estimated +3–4 %** | The third independent engine (after MAD's own B7 decomposition and the xyzzing ledger's serialization-floor finding) to localise verify time in the trunk + per-layer mixes, and the first to price the fusion remainder on this model class at +3–4 % — the same order as MAD's fusion-set premise (38–42 % of `trunk_wait` at ≤ 20K is the GDN slice; the whole-verify fusion estimate brackets it). Their hc share (2.38 ms, second largest) is what MAD's K5 fused mixers already absorbed — a fourth confirmation K5 was the right early pick | **recorded**; the profile shape and the +3–4 % remainder estimate go into the fusion patch doc as the tenth-pass evidence addendum |
| 61 | **The Q4_OPT backport, measured negative on RDNA3** (same ledger, §4): the qwen4-opt decode specialisations (bf16 GEMV width unrolls; `route_topk_logits` — exp over only the selected 8 logits instead of 256) were backported from the CUDA-only upstream flag and A/B'd on the same binary: GEMV width ≈ 0, and the narrowed routing was **0.47 ms/window *slower*** (+3.3 %); kept in-tree, compile-off | A negative result against the "make the router cheaper" instinct on this exact chip — the narrowed path loses, presumably to the divergence/branch shape of the selected-8 gather on wave32. MAD's router is not separately priced in the records (routing sits inside the round), but this is a standing warning: do not micro-optimise the router before O2 measures whether the round is expert-load-bound at all (the same ordering the plan already enforces) | **recorded as a warning**; no code |
| 62 | **The 5 tok/s "Balanced" cliff root cause** (same ledger, upstream Strata issues #8136/#9571): other people's 7900 XTX runs collapsing to 5–7 tok/s traced to **elastic-KV eating the expert prefix** — a KV-tiering policy evicting the resident expert region, i.e. an offload-class pathology | MAD has no elastic-KV/expert-parking tier — the model is VRAM-resident and the tiered K/V cache (T2) never touches expert weights. The class is n/a; the diagnostic (a decode collapse that looks like kernels but is a *residency policy*) is noted as a triage rule for any future MAD cliff | **n/a; recorded as a triage rule** |
| 63 | **Two more same-model gfx1100 engines** (GitHub, both pushed this month): **`thiefyzheng/scoria`** — bespoke C++/HIP, `qwen4exp`, RX 7900 XTX: ~163–174 plain / **~209 tok/s spec (MTP 3**, 190–290 range), 3.4–5.8K prefill, 1M-context KV-stream decode 74.8 tok/s; `lm_head` GEMV `q6g32` **0.427 ms at 967 GB/s**; chunked WY/UT GDN for prefill only. **`NemoNobody/seppia-hip`** — finished-experiment CUDA→HIP port, ~93 tok/s with native MTP, prefill 1.4–1.6K | Both are the llama.cpp-class confirmation the seventh and eighth passes kept finding: bespoke same-model engines on this card top out at 93–209 tok/s against MAD's measured 285–456. Two useful numbers: scoria's lm_head GEMV at 967 GB/s independently pins MAD's ~960 GB/s ceiling from another engine (the decode bound is the card, not the code), and their WY/UT GDN is prefill-only — the fifth pass's parked chunked-scan class (IDEAS item 5) reappearing on the prefill side, still bit-changing for decode | **recorded as confirmation**; no lever transfers |
| 64 | **Six MoE-spec papers the earlier passes had not listed** (arXiv): **AcceptMoE** (2608.02989 — verifier-side self-sizing *eligible-expert sets*; drops experts per block), **DraftExpert** (2607.24434), **CCAMoE** (2611.28550), **SpecFit** (2610.15417), **S2-MoE** (2608.15018) — all four built on expert *offloading* (H2D transfer in the critical path), and **SpecZip** (2611.35534 — drafter training on compressed hidden-state caches) | The offload four are the PreGate class: MAD is VRAM-resident, single card, no PCIe stall to pace — n/a by the standing rule. AcceptMoE additionally moves the distribution (eligibility drops change what computes) — the eighth exactness reject, beside items 14, 21, 34, 37, 49. SpecZip is drafter-training: no training happens in this project, n/a. Two diagnostics survive as confirmations: AcceptMoE's "token count, activated-expert union and byte traffic are three distinct cost measures; shrinking tokens need not shrink the union" — the **fifth** independent statement of R3/O2's gate premise; and SpecFit's "predict cycle time from the per-layer expert union × per-expert bytes" — the same host-side model shape as `tools/expert-bytes.py` (item 36), arriving from a second paper | **rejected/n-a as levers**; the union-growth premise keeps its fifth citation in the R3/O2 gate notes |

Also swept in one line each: **Flash-GDN2** (arXiv:2612.14177) — Blackwell GDN-2
kernel suite with FP8 state pooling and a secular ellipsoid solver: different
architecture (GDN-2's decoupled gates), different silicon (SM100), and FP8 state
moves bits — n/a on all three counts. **Kwen** (2612.28848) — post-training a
Qwen into fixed-state recurrence: a model change, n/a. **MTP draft-layer chained
fine-tune** (abddba ledger, +4.2 % tok/step with soft-distillation and policy
knobs both falsified): drafter training — no training in this project; the
falsification list is noted as prior art for anyone who ever retrains.

### What the tenth pass did not find

No new decode-side lever — the fourth consecutive pass with an empty hands-down
column. What it added: external prior art that **lowers the expected value of
the verify-MoE session's occupancy retune** (item 56, with a spill-first reading
rule), the fusion patch's third independent verifier profile and a +3–4 %
whole-verify fusion remainder estimate on the model class (item 60), a standing
warning against router micro-optimisation before O2 (item 61), and the fifth
citation of the union-growth premise behind R3's gate (item 64). The 600 plan is
unchanged: **O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**.

### Card-session list, amended (seventh time)

- The verify-MoE session's **occupancy retune** now carries item 56's prior art:
  dump VGPRs/spills with `tools/shaderstats.sh` **before** any `launch_bounds`
  hint A/B, and treat a forced-occupancy arm that spills as rejected by MAD's
  own gate, not as a +1.6 % win to chase.
- The `MVR_DEDUP=1` re-pair (item 44) stays first — item 61's warning cuts the
  same way: measure the load path (O2/dedup) before touching routing or GEMV
  micro-shapes.
- N3 step 1, the GDN fusion set and R3's legs are unchanged; the fusion doc gains
  the tenth-pass evidence addendum (item 60's profile, item 51's fold map still
  standing).

## Eleventh pass, 2026-12-19 (the Carnelian delta since 12-07, the VBIOS auto-boost root cause, and two more MoE-spec papers)

DDG flaked on the second query (mojeek timeout, as in passes eight and ten); the sweep ran
via DDG on the first query plus direct pulls — the Carnelian commit log since the 12-07 read
(`TODO.md:5432`), Carnelian issue #16 in full, the caminus 0.4.0 checklist (issue #332),
the stew675 release delta r566–r568, and the arXiv API over MoE-speculative queries (https
scheme; the http export endpoint went silent this pass). Five things the tenth pass did not
have. The headline for MAD is again **not a new lever**: Carnelian's tuned output head lands
at 80.6 % of bandwidth and **MAD's own head profile is already there (≈ 81.5 %)** — the
decode head is not where the distance to 600 lives. What the pass adds instead is a card-level
triage rule (VBIOS auto-boost), a free-running-transfer warning from a sibling-architecture
paper, and a sixth citation of the union-growth premise — this time from a paper whose *fix*
is an exactness reject but whose *window-core-reuse* half is external validation of the
verify-MoE session's first move.

| # | Finding (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 65 | **The Carnelian delta since the 12-07 read** (`android-imdad/Carnelian@rx7900xtx`, pushed 12-17, now synced to upstream Strata v0.2.33 / engine 0.1.83): the decode-side pieces are a Wave32 DPP `Q6_K` output-head dispatch (`STRATA_Q6_RDNA_WIDE=1`, heads ≥ 100K vocab routed to `rdna_q6k_mmvq`: 0.81 → 0.55 ms = **758 GB/s, 80.6 % of BW**, −398 MiB VRAM), non-temporal IQ2/IQ3 loads (+2.0–2.3 % bit-exact), RDNA3 DPP butterflies (`permlanex16` + `update_dpp`, +0.8–1.3 % bit-exact, 48/48 parity), and the fused IQ WMMA prefill (`STRATA_NH_IQD`, 6.4× on 4K MoE — the lever-3 class MAD's F15 already carries). Their Qwen4 scoreboard: DFlash2 Q8 270.7 greedy, peak 435.0 | **Checked against MAD's own numbers before writing anything down**: B2's profile (`TODO.md:496`) prices MAD's head at **533 µs of a 6,694 µs round**; the head reads 0.417 GB (`research/00` weight table) → **≈ 782 GB/s ≈ 81.5 % of the 960 GB/s spec** — MAD's output head is already at or above Carnelian's tuned 80.6 %, from a different stack (Vulkan/ACO vs HIP/ROCm), and the scoria lm_head row (item 63, 967 GB/s) is the same confirmation from a third engine. The DPP butterfly and non-temporal-load shares (+0.8–1.3 %, +2.0–2.3 %) are the micro-optimisation class item 61 warns about and B2's Amdahl line already brackets (10 % off the knob-less kernels is 1.5 % of a round). Their DFlash2 peak 435 against MAD's measured DF loss (158–207 vs MTP 246–268) changes nothing — DF stays closed at MAD's own measurement | **recorded as confirmation**; the head is not a lever on either engine; no code |
| 66 | **The RX 7900 XTX VBIOS auto-boost root cause** (Carnelian issue #16, cross-referenced upstream Strata #9969): stock VBIOS sets `OD_SCLK 1: 2935 MHz` — *above* the 2482 MHz boost clock — and under short/partial compute bursts below the 327 W cap, `dpm=auto` boosts to **3117–3121 MHz @ 1140 mV**, causing silent instruction/address corruption (single-bit flips in GPU VA space) on dense 96-CU waves → `sq_intr` type 1/2 + `[gfxhub] page fault` → `device lost from bus`. A→B→A on the same card: stock = 10/10 crashes even cold at 31 °C; `dpm=profile_standard`/`profile_peak` = 45/45 clean; `dpm=auto` + `OD_SCLK` capped to 2500 MHz = 25/25 stress + 320-request/375K-token session, 0 kernel errors. The same issue also lands 12 static-audit engine bugs (a `waves_per_eu` cap bypass on clang ≥ 22, an uninitialized-LDS read in prompt attention, missing capacity clamps in the fetch kernels) and a release rule: **check a persistent kernel's register budget before any toolchain bump — an LLVM register-pressure change spills gfx11 kernels** | The boost pathology is **card-level, not engine-level**: the same VBIOS and `dpm=auto` govern MAD's Vulkan stack on this machine, and MAD has no ROCm coupling — but any future MAD `device lost` / `sq_intr` / silent-corruption report must check `pp_od_clk_voltage` and `freq1_input` before blaming kernels (the same triage shape as item 62's residency rule: *the cause is below the layer that looks guilty*). MAD's decode bursts are longer than a 2-token warm-up, which is why this has not bitten — but the prefill/verify burst pattern is exactly the "short/partial compute burst" class their crash log shows. The register-budget-before-toolchain-bump rule is a **third independent statement** of the spill-census discipline (items 56, 57) — and MAD's `rust-toolchain.toml` pins the toolchain, so the exposure is a deliberate bump, not a surprise | **recorded as a triage rule + a toolchain-bump gate rule**; no code (MAD runs no GPU workload this session, and clock changes are the user's to make) |
| 67 | **The caminus 0.4.0 checklist** (`jdominick05/caminus` issue #332, 2026-11-22 rescoped): a llama.cpp-kernel engine for Qwen3-30B-A3B / Qwen3.6-35B-A3B on one gfx1100 card whose *acceptance bar is the physical limit* — decode "at about 90 % of the memory-read limit for the bytes each token reads" against a 952 GB/s row, prefill at FlyDSL fp16's rate, attention at rocKE's level — and whose honest scoreboard ships decode at **52 % of the read limit at depth 8, 69 % at 40,900 context** | Methodology confirmation, third engine this week to build the plan around a bytes-per-token ceiling (MAD's `research/00` ceiling table, scoria's GEMV row, now caminus's release bar). Their 52 %-at-spec-depth-8 shape is the same speculation-efficiency deficit MAD's acceptance numbers carry; the "90 % of read limit" bar is above anything any same-model engine has shipped (MAD's rounds sit at 25–37 % of the *bound* per `research/00`, but that counts speculation overhead the bar excludes). The Qwen3/3.6 models are siblings, not this model — nothing transfers as a lever | **recorded as confirmation**; no code |
| 68 | **LuckySpec** (arXiv:2612.19204, 2026-12-11): opens with the union-growth premise verbatim — "speculative verification activates an *expanding union* of distinct experts as the verification window grows, inflating device memory traffic" — and fixes it two ways: **CoPrune** (keep each token's top-k_min core, **reuse window core experts at zero marginal weight-fetch cost**, prune residual experts by routing utility with weight-sum-preserving renorm: +18.7–20.1 % decode on Qwen3.8-125B, aggregate accuracy matched) and **DriftGuard** (relax draft acceptance via a protected-vocab mask + leaky-integrator ledger) | The premise is the **sixth independent citation** behind R3/O2's gate (after items 3, 36, 51, 64). The fix class is the **eighth exactness reject**: pruning experts changes what computes (distribution moves — beside items 14, 21, 34, 37, 49 and AcceptMoE, item 64), and DriftGuard relaxes acceptance semantics outright. But CoPrune's *zero-cost half* — experts already in the window's working set are free to reuse — is external validation of exactly the **MVR_DEDUP re-pair** the verify-MoE session lists first (item 44): dedup within a window cannot lose, because those weights are being read anyway. That raises MVR_DEDUP's standing as the safest first card measurement, with no exactness question at all | **rejected as a lever (exactness); the window-core-reuse half recorded as validation of MVR_DEDUP's place first on the list** |
| 69 | **"When Step-Level Gains Vanish"** (arXiv:2612.19754, v2 12-12): on a sibling architecture — a hybrid block-diffusion **GDN + GQA MoE, 35B-A3B class** ("Clover-35B-A3B") — step-level microbenchmark and teacher-forced gains **fail to transfer to free-running trajectories**: drafter-side work lifts forced steady decode +19.7 % while real-trace accepted length (~6.4) is invariant, and a zero-writeback recurrence lowers forced block NLL yet deploys to host-sync stalls; the only wall-time cut that survived holdout (−4.2 %, five boots) tracked trajectory conciseness, not step time | A methodological warning for every kernel-level gain on MAD's plan: the fusion set, MVR_DEDUP and the R3 legs are all *step-time* projects, and this paper is the first same-class report that step-time gains can evaporate at the trajectory level (acceptance shape shifts as timing shifts). MAD's discipline already half-covers it — `window_ab` resolves 5–15 µs but the plan's referee is always the free-running bench (`bench-local-rounds.jsonl` medians, tokens/round) — the rule to make explicit: **a window-time gain is not a tok/s gain until a free-running bench reproduces it at unchanged acceptance** | **recorded as a gate rule for the card session**; no code |
| 70 | **The stew675 delta r566–r568** (released 12-19, after the ninth pass read): the A6 audit follow-up — exact-order GSU1+GSU3 BF16 dense MMB (a WMMA accumulation-order correctness fix, gate table pinned 0.000000 / 99.992 %), with the scope note that **exact BF16 dense is RDNA4-only** and gfx1100/gfx1151 keep the A7/A8 exact quantized dense/routed paths with generic BF16 opt-in; r568 proper is release/container infrastructure | One line: the ninth pass's audit-series read stands, the gfx1100 exactness posture is unchanged, and the RDNA4-only scope note re-confirms item 53's rule (a path over the limits is not a default) from the other side | **swept; nothing transfers** |

Also swept in one line each: **2612.24012** ("Where the Interconnect Time Goes in MoE Decode") —
interconnect/offload class, MAD is single-card VRAM-resident, n/a by the standing rule;
**2612.15798** (heterogeneous-accelerator system survey) — different silicon question, n/a;
the Medium "DFlash in vLLM" write-up — per-layer-offload class per its own text, n/a;
`sudoingX/qwen38-mtp` — a llama.cpp flag on Qwen3.8-27B, different model and stack, n/a.

### What the eleventh pass did not find

No new decode-side lever — the fifth consecutive pass with an empty hands-down column. What it
added: the head-parity check that retires the output head as a suspicion (item 65 — MAD is
already at 81.5 % of spec there), the VBIOS auto-boost triage rule and the toolchain-bump
register-budget gate (item 66), the sixth citation of the union-growth premise plus external
validation of MVR_DEDUP's zero-cost reuse half (item 68), and the free-running-transfer gate
rule from a sibling-architecture paper (item 69). The 600 plan is unchanged:
**O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**.

### Card-session list, amended (eighth time)

- The free-running-transfer rule (item 69) attaches to **every** kernel-level session on the
  list: `window_ab`/profiler numbers are screening only; the referee stays the free-running
  bench at unchanged acceptance.
- MVR_DEDUP's re-pair (item 44) keeps its first place, now with item 68's external validation:
  window-internal expert reuse is free by construction and raises no exactness question.
- Any future `device lost`/`sq_intr`/silent-corruption triage checks `pp_od_clk_voltage`
  and `freq1_input` first (item 66); any toolchain bump re-runs `tools/shaderstats.sh`
  over the whole kernel set before benchmarks (items 56, 57, 66).
- The output head is **off the suspicion list** (item 65): at ≈ 81.5 % of spec bandwidth it is
  not where a 600-tok/s plan finds its milliseconds.

## Twelfth pass, 2026-12-19 (the GDN-MoE verify-length literature, and the first pass that ships a tool)

DDG flaked on both queries this pass (yahoo/startpage timeouts, as in passes eight through
eleven); the sweep ran via direct pulls — the arXiv API over MoE-speculative queries sorted by
submission date, a GitHub repo search over `qwen4exp` by push date, and the two READMEs/commit
logs those searches turned up. For the first time since the sixth pass, a lever-shaped idea
survived triage and went into the tree — as a **host-only tool** (`tools/draft-table.py`), the
same shape as `tree-position.py` (sixth pass) and `expert-bytes.py` (seventh pass). The
headline is HybridSpec: the first paper on MAD's exact architecture class (hybrid GDN + MoE,
35B-A3B, sibling Qwen3.6-35B-A3B) to make the verification *length* the central knob and to
measure how badly verify time grows with it on this class of model — and the first to say the
operator's job is a *measured* draft-length table, which MAD now has a tool for.

| # | Finding (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 71 | **HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models** (arXiv:2611.04055, 2026-11-02): on the GDN+MoE sibling (Qwen3.6-35B-A3B + DFlash), verify time grows **+71 % from length 4 to 16 — almost entirely in the GDN and MoE layers** — vs 4–6 % for a dense Qwen3-4B target; every GDN layer must update its recurrent state at every token and recover it at the accepted-prefix end, and MoE cost depends on experts known only once verification runs. Their fixes: (a) select the verification length **on the GPU from draft-side acceptance estimates and measured target latency**; (b) run length+1 up to the first MoE router and use a **routing correction** on observed assignments to decide whether to keep that token, running the rest of verify only on selected tokens; (c) block-parallel GDN kernels that avoid storing state after every token | Half (a) is the **knob class** — depth selection changes no committed token under the standard acceptance rule, the same class as MAD's fixed `--spec 2` — and it validates the plan's premise that the verify window is the live cost axis (MAD's own B8/round-profile data prices width 2→3 exactly this way). Half (b) is an **exactness reject (ninth)**: deciding mid-window which tokens the target verifies on observed expert assignments moves the committed distribution (beside items 14, 21, 34, 37, 49, 64, 68) — and it presumes per-router staging MAD's window does not have. Half (c) re-appears as MAD's own `gdn_delta_win`/`xp_gdn_chunk` window kernels — a fourth external statement that the chunked GDN window is the right shape. The +71 %-for-4→16 measurement is the **first same-class curve behind the plan's fixed shallow depth**: MAD measured depth 3 below depth 2 free-running, and this paper explains why the GDN+MoE verify penalty compounds with width | **recorded**; (a) feeds the tool below, (b) rejected on exactness, (c) confirmation |
| 72 | **TableTune: Measured, Self-Correcting Draft-Length Tables** (arXiv:2610.38968, 2026-10-28): time the decode step at every batch size × draft length on the serving path, compute the table that maximises throughput in minutes, and **rebuild it live from accepted-guess telemetry**; ≥ 94 % of the best fixed length at every load where hand tables lose up to 18 % on MoE models | The serving-load half is n/a (MAD is batch-1 desktop), but the discipline — **measure the table, don't guess the depth** — is exactly what item 71's knob needs, and MAD already keeps both measured halves on disk: free-run round logs (`spec::RoundLog` with per-round `accepted`, `draft_ms`, `verify_ms`) and the per-depth endpoint sweeps (`bench/results/*/spec{0..3}.jsonl`). **Shipped host-only as `tools/draft-table.py`** (see below): `PREDICT` reconstructs the acceptance staircase from a round log (min(accepted, D)+1 per round, chain model past the observed width, margin-gate censoring reported) over a fitted round-time model (draft step × D + v0 + vc × width + host); `MEASURED` aggregates the endpoint sweeps per prompt × depth and marks the best. Run on the repo's own `bench-local-rounds.jsonl`: depth 1 → 266 tok/s predicted, depth 2 → 291 against 300 measured over the same rounds; on the B7 sweep the `reason` prompt's best depth is **3 (360.8 vs 346.2 at depth 2)** where `copy` peaks at 2 — per-prompt-class depth is a real axis MAD's fixed serving depth flattens | **implemented, host-only**; the table is screening, the free-running bench stays the referee (item 69) |
| 73 | **How Predictable Is Expert Routing in MoE Models?** (arXiv:2612.13265, 2026-12-08): across 18 MoE models, ≈ 90 % of expert activation is predictable for the next token, decaying to ≈ 17 % at 64 steps; a trained predictor recovers about half of one-step-ahead predictability; planning over windows of tokens with cached experts saves 12–14 % decode time "for a single user over a slow link" | The payoff half is **offload class, n/a** (MAD is VRAM-resident, no slow link). The predictability curve is a **diagnostic ceiling for R3's drafter legs**: router-lookahead value decays with horizon, which independently supports the plan's short chain over deep trees — a tree leg past depth ~3 is asking for routing information the model does not carry. The trained-predictor result is a training result, n/a to this project | **recorded as a diagnostic**; no code |
| 74 | **Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models** (arXiv:2610.38981, 2026-10-28): across 10 sparse MoE models, verify cost is governed not only by activated-expert bytes but by **temporal overlap across draft tokens** and GPU execution dynamics — routing overlap makes unique expert counts fall below the independence prediction (modelled with max-entropy IPF to < 4 % error), and on H100 **L2 absorbs repeated reads of co-routed experts**, so MoE layers take a smaller share of runtime than of weights at low batch | A **counterweight to the byte model**, and the first pass to name the mechanism that shrinks MVR_DEDUP's upside: `tools/expert-bytes.py` (item 36) fits round time to Σ distinct experts × bytes, and if L2 already absorbs a share of the co-routed re-reads, the dedup saving is smaller than the distinct-count delta implies. This does not retire O2/dedup — MAD's window reads are inside one submission and the card's 96 MB Infinity cache behaviour is unmapped on gfx1100 — but it sets the reading rule for the O2 run: **fitted bandwidth above ~100 % of the distinct-byte model means L2 is absorbing, and the dedup ceiling is lower than the byte count says**. The IPF unique-count model is a third external instance of the union-overlap family behind R3's gate (items 3, 36, 51, 64, 68) | **recorded as a reading rule for O2**; no code |
| 75 | **RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding** (arXiv:2612.01990, 2026-12-01): training-free self-speculation with a three-level hierarchy — historical verifier feedback skips low-impact FFN layers in later rounds, router statistics assign **per-layer expert budgets**, router scores pick active experts; the full target verifies under the standard acceptance rule, "preserving its output distribution" (1.55× on their models) | The draft-side half is in principle the exactness-safe class (drafts change, commits don't) — but it needs a *self-spec* path built by surgery on the target, and MAD's drafter is the in-file MTP block whose expert share is already tiny (0.058 GB per draft step, `research/00`): halving MTP expert reads saves ~29 MB of a ~2.7 GB round. The verifier-feedback-skip half changes what the target computes in later rounds — exactness reject class. The per-layer-budget idea's only MAD-resident echo is that the router is already cheap relative to the expert load (item 61's warning stands) | **recorded; rejected as a lever (value + exactness)** |
| 76 | **`sasasin/sinference`** (pushed 2026-12-19, same day): zero-dependency Go + Vulkan 1.4 engine, pure-Go SPIR-V 1.6 generation, specialising for Qwen3.8-Flash-Next UD-IQ2_XS on one RX 9700-class R9700 (RDNA4): 48-layer single submit, GPU doorbell, fixed-segment GTT, three-tier VRAM/SysRAM/NVMe expert caching with a learned hotness profile, two-stage coarse-to-fine QSA, **6,258 tok/s prefill at 16K / ~6,000 at 960K, decode 125–173 short / >100 at 960K with speculation**, 0-ULP/KL oracle gates | Different model (Flash-Next, not Qwen4-35B-A3B) and different silicon (RDNA4 CoopMatrix, not MAD's gfx1100 Vulkan path) — the sibling-architecture transfer rule (item 69) applies to its numbers. Two confirmations for MAD's own choices: their **`-draft-vocab` shortlist** (~59K tokens cut the MTP draft head from the full 248,320) is the same class MAD already runs at 40,960 + 8,192 ring (TODO 6.2/B6) — third engine to converge on the shortlist, and MAD's is wider; their expert hotness profile is **offload class, n/a** (MAD is VRAM-resident — the item-62 triage rule's family). Their prefill rate on R9700 joins the R9700 rows in `research/2026-12-12-hs2-r9700.md`/`ma4-r9700.md` as context for lever 3, and the pure-Go SPIR-V route is a curiosity MAD's ACO/Vulkan pipeline does not need | **recorded as confirmation**; no lever transfers |
| 77 | **The abddba ledger's 2026-12-19 commits** (since the tenth pass read): an occupancy-scan VGPR/spill snapshot + `occ_ab` logs (already item 56's subject) and a new README "memory-quality" section (longctx-proxy echo baseline, how to measure) | One line: the memory-quality section is a measurement-hygiene addition to a Strata-lineage ledger, no new lever; the occupancy-scan commits close item 56's loop publicly (harness + dumps shipped) | **swept; nothing new** |

Also swept in one line each: **LoopSeer** (2612.10513 — budgeted forest verification for *looped*
MoE; already folded into the patch docs at the seventh pass, no new delta); **MiniMesh**
(2612.03838 — Apple Silicon cluster interconnect class, n/a); **FastAFD** (2611.07149 —
attention-FFN disaggregation on rack-scale NVLink, n/a); **2612.24012** re-swept (no new
version); `urakozz/intel-arc-inference-server` (Intel Arc B70 — different silicon, n/a);
`drwolfen/radiance-vllm-qwen4exp` (R9700 vLLM with tiered PCIe offload — offload class, n/a).

### Done this pass (safe, host-only — no engine code)

- **`tools/draft-table.py`** (new, 244 lines): the measured/predicted draft-length table
  described in item 72 — `PREDICT` from free-run round logs, `MEASURED` from per-depth
  endpoint sweeps. Pure Python over existing JSONL files; reads nothing the engine writes
  differently, touches no kernel, and is referenced by no crate. Verified against the repo's
  own data: `PREDICT bench-local-rounds.jsonl` reproduces the measured 300 tok/s within the
  fitted model (291 predicted at depth 2), and `MEASURED` on the B7 sweep recovers the known
  depth-2 peak on `copy`/`long` and surfaces `reason`'s depth-3 preference. No engine code
  changed; `cargo check --workspace` green.
- Everything else this pass is record-keeping: the ninth exactness reject (item 71's routing
  correction), the O2 reading rule for L2 absorption (item 74), and the horizon-decay
  diagnostic behind R3's short chain (item 73).

### What the twelfth pass did not find

No new *engine* lever — the sixth consecutive pass without one. What it added: the first
same-class verify-length curve for GDN+MoE (item 71), a shipped host tool that turns MAD's
existing round logs and depth sweeps into a draft-length table (item 72 — the first code of
this IDEAS series to pass triage and land), a reading rule that bounds MVR_DEDUP's upside from
the L2 side (item 74), and a horizon-decay diagnostic that supports the plan's shallow chain
(item 73). The 600 plan is unchanged: **O2 per-window run → GDN fusion set → R3 tree →
I2/S5(c)** — with the O2 run now carrying two reading rules (item 74's L2 counterweight over
the byte model) and the card session's first move still MVR_DEDUP.

### Card-session list, amended (ninth time)

- The O2 per-window run reads `tools/expert-bytes.py`'s fitted bandwidth **against the
  distinct-byte model with item 74's rule**: an implied bandwidth comfortably over the
  distinct-byte prediction is L2 absorption, not free speed — the dedup ceiling shrinks with it.
- R3's tree legs keep the short-chain reading: item 73's predictability decay (90 % at one
  token, 17 % at 64 steps) is an external bound on how much routing information a deep tree
  can exploit.
- Any future dynamic-depth question starts with `tools/draft-table.py` on fresh round logs —
  the table is the hypothesis, the free-running bench (item 69's rule) is the referee.

## Thirteenth pass, 2026-12-19 (the FLA fused-GDN trick, the GDN-2 family, and two more route-prior negatives)

DDG worked on one query this pass (the GDN sweep) and flaked on the rest, as in passes
eight through twelve; the rest of the sweep ran via direct pulls — the arXiv API over
MoE-speculative queries by submission date, a GitHub repo search over `qwen4exp` by push
date, the Speedy changelog, and the sinference commit log (PRs #54–56 merged 12-19 13:36
UTC, after the twelfth pass read). One lever-shaped item survived triage and landed as a
**design note in the fusion patch's evidence series** plus an F21 filing — still no engine
code, the seventh consecutive pass without one; every candidate this pass was either
confirmation, offload/prefill class, or arithmetic-changing.

| # | Finding (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 78 | **The GDN-2 family** (NVIDIA research page 2026-12-09, "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention"; the Flash-GDN2 companion paper; "The Query Knows What to Forget"): channel-wise erase gate `b_t` and write gate `w_t` replace the scalar tie, generalizing GDN and KDA; Flash-GDN2's Blackwell suite spans dense 512–128K prefill, **streaming/tiled-16 decode**, **Light-First DFS tree verification**, and FP8 state pooling at 0 spills, with 4.2–6.1× over cuDNN FROST at T=1 decode (6,484 GB/s on B200) | The architecture change is a **model change** — MAD's checkpoint carries the scalar-gated delta rule, and swapping the gate structure means a new model and retraining, the same class as every training-time reject (items 14, 21, 48, 64, 75). The kernel suite is Blackwell CuTe DSL, not portable to gfx1100 Vulkan. Two shape confirmations for the record: their T=1 decode at 0 spills is the **occupancy/spill discipline at the draft step** (items 56, 57, 66) appearing on a third silicon, and "Light-First DFS tree verification" is yet another engine converging on light-first tree ordering for R3 | **recorded as confirmation + a watch-list line**; no lever (model change + wrong silicon) |
| 79 | **FLA's fused GDN path: "fusemaxxed" + the similarity-transform trick** (Eric Alcaide's write-up "Accelerating GatedDeltaNet Inference by 1.15x" + Simon Veitner's algorithm post, landed as an FLA PR): in the chunked WY algorithm the gated coupling matrix `N = I + tril(β·Γ⊙KKᵀ)` is a similarity transform of the ungated `M = I + tril(β·KKᵀ)` — `N = G M G⁻¹` with `G = diag(exp(gᶜᵘᵐ))` — so `N⁻¹ = G M⁻¹ G⁻¹` and the `BT²` per-element exps collapse to `2·BT` diagonal scalings (3,968 fewer exp ops per BT=64 chunk); layered on a single kernel that keeps the solved `A` in registers end-to-end ("fusemaxxed", inference path only), giving 1.11–1.12× geo-mean on H100 and 1.26–1.40× at short T where launch overhead and HBM traffic dominate | Checked against MAD's own code. **Not a decode lever**: `gdn_delta_win` runs windows of ≤ 4 columns and never solves a gated coupling matrix (its 4 `exp(` calls are per-column gates), so there is no `BT²` to save — the trick's home is a chunked path. MAD has exactly one: the F21 experiment `xp_gdn_chunk` (prefill GDN in 64-token chunks on the cooperative-matrix path), which computes `c_ti = b_t (A_t/A_i) k_i·k_t` with per-element `exp(al[t] − al[i])` at lines 149/163/183 — the identical pattern. But `xp_gdn_chunk` is already a number-format experiment (f16 operands, the file's own header says so) gated by the f64 oracle + KL route, and the similarity transform is a **second arithmetic change stacked on the first** — it would move bits twice over with two referees confused. Prefill is lever 3's ≈ 4.5K → 6K tok/s story, not the 600-decode goal. The "fusemaxxed" half — one kernel, intermediate kept in registers, zero HBM traffic for the coupling matrix — is an external statement of the fusion patch's thesis (fewer kernels, intermediates never leave the register file), on Hopper instead of gfx1100 | **recorded**; the fusion thesis half lands as the thirteenth-pass evidence addendum in `patches/gdn-fusion-strata-0007.md`; the trick half is filed under F21/lever 3 as a design note with the arithmetic gate, NOT BUILT |
| 80 | **Speedy 0.7.4** (`DevDock-AI/Speedy`, 0.7.4 released this week): the Qwen4 family gets new GPU kernels for Q4_K/Q5_K/Q6_K/Q8_0 experts **ported from Strata (MIT), bit-identical, on by default** — +2–3 % on RTX 3080 (220.8 → 227.4 two-card, 161.5 → 164.6 one-card, 40 replayed agent requests); and 0.7.3's ledger shows the **route prior turned off by default for Qwen4 on small cards** — it had traded accuracy for speed (#64), and without it those cards write slower (≈ 183 → 144 tok/s on the 10 GB card) but "answers follow the model more closely" | Different silicon (RTX 30, no WMMA-of-this-class parity with gfx1100's measured shape) and their two-card number is offload class (10 GB of experts over PCIe), n/a per the standing rule. The load-bearing line is the route-prior reversal: a **second engine to ship the accuracy trade back off** after MAD's own MOE_KQ_F16 revert on Qwen4 and the "a path over the limits is not a default" audit rule (ninth pass) — the pattern is now three engines (MAD, Speedy, and the Strata-lineage Q4_OPT router-negative warning of the tenth pass) each re-discovering that router-side shortcuts cost distribution quality first. The bit-identical-Strata-kernels half confirms MAD's own merge-from-Strata discipline is the industry shape | **recorded; one more citation for the no-exactness-trade rule**; no lever transfers |
| 81 | **The sinference delta after the twelfth pass read** (`sasasin/sinference`, PRs #54–56 merged 2026-12-19 13:36 UTC, after `0118f6c`): zero-copy checkpoint `idxPooled` + integer BPE + segment token cache (server class); small-T HC Down+Inject prefill kernel with `MinPrefillTokens=64` and medium-T MoE pre-stream (prefill class); double-buffered parallel H2D/D2H reclaim, resident small ws/ring, and **0-spill GDN T=1** (their R9700 offload stack) | The reclaim and prefill halves are offload/prefill class, n/a by the standing rules. The one line that matters: **0-spill GDN at T=1** — the draft step — is item 78's confirmation from a second direction and the third engine this week whose GDN kernel work is gated on the register/spill budget (items 56, 57, 66); MAD's `gdn_delta_win` occupancy was last scanned under item 56's harness, and the fusion patch's piece 3 (split rec) is exactly the shape that buys VGPR headroom. The tokenizer/server-cache work is out of the decode scope | **swept; the T=1 spill discipline joins the fusion patch's evidence series** |
| 82 | **Nemotron 3.5 Super and Lightning** (arXiv:2610.38095): open hybrid Mamba-Transformer MoE models, 120B/12B-active multimodal and 30B/3B-active text, both with native speculative decoding and a distillation-first pipeline | A model report for the sibling class — Lightning's 30B/3B-active shape is the nearest published neighbor to MAD's 35B/3B class, and "native speculative decoding designed in" is the same premise MAD's in-file MTP block implements. Nothing transfers as a lever: no training happens in this project, and the deployment details are serving-stack class | **swept as class confirmation** |

Also swept in one line each: **"The Query Knows What to Forget"** (a second erase direction
for linear attention — model change, n/a); **SpecZip / CCAMoE / SpecFit / Prefetch-Steered
Routing** re-swept on the arXiv date sort (all already item 64's offload/training rejects,
no new versions); `xxDoman/strata-gfx906` (gfx906 launcher patch — wrong generation, n/a);
`Anothers/llama.cpp-strixhalo` (gfx1151 Strix Halo — different silicon, n/a);
`Zar-Manah/Local-Quen4-35B-Apple-M4-Engine` (Apple M4 — different silicon, n/a);
`Encapsulate/qwen4-35b-a3b-maya-v100` (V100 Q8_0 — different silicon, n/a).

### What the thirteenth pass did not find

No new engine lever — the seventh consecutive pass without one. What it added: the first
external statement of the fusion patch's register-resident thesis from outside the
Strata lineage (item 79's "fusemaxxed" half), a concrete prefill design note for F21 with
its arithmetic gate (item 79's trick half — `BT² → 2BT` exps in the chunked coupling
solve, filed not built), the GDN-2 family as a watch-list line with two shape
confirmations (item 78), a second engine reversing an accuracy-for-speed router trade
(item 80 — the no-exactness-trade rule now has three engine citations), and the T=1 GDN
spill discipline arriving from two directions in one day (items 78, 81). The 600 plan is
unchanged: **O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**.

### Card-session list, amended (tenth time)

- The fusion set's piece 3 (split rec) now carries a third citation for its VGPR-headroom
  premise: items 56/57's occupancy prior, item 78's 0-spill T=1 GDN on Blackwell, and
  item 81's 0-spill T=1 GDN on R9700 — every engine touching GDN decode or draft kernels
  this week gates on the spill budget.
- Any future F21/lever-3 GDN prefill work reads item 79 first: the ungated-solve +
  diagonal-rescale form is available, but it is an arithmetic change stacked on the
  experiment's existing number-format change — one referee at a time (f64 oracle, then
  KL), never both at once.
- The no-exactness-trade rule (items 80's second engine citation beside MAD's own
  MOE_KQ_F16 revert and the Q4_OPT warning) stays absolute: no router-side or
  eligibility-side shortcut ships without the KL gate, at any speed.

## Fourteenth pass, 2026-12-19 (the stew675 audit campaign past r568, the post-read sinference delta, and the baseline engine's own qwen4exp month)

DDG flaked on two of three queries (startpage timeouts — the pattern of passes eight
through thirteen continues); the sweep ran via direct pulls: the stew675 commit log
(r561–r570, all dated 12-18/12-19), the r569 resolution commit in full, the new
HIGH-SPEED.md, the sinference commit log and PR #58's body (merged 16:23 UTC, after the
thirteenth pass's 13:36 read), a GitHub repo search over `qwen4exp` by push date, a
commit search over the baseline engine's own `qwen4exp` history, and the arXiv API over
MoE-speculative queries by submission date. One gate-calibration data point and one
reading rule survived triage; still no engine code, the eighth consecutive pass without
one.

| # | Finding (source) | Records / code say | Verdict |
| --- | --- | --- | --- |
| 83 | **stew675 r569/A5 + the new HIGH-SPEED.md** (`stew675/llama-cpp-rdna-boosts`, r569 12-19 15:12–15:26 UTC, after the eleventh pass's r566–r568 read): the correctness-audit campaign (#558) continues — A5 resolves with `LLAMA_SEQPAR` shipping the **exact F32 gather wire as the default**, bit-identical across the 2/3-device Flash-Next **and Qwen4-35B-A3B** matrix (0.000000 / 99.990–100.000 %; greedy text identical); the bf16 gather wire stays an opt-in lossy arm; the **per-site BF16 wire was explored and declined** (attention KLD 0.012924, FFN 0.012326, both 0.012732) against the repo's delivery limits (mean KLD ≤ 0.005, same-top-p ≥ 98.0 %); a Qwen4-35B-A3B shared-expert gate mark puts the UD quant family on the OFF graph's MMB family (fixes 0.020393 / 94.608 % at ub512). The new **HIGH-SPEED.md** catalogues every lossy switch as an explicit opt-in under the driving rule *"Any change that trades speed for correctness must never be enabled by default"* — and the catalogue carries the very switch families MAD already reverted: `GGML_CUDA_MOE_KQ_F16` (legacy f16 WMMA routed experts — MAD's MOE_KQ_F16 revert, exactness rejects 5–7) and `GGML_CUDA_MMB_HC16` (RDNA3.5 hyper-connection BF16 side copies, lossy long-prompt prefill). The doc also states their default-on decode paths are already at full speed and the lossy dense arms only activate above token-count floors (128/512) — decode is not traded | Multi-GPU seqpar is n/a on a single card. What transfers is the discipline, and it arrives with an **external gate-calibration pair**: MAD's release KL gate (`crates/engine/tests/kvq8.rs`: mean KL ≤ 2e-2, worst ≤ 0.25, top-1 ≥ 95 %, \|ΔNLL\| ≤ 0.02) is **looser** than stew675's delivery limits (mean KLD ≤ 0.005, same-top-p ≥ 98 %) — their 0.0127 decline would *pass* MAD's mean gate. That is not an argument to tighten MAD's gate (a gate change is engine behaviour and gets its own box), but a calibration note: the two engines bracket the plausible lossy band from both sides, and neither ships it | **recorded**: the no-exactness-trade rule gains a fourth engine citation and a published delivery limit; the gate-calibration note joins the card-session list. No lever |
| 84 | **stew675 r570** (12-19 16:15–16:22 UTC): issue #563 resolved — RDNA2/no-P2P cross-device copies stage through host; the staging pipeline declines a no-events backend | ROCm multi-device staging class, n/a for MAD's single-card Vulkan stack | **swept in one line** |
| 85 | **sinference PRs #57 and #58, merged after the thirteenth pass's read** (`sasasin/sinference`, R9700/gfx1201, same `qwen4exp` family): #57 pipelines the PLE prefetch across prefill chunks and coalesces 4 KiB O_DIRECT reads (io_uring) — prefill class, lever 3's story. #58 adds `QSADecodeScorerSDotShader()`: an RDNA4 hardware `OpSDot` (`SDotPacked4x8`) QSA block-indexer scorer — 4 lanes/block aligned with the per-32-dim Q scales, 16 B-aligned loads, **0 LDS, 0 workgroup barriers, VGPR=72, Spill=0, W/SM=16**, with an S8 fallback; plus `promoteSessionIdxPoolS8ToVRAM` — after transient prefill buffers free, promote all 12 QSA S8 indexer pools (~432 MiB at 960K) into ReBAR GDDR6 in one batched copy, shedding up to 3 cold tail expert segments to SysRAM. Measured: 960K scorer 88.2 → 33.5 µs/layer at T=1 (2.64×) and 167.0 → 76.5 at T=4 (2.18×); 960K steady decode 24.18 → 40.21 tok/s; **top-512 overlap ≥ 99.41 % vs FP32 Q** as the selection-fidelity acceptance | Checked against MAD's own records on all three halves. (i) The instruction is RDNA4-only — MAD's gfx1100 has no `OpSDot`; not portable. (ii) MAD's indexer scoring geometry is **already audited** (`research/2026-12-11-decode-attention.md`: the `i128x16` finalist, −0.92 % three-column, every layout through the resource screen with zero scratch and spills), and MAD's indexer keys are already Q8_0 (`research/00`: 0.34 GiB at 131072) — the S8-pool half is built. (iii) The promotion half is tier/offload class — the family of the standing rejects (CCAMoE, Prefetch-Steered Routing, items 64 and the thirteenth-pass sweep), and MAD already carries the tiered cache (T2, `attn/sparse.rs`'s `shallow_limit`/ring forms). What does transfer is their **acceptance metric**: a quantized indexer scorer ships only at ≥ 99.41 % top-K overlap against the FP32 reference — a selection-fidelity bar MAD's own indexer replays (2,400 positions, zero differing) enforce on *bits* but have never priced on *selections* | **recorded**; the selection-overlap metric joins the card-session reading rules for any future indexer retune. No lever (wrong instruction set + already-built halves) |
| 86 | **The baseline engine's own `qwen4exp` month** (llama.cpp commit search, 58 hits total; the nine newest all postdate MAD's baseline pin `a4e5552db`/build 12980 of 12-04): #33710 (12-09) re-fuses the SIGMOID→SCALE→hc_post chain on Vulkan; #34164 (12-10) direct depthwise conv for the PLE conv; #33007 (12-10) QSA selection through K/V row lists; #34461 (12-12) hyper-connection norm kept on the layer's device; #34421 (12-14) internal `ggml_internal_top_k_rows` op on Vulkan; #33695 (12-16) **Dflash2 support fix for Qwen4-35B-A3B**; #34916 (12-18) reject PLE metadata with overlapping head ranges; #34462 (12-18) NextN hidden-state width separated from `n_embd_out`; #34171 (12-19) small im2col rows on Vulkan | This is the first pass whose sweep source is the **baseline's own delta** rather than a third-party engine — relevant because the 600 goal is defined against this baseline, and every baseline fix narrows MAD's relative lead. Direction check, one by one: the hc_post re-fusion and the top-k-rows op are the same fusion/shape class MAD's kernel family already carries (`pf_hc_post`, the `attn_topk*` family audited under item 85's decode-attention note); the QSA row-list attention confirms MAD's sparse dispatch shape (`attn/sparse.rs`'s slot/row-list tiered forms); the PLE dw-conv confirms MAD's `ple_mix`/`pf_ple_conv` kernels; the Dflash2 fix lands on a door MAD **closed by measurement** (items 41, 45, 59, 65; `bench/DFLASH2-FINDINGS.md`: DF 158–207 against MTP's 246–268 — a baseline support fix cannot reopen it); #34461 is multi-device placement class, n/a; #34916/#34462/#34171 are validation/internal/prefill-vision class | **recorded as one item**: no new lever on either side; the value of the sweep is the direction confirmation — the baseline is converging on the same shapes MAD bet on, from the llama.cpp direction |
| 87 | **Three new `qwen4exp` repos** (GitHub push-date search): `Virathamere/hawk-llm` (pushed 12-19 16:04 UTC) — the first *Rust* `qwen4exp` engine, on a Ryzen 7 H 255 + Radeon 780M UMA iGPU (gfx1103, 12 CU, 16 GB carve-out): WGSL→SPIR-V via `naga`, Zen4 AVX-512 dequant+dot on RAM-resident overflow experts, PLE fully mmap'd in RAM, 4 hyper-connection streams held in high precision, MTP reading the HC streams; `xiaozhexiang520-lgtm/llama-cpp-qwen4exp` (12-16) — an empty scaffold (3 files, CI only); `overdoingism/llama-Frankenstein` (12-16) — RDNA4/gfx1201 extra patches on stew675 (fp8 prefill, faster spec decoding) | hawk-llm is offload class on different silicon (a 35B does not fit a 16 GB carve-out; experts run on DDR5 behind AVX-512) — n/a as a lever by the standing rule, but a shape confirmation: Rust host + RDNA3 Vulkan + the same HC/MTP/PLE handling MAD carries, from an independent author. The Frankenstein fp8/spec arms are RDNA4 + prefill class (item 12's lever-3 story); the scaffold repo has nothing to read | **swept**: hawk-llm recorded as confirmation; the other two one-liners |
| 88 | **arXiv and record one-liners**: 2612.24012 (12-15) — interconnect boundness attribution for MoE decode, SoW→cluster fabric sizing; its one transferable line ("replicating the always-on shared expert removes a structural serialization bottleneck") is a multi-device idea — MAD's shared expert is resident in the trunk dense and read every token (`research/00`); **TableTune v2** (2610.38968v2) checked against the twelfth pass's v1 read — same class (batch-size-conditioned draft-length table + live controller for vLLM serving), no change to MAD's single-stream `tools/draft-table.py` shape; `abddba1313-art` 1b2789c9 (12-19 04:23 UTC) — digest-fidelity + longctx-suite (legacy) + two awesome lists, record-keeping class; `DevDock-AI/Speedy` — zero commits since the thirteenth pass's 0.7.4 read | — | **swept in one line each**; the TableTune v2 check keeps item 72's tool as it is |

### What the fourteenth pass did not find

No new engine lever — the eighth consecutive pass without one. What it added: the
no-exactness-trade rule's fourth engine citation with a published delivery limit and a
gate-calibration pair against MAD's own release gate (item 83), a selection-fidelity
reading rule from the only same-family decode PR of the day (item 85), the first sweep of
the **baseline engine's own post-pin `qwen4exp` delta** — a direction confirmation that
llama.cpp is converging on MAD's shapes from the other side (item 86), and a fourth
same-week citation of the fusion patch's register/spill-budget premise, now from a
different kernel family (the QSA scorer, not GDN — `patches/gdn-fusion-strata-0007.md`
addendum). The 600 plan is unchanged: **O2 per-window run → GDN fusion set → R3 tree →
I2/S5(c)**.

### Card-session list, amended (eleventh time)

- Any future indexer-scorer retune (after O2 or the fusion set) prices its selection
  change the way sinference PR #58 did: top-K overlap against the FP32 reference (their
  bar: ≥ 99.41 % at top-512) — MAD's replays enforce bit-identity on bits; the overlap
  metric prices what the bits *select*.
- Any future box that proposes tightening MAD's KL gate reads item 83's calibration note
  first: MAD's mean-KL 2e-2 beside stew675's 0.005 delivery limit brackets the plausible
  lossy band from both sides; a gate change is engine behaviour and gets its own box,
  never this series.
- The no-exactness-trade rule now carries four engine citations (MAD's MOE_KQ_F16 revert,
  the Q4_OPT router-negative warning, Speedy 0.7.4's reversal, and stew675's
  exact-by-default audit campaign with its lossy catalogue as a published artefact). It
  stays absolute: no router-side or eligibility-side shortcut ships without the KL gate,
  at any speed.

## Fifteenth pass, 2026-12-19 (the post-read sinference decode delta, and the first engine-side artefact of the series: the O2 per-window log writer)

Sources this pass: the stew675 release log (r571, after the fourteenth pass's r570 read), the
sinference commit log and PR bodies #59–#62 (merged 16:32–17:22 UTC, after the fourteenth pass's
read of #58 at 16:23), a GitHub commit search over the baseline engine's `qwen4exp` history, a
GitHub repo search over `qwen4exp` by push date, and the arXiv API — **the arXiv API returned
empty feeds on every query this pass** (a source failure, recorded as passes eight through
fourteen recorded their DDG flakiness; no paper verdicts are claimed for today).

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 89 | **stew675 r571** (released 12-19 16:36 UTC, after the fourteenth pass read): issue #571 — hub-header placement and warning cleanup, release/container infrastructure | The fourteenth pass swept r569 (the exact F32 seqpar gather wire default) and r570 (RDNA2 staging); r571 is the same audit campaign's infrastructure tail — no kernel, no switch, the HIGH-SPEED.md lossy catalogue unchanged | **swept in one line**; nothing transfers |
| 90 | **sinference PR #59** (merged 12-19 16:32 UTC): a 12:1 GQA-grouped Split-KV QSA decode attention kernel for their R9700 — two-stage SPIR-V, `local_size_x=384` (one wave per Q head), all 12 waves of a KV head's group cooperatively load the KV tokens **once** into bank-conflict-free LDS (cutting KV bandwidth, page-lookup and GTT-miss traffic by the GQA ratio), FP32 Q math 0-ULP against their batch kernel, `Spill=0`; T=1 microbench 215.3 → 43.9 µs (4.90×), the 960K profile's `QSA_Attn` 11.85 → 3.25 ms | The first **exactness-verified decode-attention kernel** from a sibling engine this week, and the class MAD's own decode attention already carries (the `attn_topk*`/`attn_sparse` family, audited in `research/2026-12-11-decode-attention.md` and under item 85's selection-overlap rule). The transferable shape is the question it raises, not a number: MAD runs GQA 8:1 (16 Q heads / 2 KV heads, `attn.rs`) with the sparse top-2048 row-list form — whether MAD's workgroups already share one cooperative KV load across a KV head's Q-head group is an **audit question for a future attention retune**, priced with item 85's top-K-overlap metric, not an assumption. Their instruction class differs again (RDNA4 + FP32 Q; MAD's decode path is the audited Q8_0-key geometry), so the RDNA4 rule (item 85) keeps it out of the default path | **recorded as a reading rule**; no lever without card + audit |
| 91 | **sinference PRs #60–#62** (merged 16:37–17:22 UTC): #60 decimates/throttles the 960K async KV promotion (kills the CPU/Queue-2 overhead); #61 prefill head-start chunking + contiguous spill restore + an off-heap direct-mapped hot PLE row cache (cold-start class, 0-ULP); #62 spill-adapt safety + prefill overlap | #60 is tier/long-context class — MAD's tests, gates and benchmarks stay at 131072 and the tiered cache (T2) is shipped; #61 is prefill/offload class (item 12's lever-3 story; their PLE cache serves NVMe-backed prompts of a different model); #62 is correctness/startup class | **swept in one line each**; none decode-relevant for 600 |
| 92 | **The baseline engine's `qwen4exp` delta since the fourteenth pass read**: #34647 (12-15) enables loading Hadamard-folded-weight Qwen4-Exp GGUFs (the loader previously rejected them); #34896 (12-17) cuda compiler warnings; nothing else | #34647 is a baseline **loader-compatibility** fix for GGUF *variants* MAD does not serve — MAD loads its own verified UD-IQ4_XS file; no decode-path contact. The direction confirmation of item 86 stands: the baseline keeps converging on shapes and fixes MAD does not need from it | **swept**; no lever |
| 93 | **Repo search over `qwen4exp` by push date**: nothing new since the fourteenth pass — `Virathamere/hawk-llm` pushed 16:41 UTC is the same repo already recorded (item 87); `urakozz/intel-arc-inference-server` is Intel Arc silicon (wrong instruction set class); `drwolfen/radiance-vllm-qwen4exp` is a vLLM-class engine, last pushed 12-09 | — | **swept in one line** |

### The one artefact this pass: `--expert-windows`, the O2 per-window log (built, safe)

The 600 plan's first step (O2) has always needed a **per-window expert log**: the aggregate
profile (`--expert-heat`, item 8) says concentration is real but unpredictable across layers,
and the open question — how many unique experts a *window* activates per layer, against that
window's wait — was answerable only from a server run. The fourteenth pass and the ones before
left it as the first card-session item.

Reading the code this pass showed the measurement half already exists and was never serialized:
`Decoder::set_expert_log(8)` (the sampling `--expert-heat` turns on) records every sampled
window's routed experts, `ExpertIds::distinct()` already counts the **unique experts per layer**
of a window, and `round_end` already pushes an `ExpertRound { cols, taken, distinct, trunk_s,
round_s }` into `Stats::experts` — but the server only ever wrote the *aggregate* heat profile
(`write_heat`) and the round log; `Stats::experts` died in memory at the end of every request.

This pass adds the writer — the safe half of the O2 item:

- **`--expert-windows FILE`** (server): appends one JSON line per sampled window — `pos`
  (joinable with the round log's positions), `cols`, `taken`, `distinct[40]` (unique routed
  experts per layer), `trunk_ms`, `round_ms`. It implies the every-8th-window sampling of
  `--expert-heat` but needs neither that flag nor its profile; the two can run together.
- **`ExpertRound.pos`** (engine): the window's first-column position, the one field the sample
  lacked to join with `RoundLog`; the round log and the expert log then read against the same
  positions, so the O2 question (unique experts vs the window's wait vs what the round committed)
  is one `paste` away.
- **No generation changes**: the samples ride the recording path that already exists; with both
  flags off nothing is allocated, sampled or written. `cargo check --workspace --all-targets`,
  `clippy -D warnings` and the `rounds`/`args` unit tests are green (the writer has a unit test:
  append semantics, field shape, the empty-sample no-op).
- The line-count lint (`tools/lint-lines.sh`: baseline files may shrink, never grow) forced the
  option lists out of `args.rs` (446 lines) into the new `known_options.rs`, leaving `args.rs`
  at 384 — the repo's own rule that new code goes into new files, applied; `lint-server-flags.py`
  reads the lists from their new home.

What this does **not** do: it cannot answer O2 by itself — the measurement still needs the card
session the rules reserve for it (and the card was not touched this pass, no model run). What it
does is remove the code half of the blocker: when the card session runs, `--expert-windows`
beside `--expert-heat` produces exactly the per-window log O2's bar (≥ 1 ms of routed load waits
per window at 131072) and R3's gate (unique experts per window per layer) were written to need.

### Card-session list, amended (twelfth time)

- The O2 run now has its consumer half built: run the server with `--expert-windows` (and
  `--expert-heat` for the aggregate side-by-side), and the per-window unique-expert counts land
  in one JSONL file beside the round log — the join key is `pos`.
- Any future attention retune (the `attn_topk*`/`attn_sparse` family) reads item 90 first: the
  cooperative-KV-load shape is a question to audit in MAD's own kernels, priced with item 85's
  selection-overlap metric, before any kernel work.
- The 600 plan is unchanged: **O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)**. This
  pass moved the plan's first step from "needs a code change too" to "needs only the card".

## Plan update, 2026-12-19 evening — the GDN theme closes; the future kernel project is the two GDN mat-vec bodies

The fusion set and the geometry sweep after it are closed by measurement: three measured negatives,
each bit-exact, each rejected by the endpoint referee (MV_COLZ, GDN_CONV_BA, 256x2 — PROGRESS.md,
patches/gdn-fusion-strata-0007.md). The 600 plan's GDN step is spent; the plan continues
**O2 per-window run → R3 tree → I2/S5(c)**. What remains of the GDN mass is a future kernel
project on the two mat-vec dispatch bodies, and its premise is already priced (step 8, cardless,
`tools/card-20261219/step8-gdn-mv-census.sh`):

| dispatch | kernel, shipped shape | µs/round 18K (2/3 col) | bytes/window | GB/s | share of the round's effective rate |
| --- | --- | --- | --- | --- | --- |
| gdn_qkvz | `mvd_q5_k`, 12288×2048 Q5_K, rpg 64, 256 threads | 1380 / 1387 | 519 MB | 376 / 374 | 81 % at 20K, **93 % at 240K — read-bound** |
| gdn_out | `mvd_q8_0`, 2048×4096 Q8_0, rpg 16, wg 256 | 1153 / 1194 | 267 MB | 232 / 224 | **49–57 % — half the rate** |

- **gdn_out is the project.** At half the effective read rate its bound is not raw bandwidth.
  Candidates to settle on paper before any card time: the Q8_0 decode at wave32, the grid/tail
  shape (2048 rows / rpg 16 = 128 workgroups per column), or the barrier-fed start after
  `gdn_gnorm`. The census (step 8): no spills at any shape; occupancy drops only at 3–4 columns
  (120–192 VGPRs → 8–12 waves/SIMD), 1–2 columns run at the 16-wave ceiling.
- **The first question is not a kernel question.** `mv_cols` measures the same rows kernels
  cache-warm on one tensor: qkvz 22.4 µs ×30 = 671 µs and out 13.2 µs ×30 = 396 µs per round —
  the window's cold-streaming labels are 2× / 3× slower (1387 / 1194). The gap (memory-system
  behaviour under full-window traffic, or dispatch-timestamp attribution under overlap) is part
  of the premise: understand it before writing a single instruction of a new kernel.
- **gdn_qkvz has little kernel-body headroom** — 81–93 % of the effective rate; the only large
  lever left is reading fewer bytes (a format change), which moves numbers and belongs to the
  q91b gate, not to this project.
- Hard rules carried from the closed theme: bit-identity first (same arithmetic order per row);
  premise-check on paper before card time; the endpoint is the referee ("piece-level µs are for
  ordering, never for shipping"); one piece per commit, switch off by default.
- Existing coverage the project starts from, not duplicates: the `tools/tune/` shapes family
  (`MVD_RPG` / `MVD_WAVE` / `MVD8_RPG` / `MVD8_WG` / `MVD8_WAVE`), `mv_cols` per-shape timings,
  and the K6 historical joint decision on MVD8. `step9-gdn-mv-sweep.sh` re-runs the shapes sweep
  to answer "is the knob space exhausted?" before any new kernel body is written; a qualifying
  shape is applied through env knobs only, a new kernel is a separate gated piece.

### The shapes sweep answered the same evening (2026-12-19, `bench/results/MVD-20261219`)

`step9-gdn-mv-sweep.sh` ran the shapes family on the card; the pair rule (3-col ≤ 97 % and 1-col
≤ 102 % in both processes) gave the GDN pair its answers:

- **qkvz: knob space exhausted.** No shape qualified (verdict `keep`); the best available,
  wave64:rpg64 at +3.3 %, fails the pair rule. Consistent with the roofline — a read-bound
  kernel has no geometry left to give.
- **ssm_out+attn_out: a `test-window` winner.** `mvd_q8_0` at wave64:wg128:rpg8
  (`MVD8_WAVE=64 MVD8_WG=128 MVD8_RPG=8`) is +11.02 % on the 30×ssm_out + 10×attn_out pair at
  3 columns in both processes. `step10-mvd8-gates.sh` gates it (mv_cols + window_vs_steps at F16
  and Q8_0) and measures the endpoint, where step 8's warm-vs-cold gap is settled. The knob is a
  shared switch: it moves the attention-output mat-vec too, which the pair number already prices.
- **attn_q: excluded by policy.** +9.87 % at wave32:wg64:lpr8, but the lane count changes the
  reduction tree (`reduction-changed`) — numbers move, that is a q91b-gate project, not a knob.
- **exp_down: a `test-window` winner outside the theme.** dedup wave64:wg256:rpg128
  (`mvr_q4_k`) +3.85 % — the routed-expert down path, the round's largest mass (≈ 23 % at 20K).
  Its own project, same gate-and-endpoint discipline; noted here so the sweep's output is not lost.

### The retune shipped (2026-12-19, step 10 + step 11)

Two independent endpoint pairs agreed in sign on every cell: `gdn_out` −0.7…−3.4 % in all eight,
the pair with `mvd_q8_0` −5…−52 µs/round, the round wall never worse than +0.03 % (3-col cells
≈ −0.6 %). The bit gates were green with the knobs (`mv_cols`, `window_vs_steps` F16 and Q8_0,
0 differing positions). `Shapes::DEFAULT` now ships `mvd8: (8, 128)`, `mvd_wave[1]: Some(64)`;
the old shape is one env line away (`MVD8_RPG=16 MVD8_WG=256 MVD8_WAVE=32`). PROGRESS.md carries
the full record. The exp_down candidate (+3.85 %, `test-window`) remains the routed-expert
theme's opening move.

### The routed-expert theme closes (2026-12-19, step 13)

The shapes sweep's `exp_down` winner (dedup:wave64:wg256:rpg128, +3.85 % warm) went through the
full gate-and-endpoint protocol with a decomposition probe. Bit gates green, endpoint negative: the
candidate as swept is worse in all four cells (the global wave64 ride-along costs the skeleton
`mv_q8_0` family +109…+132 µs/round), and the pure dedup+rpg probe is mixed-signed with no lever.
Warm +3.85 % did not survive cold streaming. exp_down closes as a measured negative; the
routed-family knob space is exhausted at this depth (PROGRESS.md carries the table). What remains
for the routed mass (≈ 23 % of the round at 20K) is structural, not knobs: O2's warming dispatch
(closed the same day — see below) or the tree (R3).

### Plan state, 2026-12-19 evening — the 600 plan's card list, after the day ran

The roadmap above ("O2 → GDN fusion → R3 → I2/S5(c)") is stale from here; the day closed four of
its five legs and shipped one win:

- **O2 closed** (card session group 1, step 1; PROGRESS.md): 287 per-window samples at 131072 —
  expert bytes explain 6.8–15.1 % of the round, the ~1 ms of routed load rides a ~7 ms fixed term,
  neighbour-layer Jaccard 0.016–0.143. No warming dispatch. The per-window log also feeds R3's gate
  (unique experts per window per layer at each width).
- **GDN fusion set closed** (pieces 1–4: two measured negatives, two premise failures; the geometry
  sweep that followed was flat at the endpoint — the GDN theme ends with three measured negatives).
- **I2 closed** (depth 3 pools +4.1 % on the code workloads same-build; the candidate is a
  length-threshold per-class depth flag, default off, gated by an A/B re-run before any default move).
- **MVR_DEDUP closed** (the re-pair on the new stack wins nothing; K6's verdict stands) and
  **exp_down closed** (measured negative at the endpoint, above).
- **The mvd8 retune shipped** — the session's first measured win, two agreeing endpoint pairs.

What remains of the plan: **R3, the tree** — the only open project-scale box, carrying O1's +3.5 %
committed-tokens headroom, the expert-bytes staircase as its cost model (step 2 of
`patches/draft-tree-r3.md`), and the per-window unique-expert counts as its gate — and **S5(c)**
(the per-kernel `trunk_wait` profile on long vs reason, a measurement run, not a project).

## Fifteenth pass, 2026-12-20 (post-r578 sweep: stew675 r576–r578, the baseline engine's new qwen4exp issues)

The sweep window is everything after the fourteenth pass's read (~2026-12-19 17:30 UTC):
the stew675 releases r576–r578 (12-19 22:37–23:39 UTC, worklog entries read in full), the
sinference PR list (nothing merged after #62, 17:22 UTC — items 91/93 stand), a GitHub repo
search over `qwen4exp` by push date (only `urakozz/intel-arc-inference-server` moved, 12-20
11:39 UTC — Intel Arc, item 93's n/a verdict stands), and a fresh issue sweep on
`ggml-org/llama.cpp` (search `qwen4exp in:title`, sorted by update). DDG answered normally
this pass; two of its queries were the useful ones. Five items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 94 | **stew675 r576–r578** (12-19 evening): r576 folds PR #577 — a host-pool slot-drain race in `moe-expert-cache.cu` (saturated reclaim / rerank overwrite racing in-flight H2D reads); r577 retires the `q4_1`/`q5_0` K/V FA types for good and names `iq4_nl`/`q5_1` as replacements, with a measured 34 % lower KLD for native `iq4_nl` at 16k (0.007427 vs 0.009983, 4.5 bpw vs 5.0) and near-equal decode speed; r578 folds PR #574 — a `ggml-alloc` shared-pool child re-reserve fix for a *shorter-than-`--spec-draft-n-max` draft* crashing on stale offsets | r576's engine is the CUDA expert-offload pool — MAD has no such tier (item 62's residency triage rule covers the class). r577 is external quality evidence for the parked int4-KV row (X): an independent engine measured IQ4_NL KV *cheaper and cleaner* than Q4_1 — the candidate stays parked behind the X box's KL gate, not reopened. r578 is a spec+allocator interaction in ggml-alloc, which MAD's Vulkan engine does not use; it is filed as a triage note only (a draft-width-dependent allocator invariant is exactly the shape-invariance class item 31's gate note guards) | **recorded**; r577's numbers join X's evidence line; no code |
| 95 | **llama.cpp #34187** (open, updated 12-20 06:54): Vulkan fusion of the qwen4exp hyper-connection mix (SCALE→SILU→q8_0 MUL_MAT→gated HC_PRE in one job, 1–8 tokens) plus the delta-net prologue/out-norm inside the scan shader — **+16 % tg128** (51.8 → 60.2) on an RX 7600 XT (gfx1103), same perplexity, `test-backend-ops` 26310/26310 | The same class items 41 and P already priced for MAD: a dispatch-count win on a 128 GB/s card where a llama.cpp decode is ~1,700 dispatches; MAD measures dispatch at 0.52–0.80 µs with 9–27 µs of host stall per round, its GDN fusion theme closed with three measured negatives (2026-12-19 evening), and bounded-fusion segments dropped before that (B4, old 6.6). The RX 7600 XT is the bandwidth-bound extreme of the same architecture — external confirmation that the fusion lever scales with dispatch share, not with model shape | **recorded as external confirmation**; no lever transfers |
| 96 | **llama.cpp #33873** (open, 12-17): bypass the QSA lightning indexer when every live k-pool fits inside `indexer_top_k / kpool` — selection is all-causal, so the per-layer indexer Q/RMS/RoPE/scoring/top-k subgraph is provably redundant; lossless (64/64 greedy token parity), +26.1 % decode on Snapdragon X2 CPU, similar on RTX 5090 | The one genuinely new *decode* candidate of the pass. MAD's analog exists: the sparse indexer feeds `attn_topk*`/`attn_sparse`, and at a short context the top-k selects everything the indexer could score. MAD's own measurement (379–393 → 138–139 µs at 20K) prices the indexer path as already cheap *at depth* — the win would be at short contexts where the round is ~7.7 ms fixed and the indexer is a larger share. It is kernel/dispatch work: unverifiable without the card, and the bypass must stay selection-exact (the raw/pooled key writes stay, so transitions past `top_k` remain correct — the same discipline as the gate note item 31 appended to R3) | **design note written**: `patches/qsa-shortprefix-bypass.md`; joins the card-session list as a measured candidate, ahead of R3's gate runs only if the short-context `trunk_wait` profile (S5(c)) shows the indexer share there |
| 97 | **llama.cpp #34959** (open, 12-17): prompt K/V row lists grouped 2 tokens instead of 8 — at 64k the 8-token union is ~2.9× one token's picks and most of the group's attention work is masked away; pp2048 +4 % at 8k cells, +11 % at 32k, +14 % at 64k (Radeon 890M Vulkan, f16 and q8_0) | Prefill-side only — lever 3's story (≈ 4.5K → 6K tok/s), not the 600-decode goal; decode and drafts keep one list per token, so the round shape is untouched. The union-waste diagnosis (top-k pick overlap between neighbours at depth) is the same measurement `attn_topk`'s selection-overlap audit (item 90) already covers for MAD's own kernels | **recorded; lever 3 note**; no decode code |
| 98 | **llama.cpp #34015** (open, 12-17): defer the PLE gather to the first PLE layer so lazily-prefetched (mmap) PLE pages fault in behind layer-0 compute | MAD's PLE table is the second GGUF shard (11.5 GB, `per_layer_token_embd`, VRAM-resident) — `can_prefetch` is inactive and the gather never faults; the item's own "when inactive" branch is MAD's only branch | **n/a; recorded** |

Net effect of the fifteenth pass: no new shippable lever — the plan stands
(**R3 tree → S5(c)**, with I2's length-threshold depth flag still parked pending its A/B).
One decode-class candidate joined the card list (#33873's bypass), priced only by the
short-context indexer share; one parked-box evidence line gained (X, IQ4_NL KV); everything
else is external confirmation of verdicts the records already carry.

Sources: stew675 release API + WORKLOG at r576/r577/r578; llama.cpp issues #34187, #33873,
#34959, #34015 (API + raw bodies); GitHub repo search `qwen4exp` by push date; DDG sweeps
("Vulkan RDNA3 gfx1100 MoE kernel optimization decode speed", "Qwen4-35B-A3B tok/s December
2026", "arXiv December 2026 MoE decode bandwidth speculative drafting").

## Sixteenth pass, 2026-12-20 evening (the quiet window: no release or PR delta, two llama.cpp issue updates)

The sweep window is everything after the fifteenth pass's read (~2026-12-20 11:39 UTC): the
stew675 release list (still topped by r578, 12-19 23:39 UTC — item 94 stands, no delta), the
sinference PR list (nothing merged after #62, 17:22 UTC — items 91/93 stand), a GitHub repo search
over `qwen4exp` by push date (same eight repos, no new push since item 94's urakozz read), two
llama.cpp issue updates inside the window, and the 2026-12-20 infrastructure digests
(duanyytop/agents-radar #4822, HuggerHustle/ai-radar #534) as a cross-check. The arXiv API
answered empty for both `Qwen4-35B-A3B` and MoE-speculative queries this pass. Four items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 99 | **llama.cpp #33673** (open, updated 12-20 16:17): CUDA illegal memory access with `--spec-type draft-mtp` at depth ≥ 2 **and two active slots**; the reporter's own bisect ties it to `rs_replay` on `qwen4exp` — the only arch in the replay list with a PLE conv state, so the replay rows of the recurrent/conv caches at `n_pend = n_max + 1` are the suspect; three Xid-13 coredumps in the thread, one non-repro on sm_120/sm_87 | CUDA backend only; MAD is Vulkan, and its decoder works on one sequence at a time, so the two-slot trigger has no MAD analog. The class is not foreign, though: this is depth-≥2 speculation replaying recurrent state, exactly R3's territory — MAD's own history (b062546's window-arena stash overflow, f6ebadc's long-class tree parity failures at nv > 512) prices how expensive that replay path gets when written wrong. External confirmation that the R3 gates (`spec_equals_plain`, the long-class A/B) are the right gate and not ceremony; the note joins `patches/draft-tree-r3.md`'s risks section as an outside data point | **recorded; evidence line appended to the R3 patch**; no code |
| 100 | **llama.cpp #34753** (open, 12-20 00:34): #34421's `dequant_cache` (FA reads a quantized KV cache through an f16 copy) was enabled unconditionally instead of gated to `coopmat2`; on RDNA1 (gfx1013, scalar FA path) it regresses Qwen4 prefill −4.1…−9.4 % across 16k–128k and grows `prealloc_x` ~256 MiB at 128k | RDNA1-only, and the mechanism (an f16 dequant copy doubling KV read bytes on a non-coopmat path) has no MAD analog — MAD's prefill and window kernels read the quantized KV directly and every path is gated per shape class (`Shapes::DEFAULT` + env overrides, the K6/mvd8 discipline). The transferable line is the rule, not the bug: a path tuned on one ISA is enabled on all of them — MAD already obeys this (items 53/70's "a path over the limits is not a default") | **recorded; rule already in the records**; no code |
| 101 | **The 2026-12-20 digest round-up** (agents-radar #4822 / ai-radar #534): Qwen4 MoE "supported across vLLM, SGLang, Unsloth, Ollama" with dynamic expert selection; SGLang's consumer-Radeon upstreaming plan (sglang #46900, gfx1100/gfx1201); the Windows expert-lock workaround thread (13–34 vs ~79 tok/s until `--moe-expert-cache-mib`); #34598's tensor-split regression (depthwise conv forced to CPU after #34164) | All external engines or non-gfx1100 backends. The expert-lock thread is the item-62 residency-triage family again (MAD is fully VRAM-resident, no host tier to lock); the tensor-split regression is a backend-split artifact of llama.cpp's `-sm tensor`, a shape MAD's single-process engine does not have; SGLang's upstreaming plan is the ecosystem story for RDNA, not a kernel lever | **recorded as ecosystem context**; nothing transfers |
| 102 | **arXiv, the window**: no new submission touching Qwen4-35B-A3B or MoE speculative decoding landed in the last two days (both queries answered empty); the December MoE-decode literature the fourteenth/fifteenth passes swept stands | — | **no delta; recorded** |

Net effect of the sixteenth pass: the quietest window of the series — no release, no PR, no paper,
one issue-class confirmation (#33673) that joins R3's evidence, and one rule-confirmation (#34753).
The plan stands unchanged: **R3 tree → S5(c)**, with I2's length-threshold depth flag parked
pending its A/B and item 96's QSA short-prefix bypass ahead of R3's gates only if S5(c) shows the
short-context indexer share. No crate code changed this pass; the one artefact is the evidence
line in `patches/draft-tree-r3.md`.

Sources: llama.cpp issues #33673 / #34753 (API + bodies + comment threads); stew675 release API;
sinference PR API; GitHub repo search `qwen4exp` by push date; agents-radar #4822 and ai-radar
#534 bodies; arXiv API (empty); DDG ("Qwen4-35B-A3B decode speed optimization Vulkan RDNA3",
"gfx1100 Vulkan MoE expert kernel optimization December 2026").

## Seventeenth pass, 2026-12-20 late evening (short window: one draft-side idea, already built stronger; two n/a issue updates; one ecosystem repo)

The sweep window is everything after the sixteenth pass's read (~2026-12-20 16:17 UTC): the
stew675 release list (still topped by r578, 12-19 23:39 UTC — item 94 stands), the `qwen4exp`
repo search by push date (one new repo, radpaca.cpp, below), the llama.cpp issue list filtered to
in-window updates, two arXiv queries (both empty) and two DDG sweeps. Four items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 103 | **FlashHead — grouped-vocabulary draft scoring** (X @swarogan 12-08; Embedl's llama.cpp Vulkan runtime, Ryzen AI Max+ 395): Qwen4's 248k vocab is grouped; the MTP draft scores only the most probable groups, the full model still verifies — +11 % on top of MTP (49.4 → 63.6 → 70.5 tok/s across the ladder on Strix Halo Vulkan) | MAD already does the stronger version: the draft step reads only the **shortlist rows of the head** (TODO-history 6.2's vocabulary shortlist; B8's byte table — 0.140 GB per draft step against the full 0.417 GB head, and the draft sampler is `sample_max1/2` over the shortlist, never the full vocab). The hierarchical-LM-head generalisation (E2) was considered and not pursued: the head is 5–8 % of a round, the family closest to the roof, and E1's geometry is unfriendly (best logit at cosine 0.145 to its row — logits do not cluster for free). FlashHead is external confirmation that draft-side vocab restriction pays where the head is a larger share (a ~1,700-dispatch llama.cpp decode on UMA silicon), the same dispatch-share scaling item 95 priced | **recorded as external confirmation**; MAD's shortlist draft is the same lever, already built and measured |
| 104 | **llama.cpp #35078** (open PR, 12-20 16:24): Vulkan BK=32 tile variant of the `LIGHTNING_INDEXER` shader, selected only when the BK=64 tile does not fit — for devices with no fp16 and 32 KB shared memory (RX 580 class) where the QSA indexer otherwise falls to CPU on every layer (+0.5 tok/s on a 7 tok/s CPU-offloaded box) | The AMD Windows driver's 32 KB / no-fp16 reporting is the pre-RDNA2 device class. MAD's XTX (gfx1100) has fp16 and 64 KB — the BK=64 tile fits and MAD keeps its own hand-written indexer path regardless (MAD is not llama.cpp; the indexer share question is #33873's, item 96, already filed in `patches/qsa-shortprefix-bypass.md`) | **n/a; recorded**; the indexer theme stays item 96's |
| 105 | **llama.cpp #35321** (open PR, 12-20 18:41): `llama_mul_mat_hadamard()` flipped between `GGML_OP_CONT` and `GGML_OP_RESHAPE` across prompt/decode transitions because `ggml_is_contiguous()` skips size-1 dims — graph topology became batch-size dependent; Metal graph-reorder reallocation aborts, Debug CPU asserts | A ggml-scheduler graph-topology invariant. MAD has no ggml scheduler: its graph is the fixed command-buffer set per shape class, and shape-invariance is exactly item 31's gate-note class (a path's behaviour must not depend on a dimension it does not own). Rule confirmation, no analog | **recorded; rule already carried** |
| 106 | **haplesshero13/radpaca.cpp** (new, pushed 12-20 19:20): a 14-patch overlay repo porting "NemoChonk" (Mistral) + "Muse Glimmer 1.5" (Meta) performance work onto stew675/llama.cpp rdna-boosts on RDNA4/ROCm (R9700) — selective MXFP4 prefill streaming, lookahead prestaging, slim-MTP-draft cache hits | Different models (not qwen4exp), different backend (ROCm/RDNA4, not Vulkan/RDNA3). The named levers are prefill-side (lever 3's story) and expert-cache residency (item 62's triage family); the MTP draft slimming is VRAM headroom work, and MAD's draft is already shortlist-row-bound (item 103) | **recorded as ecosystem context**; nothing transfers |
| 107 | **The window's nulls**: stew675 r578 still the top release (API re-checked); sinference nothing past #62; no `qwen4exp` repo push in-window besides radpaca.cpp; arXiv empty for both `Qwen4-35B-A3B` and MoE-speculative queries; DDG's other hits (RTX 3060 expert-cache tiers, Junie Local's 12 GB expert-cache story, AMD's Strix Halo day-0 posts) are the item-62 residency-triage family and external engines | — | **no delta; recorded** |

Net effect of the seventeenth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 103 is worth keeping as
external pricing of the draft-side vocab lever MAD already built; no crate code changed.

Sources: llama.cpp issues/PRs #35078, #35321, #29393 (API + bodies; #29393 closed 09-25, a
comment bumped it in-window — CUDA-only, fusion theme already closed on MAD's side); X @swarogan
status 2129915845958594746 via DDG; radpaca.cpp README + commit list; stew675 release API;
GitHub repo searches (`qwen4exp` by push date, `stew675`); arXiv API (empty × 2); DDG sweeps
("Qwen4-35B-A3B decode speed Vulkan RDNA3 optimization", "FlashHead Qwen4 MTP speculative
decoding 248k vocabulary", "FlashHead Qwen4-35B-A3B Ryzen AI Max 395").
## Eighteenth pass, 2026-12-20 night (window ≈19:20→20:25 UTC: one mobile-Vulkan capability issue, one SWA server PR, one Intel push; three older gfx1100 sweep hits closed out)

The sweep window is everything after the seventeenth pass's sources (~19:20 UTC): the llama.cpp
issue and PR lists filtered to in-window updates (#35219 and #35292 plus a PR batch, below), the
`qwen4exp` repo search by push date (one in-window push, item 111), the stew675 release API and
commit list (still topped by r578; the last real commit is 12:57 UTC, pre-window — its WORKLOG
wip lines are the PLE lazy-mode / load-lazy unification designs, item 98's PLE-residency and
VRAM-headroom family, MAD is VRAM-resident), the sinference PR list (nothing past #62), two
arXiv queries (both empty) and three DDG sweeps — the last of which surfaced three older gfx1100
hits that were not in the records; they are closed out here. Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 108 | **llama.cpp #35219** (open, 12-20 19:07 UTC): the Vulkan backend reads `uint8_t` SSBO fields through `GL_EXT_shader_8bit_storage` without querying `storageBuffer8BitAccess`; Turnip on Adreno 6xx compiles the loads and silently returns wrong bytes (q1_0/q2_K/iq*/mxfp4 types, all GET_ROWS); the fix proposals are per-type packed16 views or a feature-gated CPU fallback | The pre-A7xx mobile class. MAD ships gfx1100 only, and its hand-written kernels do not route quantized walks through a Turnip 8-bit-SSBO path — there is no device-class gate to widen because there is no second device class. The transferable line is the same rule as items 100/104: a path tuned or assumed on one device class is not a default on all of them | **recorded; rule already carried**; no code |
| 109 | **llama.cpp #35292** (open PR, 12-20 19:41): the server slot scheduler rejects a live SWA state when the prompt is shorter than `n_swa` and falls back to an older checkpoint (re-encoding images every request); accept `pos_min == 0` live states | llama.cpp server slot scheduling, and the PR's own text exempts recurrent and hybrid models (`n_swa_reuse = 0`) — Qwen4's GDN-hybrid class is explicitly outside it. MAD is a one-sequence custom decoder with its own session state; there is no slot-swap layer | **n/a; recorded** |
| 110 | **The in-window PR batch** (12-20 19:33–20:26 UTC): OpenCL/Adreno mobile set (#35324 int8 attention scores at head 512, #34622 IQ-expert `MUL_MAT_ID` with int8-dot prefill GEMM, #35326 GEMV workgroup spreading over resident CU slots, #35328/#35327 Adreno CI binaries, #35278 Q5 GEMM output offsets, #30555 Adreno 850 compiler E17), POWER10 MMA Q4_K (#35323), Mistral-5-Nano/ROCm eval bug (#35129), HIP tensor-split load hang (#34919, closed) | Wrong ISAs (mobile Adreno, POWER) or item 101's tensor-split backend family. The #34622 int8-dot prefill theme is K9/N3-closed territory on MAD's side (items 7's family) | **swept in one line**; nothing transfers |
| 111 | **urakozz/intel-arc-inference-server** push 12-20 19:54 UTC: PR #33 merged — B60/B70 (Battlemage) support, Dockerfile device args, `--prefill-backend l0-int8` recipe | Intel silicon; item 93's and item 94's n/a verdicts stand on the new push too | **swept in one line** |
| 112 | **Sweep hits outside the window, new to the records**: Anbeeld/beellama.cpp #218 (v0.5.2 vs v0.5.1 on this card class, XTX/Windows: decode +2.5 % at 32K, +10.5 % at 128K depth; prefill −10…−16 %; no bisect); freriadoc/Avalon #150 (262k ctx, decode +69 % vs its own stock Vulkan baseline on a 7900 XTX, prefill trade-off); qze1ov/rdna3-local-llm-notes (2×XTX config notes; `GGML_CUDA_MMB_RDNA3=0` restores prompt speed on rdna-boosts) | External-engine version/config deltas on MAD's own silicon class — none bisected to a lever, and MAD's decode path is hand-written kernels no llama.cpp version delta touches. The depth-dependence of #218's decode gain (+10.5 % only at 128K) is the long-context attention-share story MAD's own long-class rows already measure; Avalon's +69 % prices another engine's baseline, not a MAD lever; `GGML_CUDA_MMB_RDNA3` is a HIP-only env knob and MAD is Vulkan | **recorded as ecosystem pricing**; nothing transfers |
| 113 | **NeurIPS 2026 poster** (poster 150811, "Why Speculative Decoding Works Better Than…"): on MoE models the spec speedup is concave in verify batch size, peaking at intermediate sizes because of expert saturation | The fourth independent statement of the unique-experts-per-window premise R3 and O2 gate on (after MoE-Spec item 14, LuckySpec/MoE-SpAc item 37, and #33673's evidence line item 99). No new lever — the premise is already the card-session gate; the poster joins the evidence list in the R3 patch's risk framing only if a future pass touches that file | **recorded as evidence**; no code |

The window's nulls: stew675 still r578 (releases API re-checked; last commit pre-window), sinference
nothing past #62, arXiv empty for both `Qwen4-35B-A3B` and MoE-speculative queries, and the one
`qwen4exp`-search push is item 111.

Net effect of the eighteenth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 113 is worth keeping as
the fourth pricing of the R3/O2 gate premise; no crate code changed.

Sources: llama.cpp issues/PRs #35219, #35292, #35324, #34622, #35326, #35323, #35129, #34919 and
the in-window issue list (API); urakozz/intel-arc-inference-server commit list (API); stew675
release + commit API; sinference repo state; GitHub repo search `qwen4exp` by push date; arXiv API
(empty × 2); DDG sweeps ("Qwen4-35B-A3B decode speed Vulkan RDNA3 gfx1100 optimization",
"MTP speculative decoding MoE bandwidth optimization December 2026"); beellama.cpp #218 and
Avalon #150 bodies (API); NeurIPS 2026 poster page via DDG.
## Nineteenth pass, 2026-12-20 night (window ≈20:25→21:30 UTC: a Tier-2 expert-cache PR, a CPU-only 2-bit type, a host-fill batch; #27332's batch cliff and arXiv 2610.34440 closed out from the sweeps)

The sweep window is everything after the eighteenth pass's sources (~20:25 UTC): the llama.cpp
issue and PR lists filtered to in-window updates, the stew675 release API and commit list (still
topped by r578, last real commit 12:57 UTC pre-window — item 94 stands), the `qwen4exp` repo
search by push date (no in-window push; urakozz's 19:54 push is item 111), the sinference PR list
(nothing past #62), two arXiv queries (both empty) and two DDG sweeps — whose useful hits
(#27332, arXiv 2610.34440) are closed out here. Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 114 | **llama.cpp #35306** (open PR, 12-20 20:52): `llama-moe-cache` opt-in Tier-2 host-RAM block cache (`LLAMA_MOE_RAM_CACHE_MIB`) — pinned/madvise hugepage host buffers, adaptive 256 KiB/2 MiB blocks, O(1) 8-class Decayed-CRF eviction, zero-copy DMA for the VRAM-miss path of a host-offloaded MoE | The item-62 residency-triage family again: a host tier below VRAM for models that do not fit. MAD is fully VRAM-resident by design (the 131072 load fits at 21,306 MiB with 657 MiB spare), so there is no miss path to cache and no eviction policy to write. The Decayed-CRF classifier itself is interesting only where VRAM misses exist | **n/a; recorded**; the residency family stays closed on MAD's side |
| 115 | **llama.cpp #35267** (closed, 12-20 20:52): `GGML_TYPE_E8G2` — 2.0625 bpw 8D vector quantization (fp16 RMS scale + 32 uint16 codes into a 4 KB universal codebook + RHT-256, PGD refinement under imatrix), CPU SIMD backends only, lower KL than IQ2_XXS at similar size | A new CPU-decode weight type. MAD protects UD-IQ4_XS (QM01's protect rule) and reads IQ4_XS through its hand-written Vulkan kernels; a CPU-only ggml type has no MAD path, and re-quantizing the protected file is outside the QM01 qualification route. It joins the parked quantization evidence beside item 94's r577 IQ4_NL-KV line (the X box's KL gate), on the weight side this time | **recorded; ecosystem + X-box evidence**; no code |
| 116 | **The in-window host/ggml/chat batch** (12-20 19:33–21:26 UTC): #35270 attention-mask fill hoisted out of the O(n²) `set_input` loop (+Metal prefill numbers), #35312 `ggml_pad_ext_circular` divide-by-zero on an empty padded dim, #35329 Llama Chat auto-compaction skipped on a null threshold, #34285 `--fit` auto-adjusting `--moe-cache-mib`/`--cpu-moe`/`--ubatch-size`, #35304/#35303/#35302 vocab and parser PRs, #35268 server router-eviction guard, #34991 nvcc/GCC AMX build fix, #30183 (closed) OpenCL gated-delta-net chunked-prefill fusion | llama.cpp host-side graph-fill, ggml op guards, chat-app and server layers, and the Adreno OpenCL GDN-fusion family MAD closed with three measured negatives (2026-12-19 evening; items 41/P/95). MAD's graph is a fixed command-buffer set with no per-token host mask fill, no ggml ops, and no chat or server scheduler of this shape | **swept in one line**; nothing transfers |
| 117 | **llama.cpp #27332** (open, updated 12-20 14:39, pre-window but new to the records; surfaced by the DDG "batched decode throughput cliff" hit): replace the fixed 8-token MMV cutoff in Vulkan `MUL_MAT_ID` with the #25356 routed-density gate (`n_tokens * experts_per_token <= 2 * n_experts`, capped 64) — +36 % at B=9, +27 % at B=16, +21 % at B=64 on RADV, neutral at B≤8 | A batched-decode kernel-selection cliff in llama.cpp's generic MoE GEMM. MAD decodes one sequence at a time with its own hand-written routed kernels (K6: every window column reads its routed experts itself); the verify window is a handful of columns, never a B=9..64 concurrent batch, so the cliff shape has no MAD analog. The transferable line is the gate form itself — a kernel-choice threshold that scales with routed density, not a fixed token count — which item 31's shape-invariance note already implies for any future MAD kernel selection | **n/a; recorded**; the density-gate form noted against item 31 |
| 118 | **arXiv 2610.34440** (2026-10-25, surfaced by the DDG sweep): speculative decoding on MoE where consecutive drafted tokens select the same experts — a deduplicating verify engine reads each selected expert once per pass instead of once per slot, with a bytes-over-bandwidth step-time model | The fifth independent statement of the unique-experts-per-verify-window premise R3 and O2 gate on (after items 14, 37, 99's #33673 evidence line, and 113's NeurIPS poster). MAD's verify window already reads routed experts per column with the shared-stash dedup inside a window; the paper prices the same lever analytically. No new lever — the premise stays the card-session gate | **recorded as evidence**; joins the R3/O2 premise evidence list |
| 119 | **Sweep-only ecosystem hits**: Valerio Di Napoli's "tripled Qwen4 speed" (8/16 GB llama.cpp tuning, 17→50 tok/s at 131k), the GB10 FP8 runtime notes (dual-model memory split), "145 tok/s on 24 GB at 1M context", MindStudio's MTP explainer, Dot Net Perls' `--cmoe`/`--cmoe-cache-mib` tips | External engines on other silicon/classes; every named lever is the item-62 residency family, quantization choice, or MTP usage — all already triaged on MAD's side. None bisects to a Vulkan/RDNA3 decode lever MAD does not carry | **recorded as ecosystem pricing**; nothing transfers |

The window's nulls: stew675 still r578 (last commit pre-window), sinference nothing past #62, no
`qwen4exp` repo push in-window, arXiv empty for both `Qwen4-35B-A3B` and MoE-speculative queries.

Net effect of the nineteenth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 118 is worth keeping as
the fifth pricing of the R3/O2 gate premise and item 115 as weight-side evidence beside X's
IQ4_NL-KV line; no crate code changed.

Sources: llama.cpp issues/PRs #35306, #35267, #35270, #35312, #35329, #34285, #35304, #35303,
#35302, #35268, #34991, #30183, #27332 (API + bodies); stew675 release + commit API; sinference
PR list; GitHub repo search `qwen4exp` by push date; arXiv API (empty × 2) and 2610.34440 abstract
via DDG; DDG sweeps ("Qwen4-35B-A3B 600 tokens per second optimization 2026", "RDNA3 Vulkan MoE
expert kernel decode latency December 2026").

## Twentieth pass, 2026-12-20 late night (window ≈21:30→22:30 UTC: a graph-optimizer fusion-break bug, a small-GQA FA tile fold, a QSA KV host tier, a CUDA Qwen4 prefill crash; the Apple router-training news prices the premise a sixth time)

The sweep window is everything after the nineteenth pass's sources (~21:30 UTC): the llama.cpp
issue and PR lists filtered to in-window updates (#35330, #35300, #34174, #33871 plus the batch
below), the stew675 release API and commit list (still r578, last real commit 12:57 UTC
pre-window — item 94 stands), the `qwen4exp` repo search by push date (no in-window push;
urakozz's 19:54 push is item 111), the sinference PR list (nothing past #62), two arXiv queries
(both empty) and four DDG sweeps. Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 120 | **llama.cpp #35330** (open, 12-20 21:36): the Vulkan graph optimizer's first pass can pull a leaf-only node forward from the next 20 and land it between an ADD and the RMS_NORM that reads it; the ADD+RMS_NORM fusion only fires on strict adjacency, so the unfused RMS_NORM rounds differently (gpt-oss-20b logits off by up to 0.19, a temp-0 reply takes another path; `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` restores bit-identity) | MAD's graph is a fixed hand-written command-buffer set — there is no graph-optimizer pass that could move a node, and fusion adjacency is static by construction. The transferable line is the same bit-identity rule the WY/GDN strata parking carries (item 5): any transform that can change node order across a fusion boundary changes rounding and is not free | **n/a; recorded**; the adjacency rule joins the bit-identity family |
| 121 | **llama.cpp #35300** (open PR, 12-20 21:27): fold the tokens of a small GQA batch (a 5–8 token spec verify at 16:1 GQA) into up to eight 16-row coopmat1 FA tiles instead of two, each token no longer re-reading the whole KV cache; 337→268 µs per FA call on an RX 7600 XT, host threshold on KV blocks per split, and the author states explicitly that only one GPU was measured so other cards may want a different threshold | The small-batch kernel-selection family again (#27332 item 117's cliff, #35326 item 110's workgroup spreading): llama.cpp's generic FA serving batched slots. MAD decodes one sequence at a time with its own hand-written attention/indexer kernels; the verify window is a handful of columns, never a folded GQA batch. The author's own one-GPU caveat is item 31's shape-invariance line restated on the PR's own terms | **n/a; recorded**; item 31's line noted against a second PR |
| 122 | **llama.cpp #34174** (open PR, upd 12-20 22:20): `LLAMA_KV_MMAP_DIR` keeps the QSA layers' K/V in a sparse mapped file — host page cache keeps hot rows in RAM, disk holds the rest — as a simpler alternative to #34111 for qwen4exp contexts beyond device memory; indexer cache, GDN state and other layers stay on-device | The item-62 residency-triage family once more (after #35306 item 114): a host tier below VRAM for models that do not fit. MAD is fully VRAM-resident by design — the 131072 load fits at 21,306 MiB with 657 MiB spare — there is no miss path and no eviction to write. QSA-adjacent, so noted beside item 96's `patches/qsa-shortprefix-bypass.md`, which stays gated on S5(c) regardless | **n/a; recorded**; the residency family stays closed on MAD's side |
| 123 | **llama.cpp #33871** (open, upd 12-20 22:08): CUDA illegal memory access, ~50 % failure rate, on a ~20K-token prefill of Qwen4-35B-A3B (UD-Q4_K_XL, RTX 4080 SUPER, Windows) with `-fa on`, clean 8/8 with `-fa off`, crash always at 18,445 prefill tokens | A prefill-stability landmine in another backend's FA path for the same model class — external evidence only. MAD is Vulkan, gfx1100-only, and reads its own FA and indexer kernels; the CUDA graph has no MAD path. Recorded so the records show the model-class FA surface is being probed on both backends | **recorded as evidence**; no code |
| 124 | **The in-window batch** (21:27–22:22 UTC): #35331 RPC lockstep-FIFO cache and subgraph-boundary recursion cut, #35335 ggml circular-padding empty-dim rejection (the #35312 guard family, item 116), #35332/#35283 chat parser dialect refactor and the Muse token-aware parser, #35327 arm64 Windows CI binaries, #35322 HIP staged-upload row batching, #34982 CUDA Hopper small-k MMVQ, #34655 the Distilled plugin framework, #34041 Quark model (closed) | llama.cpp host, RPC, chat and CI layers plus CUDA/HIP backends — wrong ISAs or no MAD analog, the item-116 sweep standing on the newer batch | **swept in one line**; nothing transfers |
| 125 | **Apple's MoE spec-decoding router-coactivation news** (2026-12-19, "21 % throughput": a training-side router change that sends neighbouring tokens to more of the same experts) and arXiv 2610.34440 resurfacing in the DDG sweep (item 118) | The sixth independent statement of the unique-experts-per-window premise R3 and O2 gate on (after items 14, 37, 99, 113, 118). A training-side router change is out of reach on MAD by construction — UD-IQ4_XS is the protected file (QM01's protect rule) — so this is the premise's price, not a lever | **recorded as evidence**; joins the premise list |

The window's nulls: stew675 still r578 (last commit pre-window), sinference nothing past #62, no
`qwen4exp` repo push in-window, arXiv empty for both `Qwen4-35B-A3B` and MoE-speculative queries.

Net effect of the twentieth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Items 120 and 121 are worth
keeping as two more statements of the adjacency/shape-invariance rules MAD's kernel work gates on;
no crate code changed.

Sources: llama.cpp issues/PRs #35330, #35300, #34174, #33871, #35331, #35335, #35332, #35283,
#35327, #35322, #34982, #34655, #34041 (API + bodies); stew675 release + commit API; sinference
PR list; GitHub repo search `qwen4exp` by push date; arXiv API (empty × 2); DDG sweeps ("Qwen4-35B-
A3B decode tok/s Vulkan RDNA3 gfx1100 optimization" — no results, "speculative decoding MoE
experts bandwidth 600 tokens per second December 2026", "Vulkan coopmat flash attention
speculative verify tiles gfx1100", "llama.cpp QSA indexer KV cache host offload qwen4exp");
Apple router-coactivation coverage via DDG.
## Twenty-first pass, 2026-12-21 early (window ≈22:30 UTC 12-20 → 00:25 UTC 12-21: a coopmat2 spill-induced device-lost bug, a Vulkan MoE-cache allocation-limit report, a DFlash2 tensor-split assert, an Olmicro request; Strata #9006 and three sweep hits closed out from before the window)

The sweep window is everything after the twentieth pass's sources (~22:30 UTC): the llama.cpp
issue and PR lists filtered to in-window updates (#35340, #35338, #35336, #35190, #34423, #33817
plus the batch below, and #35145/#28777 which sit just before the window but were new to the
records), the stew675 release API and commit list (still r578; last commit 13:02 UTC pre-window —
item 94 stands), the `qwen4exp` repo search by push date (no in-window push; urakozz's 19:54 push
is item 111), the sinference PR list (nothing past #62), two arXiv queries (both empty) and two
DDG sweeps — the second of which surfaced the pre-window items and the ecosystem hits closed out
here. Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 126 | **llama.cpp #35145** (open, upd 12-20 22:15, resurfaced by this pass's sweep): the Vulkan coopmat2 matmul with f32 accumulators on the large 128×256 tile (`matmul_bf16_aligned_2`, BK=64) uses 255 VGPRs and spills 112 bytes on NV_coopmat2 (RTX 5090, Windows 617.14); the spill is the fault — iterations that pick the large tile end in an instruction-pointer fault / device-lost, BF16 models crash where F16 (f16-acc pipeline) does not, and changes that remove the spill stop the crash | A register-spill-induced device loss in a coopmat2 kernel — the same failure class MAD's static-ISA audit gates against: `tools/shaderstats.sh` extracts VGPRs/spills/scratch/occupancy and rejects spilling shapes (item 42's `VGPR_SPILLS = 0` discipline, third-party-confirmed here from the other side). MAD is gfx1100/RADV with hand-written kernels and no NV coopmat2 path; the transferable line is that a large-tile coopmat shape whose f32-acc form spills is a device-lost class on some drivers, so tile-form choice stays a measured gate, never a default | **recorded as evidence**; external pricing of MAD's existing spill gate, no code |
| 127 | **llama.cpp #33817** (open, 12-20 22:35): Vulkan MoE cache load aborts when `--moe-cache-mib` needs a single buffer above the device's buffer-size limit (Radeon 780M iGPU: a 3.6 GB expert-cache buffer exceeds `maxBufferSizeLimit`, `ErrorOutOfDeviceMemory`, load fails) — the per-allocation limit bites even where total free VRAM would cover the model | The item-62 residency-triage family once more (after #35306 item 114 and #34174 item 122): a host/offloaded expert-cache sizing story on an iGPU where the allocation limit is the binding constraint. MAD is fully VRAM-resident by design — the 131072 load fits at 21,306 MiB with 657 MiB spare — with its own buffer plan sized at load and measured, no host expert tier, and XTX's per-allocation limit is nowhere near the binding side at this size | **n/a; recorded**; the residency family stays closed on MAD's side |
| 128 | **llama.cpp #28777** (open, upd 12-20 22:00): a DFlash2 draft model (`--model-draft`) against a target with `--split-mode tensor` hits a `GGML_ASSERT` in `ggml-backend-meta.cpp` at graph allocation (2× RTX 3060, CUDA, Qwen3.8-27B target); the same launch works with `--split-mode layer` | Multi-GPU tensor-split × llama.cpp server speculation — MAD is one sequence on one card with its own in-process MTP draft (the DFlash2 family was studied records-side and lost: DF section, 158–207 against 246–268; `research/gguf-header-dflash2-*`), and there is no tensor-split mode to assert against | **n/a; recorded as evidence** |
| 129 | **llama.cpp #35340** (open, 12-21 00:12): Olmicro (AllenAI) support request — its Gated DeltaNet layers use value heads twice as wide as the key heads, and the author wants to agree the approach before a PR | A GDN width-ratio generalisation in llama.cpp's arch surface. MAD ships exactly one model (Qwen4-35B-A3B, CLAUDE.md's hard rule) and reads that GDN through its own hand-written kernels; a second arch's head-width ratio has no MAD path | **n/a; recorded** |
| 130 | **Niko1221/Strata #9006** (12-09, surfaced by this pass's sweep, new to the records): stock Strata 0.1.76 on XTX + Qwen4-35B-A3B UD-Q8_K_XL — `STRATA_ADAPT_FETCH=1`, `--adapt-every 1 --adapt-swaps 192 --adapt-decay 0.92 --adapt-async 0`, `--prefill 7168`, `STRATA_PREFILL_RING=384` give +12–20 % decode at 125K–250K (65→73, 64→77) and −25–30 % TTFT, short chats unchanged; DFlash2 block drafter runs short chats at ~105–116 tok/s; what did *not* help: CPU AVX2 Q8 fused gate-up, learned expert layouts, larger pool, high priority, eager admission | Strata is the reference engine (MIT, read via `git show`, never modified — CLAUDE.md). Its adapt knobs ride Strata's own PCIe expert-admission path — the item-62 residency family on another engine, at Q8_K_XL on a 24 GB card where expert admission over PCIe is live. MAD is VRAM-resident IQ4_XS with hand-written decode and no PCIe expert path at 131072, so there is no admit/fetch knob to turn. The negatives are worth one line: their "learned expert layouts / larger pool / eager admission did not help" echoes MAD's K9/N3/B4 closures from the other side, and their 105–116 tok/s DFlash2 short-chat number sits in the same band as MAD's DF section | **recorded as ecosystem pricing**; nothing transfers |
| 131 | **The in-window batch and the pre-window sweep hits**: in-window — #35338 json-schema int64 exclusive-bound overflow (server grammar tooling), #35336 CUDA pool2d warp OOB read fully inside padding (CUDA vision), #34423 Vulkan Xe FA prefill enabled on Alchemist dGPUs (Intel; its own note — the Xe1 dGPU prefill shader spills ~175 registers at 32 KV rows and drops to 16 — is item 126's spill-vs-tile-size family on Intel silicon), #35190 HIP RDNA4 MMVQ warp sizing by row length for 2–8 column blocks (RDNA4 HIP; MAD's hand-written kernels already choose shape per role, `moe/args.rs`), #34845 Metal M5 MMA upper bounds, #30603 version bump 0.7.0 (closed), #30708 unicode NFC, #26291 RPC parallel tensor hashing, #35020 quantize refactor. Pre-window, new to the records — GodGMN/tintero#37 (HIP/RDNA3: batched speculative verify falls back to ungrouped per-row expert GEMVs so verify traffic scales with batch — another engine's pricing of the grouped-verify/unique-experts premise R3 and O2 gate on), stew675/llama-cpp-rdna-boosts#440 (12-06, 24 GiB card: `-ncmoe` + MTP's 3584 MiB flat draft reserve leaves too little outside the slab so the expert cache is silently disabled — the residency family), and llama.cpp #28843 (Sep: the generic AMD coopmat tile {256,128,128} is untuned on gfx1100 — llama.cpp generic tile tuning, not MAD's hand-written-kernel path; already present in `research/rdna3-external-review/servers.csv`) | Wrong ISAs (RDNA4 HIP, Metal, Intel Xe), CUDA/host/tooling layers, or families the records already close (residency item 62, the R3/O2 premise, the spill gate) | **swept**; nothing transfers |

The window's nulls: stew675 still r578 (last commit 13:02 UTC pre-window), sinference nothing past
#62, no `qwen4exp` repo push in-window, arXiv empty for both `Qwen4-35B-A3B` and MoE-speculative
queries, and the first DDG sweep ("Qwen4-35B-A3B decode tok/s Vulkan RDNA3 gfx1100 optimization
December 2026") returned nothing new — its standing hits (qwen-rdna3-exp, rdna3-qwen4-opt,
qze1ov notes, Strata #9006/#9186) are items 41/42/112/130. One re-check: IdioticRemi/qwen-rdna3-exp
pushed 12-20 14:45 UTC — docs-only (Vulkan limits note, `ggml-vulkan-types.h` citation for
MAX_PARAMETER_COUNT), pre-window; item 42's verdict stands with no delta.

Net effect of the twenty-first pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 126 is worth keeping as
external pricing of MAD's `VGPR_SPILLS = 0` gate and item 130 as one more residency-family
close-out; no crate code changed.

Sources: llama.cpp issues/PRs #35145, #33817, #28777, #35340, #35338, #35336, #35190, #34423,
#34845, #30603, #30708, #26291, #35020 (API + bodies); Niko1221/Strata #9006 and #9186 (API);
GodGMN/tintero#37 and stew675/llama-cpp-rdna-boosts#440 (DDG + API); stew675 release + commit API;
sinference PR list; GitHub repo search `qwen4exp` by push date; IdioticRemi/qwen-rdna3-exp commit
list (API); arXiv API (empty × 2); DDG sweeps ("Qwen4-35B-A3B decode tok/s Vulkan RDNA3 gfx1100
optimization December 2026" — no results, "Vulkan coopmat2 register spill device lost RDNA3 matmul
tile", "speculative decoding MoE expert bandwidth 600 tokens per second December 2026" — no
results, "MTP draft tree verification MoE unique experts bandwidth RDNA3 gfx1100").

## Twenty-second pass, 2026-12-21 (window ≈00:25→01:30 UTC 12-21: the #35330 fusion-adjacency fix lands upstream, a MoE-cache warmup PR, a Nemotron-H state-quant extension, a CUDA moe-cache-fit OOM; SpecMoE/SP-MoE and the batch-1 bandwidth post closed out from before the window)

The sweep window is everything after the twenty-first pass's sources (~00:25 UTC 12-21): the
llama.cpp issue and PR lists filtered to in-window updates (#35346, #35301, #35344, #35343,
#35347, #35341 plus the mass-updated old-issue batch below), the stew675 release API and commit
list (still r578, last commit 12-20 12:57 UTC pre-window — item 94 stands), the `qwen4exp` repo
search by push date (no in-window push; urakozz's 12-20 19:54 push is item 111, sasasin/sinference
12-19 17:22), the sinference PR list (nothing past #62), two arXiv queries (both empty) and four
DDG sweeps — whose useful hits (SpecMoE/SP-MoE, the AGI Hunt batch-1 bandwidth post, the ramgpt
fusion article) are closed out here. Five items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 132 | **llama.cpp #35346** (open PR, 12-21 00:56): the Vulkan graph optimizer's second pass could insert a view/FILL node between an `ADD` and the `RMS_NORM` that consumes it, breaking the `ADD_RMS_NORM_PARTIALS` fusion and changing decode outputs; the PR keeps `ADD` (with any chained epilogue anchored at it) adjacent to its consuming `RMS_NORM` through both `ggml_vk_graph_optimize` passes — the upstream fix for #35330, item 120 | Item 120's adjacency rule closed the loop from the other side: the fusion-adjacency break was real enough that upstream shipped a fix, and the fix's shape — pin the fused pair, never move either node across the boundary — is exactly the invariant MAD's static command-buffer construction carries by design (no optimizer pass exists to violate it). The bit-identity family (item 5's WY/GDN parking line) gains its first upstream code fix | **n/a; recorded as item 120's closure**; no code |
| 133 | **llama.cpp #35301** (open PR, 12-21 01:14): MoE-cache warmup at model load (`LLAMA_MOE_CACHE_WARMUP=0` to disable, fixes #35207) — pre-populates the `llama-moe-cache` expert cache so the first long prompt does not pay cold-cache TTFT; the author's own crossover note says the warmup only pays when the first prompt is non-trivial | The item-62 residency-triage family once more (after #35306 item 114, #34174 item 122, #33817 item 127, #35343 below): cache-warming work for the host/offloaded MoE cache tier. MAD is fully VRAM-resident by design — the 131072 load fits at 21,306 MiB with 657 MiB spare — every expert is already on the card at load, there is no cache to warm | **n/a; recorded**; the residency family stays closed on MAD's side |
| 134 | **llama.cpp #35344** (open PR, 12-21 01:02): extend #35257's compacted recurrent-state cache (`-cts` f16/q8_0) from its first arches to Nemotron-H / Nemotron-H-MoE (Mamba-2 hybrids) — the `ggml_ssm_scan` kernels require F32 inputs, so the read path casts stored state back and the two arches come off the fail-closed list | A recurrent-state-quantization extension on another arch's ggml kernels. MAD's GDN layers (state 128, 16 groups, rank 32) are read and written by its own hand-written kernels in the fixed precision the KL gate holds; there is no `-cts`-style state cache type to extend, and Nemotron-H is a second arch (the one-model rule). Recorded on the evidence side: state-cache quantization keeps being probed in the ecosystem, which is context for any future MAD GDN-state precision question — through the KL gate, never as a default | **n/a; recorded** |
| 135 | **The in-window batch**: #35343 (open, 12-21 01:19) `--moe-cache-fit` + `--mmproj` → cudaMalloc OOM in llama-server on CUDA with `--cpu-moe` (the residency family again, CUDA side, sixth member); #35347 (open, 01:16) `ggml_get_rows_back` reads past the gradient tensor when `b` has more elements — a backend-op guard bug in the ggml op surface MAD does not have; #35341 (open, 00:28) RISC-V SpacemiT K3 stack smashing in `llama_context::decode` on the A100/IME2 path (wrong ISA); and the 01:01–01:03 UTC mass-update batch of ~20 old issues (server /props KV-pool reporting, backend-meta `set_rows` mirrored-view assert, `n_keep=INT32_MAX` KV wipe, Hangul tokenizer, diffusion-gemma request, Qwen3.8-27B 256K benchmark, ROCm fattn SIGSEGV, gfx1200 NaN, and the rest) all touched within two minutes — a triage/label pass, not new content | CUDA/backend/host/tooling layers, wrong ISAs, or families the records already close; the mass batch carries no in-window information | **swept in one line**; nothing transfers |
| 136 | **The pre-window sweep hits, new to the records**: SpecMoE / SP-MoE (Nov 2025 — speculative decoding with pipelined expert prefetch and batched I/O against the bandwidth bottleneck, built on expert offloading) and MoE-Spec resurfacing in the same sweep (already item 14); the AGI Hunt "Speculative Decoding Peaks at Batch 1" post (2026-11-03 — batch-1 H100 Qwen3-30B FP8: MoE kernels 45–49 % of peak HBM bandwidth while attention sits at 22–25 %); ramgpt.org's "Why a Small Vulkan Fusion Gave Gemma 4 About 4 %" (Sep 2026, PR #28024's rms_norm fusion) | SpecMoE/SP-MoE are the offload-prefetch class — n/a by the item-62 residency rule (no PCIe expert path to prefetch on a VRAM-resident single card). The AGI Hunt numbers are external pricing of exactly the bandwidth-bound shape `research/00`'s ceiling analysis computes (361 tok/s at 100 % BW; real engines at 25–37 %) and of the batch-1 premise R3/O2 gate on. The ramgpt article is ecosystem pricing of Vulkan graph fusion — MAD ships its own fused shapes by construction | **recorded as ecosystem pricing**; nothing transfers |

The window's nulls: stew675 still r578 (last commit 12-20 12:57 UTC pre-window), sinference nothing
past #62, no `qwen4exp` repo push in-window, arXiv empty for both `Qwen4-35B-A3B` and
MoE-speculative queries, and both RDNA3-targeted DDG sweeps ("Qwen4-35B-A3B decode tok/s Vulkan
RDNA3 gfx1100 optimization December 2026" and "RX 7900 XTX gfx1100 Qwen4 MoE inference
optimization Vulkan December 2026") returned nothing — standing hits only. One re-check with no
delta: IdioticRemi/qwen-rdna3-exp's top commit is still the 12-20 14:45 UTC docs-only merge;
item 42 stands.

Net effect of the twenty-second pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 132 is worth keeping as
the closure of item 120's adjacency rule with an upstream fix; no crate code changed.

Sources: llama.cpp issues/PRs #35346, #35301, #35344, #35343, #35347, #35341 and the in-window
issue list (API + bodies); stew675 release + commit API; sinference repo state; GitHub repo search
`qwen4exp` by push date; IdioticRemi/qwen-rdna3-exp commit list (API); arXiv API (empty × 2);
DDG sweeps ("llama.cpp vulkan graph_optimize RMS_NORM fusion adjacency fix", "speculative
decoding MoE expert cache bandwidth optimization December 2026", "Qwen4-35B-A3B decode tok/s
Vulkan RDNA3 gfx1100 optimization December 2026" — no results, "RX 7900 XTX gfx1100 Qwen4 MoE
inference optimization Vulkan December 2026" — no results).
## Twenty-third pass, 2026-12-21 (the wide pass: window ≈00:25→01:30 UTC 12-21 again, but over an extended source set — HF daily-papers API, the Strata upstream commit API, two new arXiv queries, a full PolyStrata model-doc read and two more DDG sweeps; four items past the twenty-second pass's five)

The twenty-second pass (items 132–136) covered the standard source list for this window. This
pass re-sweeps the same window over a wider net — the sources that pass did not list — and
records only what it adds: the Strata upstream's in-window activity, #31495 from the mass batch
the twenty-second pass swept without naming, the model-ecosystem documentation surface
(SGLang/AMD-Instinct/ninfer/Helmcode/pypto/PolyStrata), and this pass's nulls. Four items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 137 | **Strata upstream activity, in and around the window** (Niko1221/Strata commits API): Release 0.2.36 (Control + NemoChonk 0.1.87, 17:31 UTC 12-20) with HIP pool-bucket guard, cgroup v1 + TTM cap and Volta/5070 tuning; engine 0.1.88 "NemoChonk pp-pool hotfix" (22:04–22:06 — track pp-pool staging writes in `fetch_prefill_readahead`, restore on reset/stop); README model-name refresh and contributor-rules/AGENTS.md intake for 0.2.36 (21:35–23:42) | The reference engine (MIT, read via `git show`, never modified — CLAUDE.md) is mid-flight on **NemoChonk (Mistral family) and Ling 3.2 Air**, not Qwen4: its window work is pp-pool prefill staging (lever 3's prefill story on another arch) and engine-side pool/cgroup guards. No Qwen4 decode movement upstream in-window; the MAD-side reading discipline is unchanged | **recorded as ecosystem context**; nothing transfers |
| 138 | **llama.cpp #31495** (open; surfaced in the 01:01–01:03 mass batch the twenty-second pass swept without naming): `--spec-type draft-mtp` cuts HIP prefill throughput by ~80 % on the reporter's setup, Vulkan unaffected | An MTP × prefill interaction in llama.cpp's HIP backend — the issue's own title puts Vulkan (MAD's backend class) outside it. MAD's MTP is built and measured (M1; the 2026-12-07 update moved copy 243 → 269) and prefill/spec isolation is already measured records-side (`research/2026-12-12-prefill-isolation.md`); there is no HIP path and no un-isolated MTP prefill to fix | **recorded as evidence**; no code |
| 139 | **The model-ecosystem documentation surface** (DDG sweep "Qwen4-35B-A3B GDN recurrent state quantization inference December 2026", six hits): **SGLang's Qwen4-35B-A3B docs** (updated 2 days ago) — GDN layers on FlashInfer, `--mamba-ssm-dtype bfloat16` keeps the recurrent state in BF16; the **AMD Instinct day-0 post** — datacenter ROCm, and its architecture line (GDN compresses context into a fixed-size recurrent state, only the 10 QSA layers keep a KV cache) is the fact `research/01` already carries; **iamwavecut/ninfer-all** (2 days ago) — NInfer runs Qwen4 as a Qwen3.8-Flash-Next form; **Helmcode** — an architecture/benchmark/NVFP4 write-up; **pypto-lib RFC #2116** — an Ascend A2/A3 GDN-mixer integration request (wrong silicon); and **simplexai-labs/PolyStrata's `docs/models/qwen4.md`** (56 KB, read in full) — `strata-poly` runs Qwen4 on CUDA/HIP/Metal with expert VRAM/RAM tiering (`--expert-swaps`, `--ram-experts-mib`, promotion counts), embedded-MTP default plus an optional DFlash2 drafter, and draft LM heads capped at the first 131,072 tokens with **`--draft-vocab 65536` collapsing acceptance** (English MTP 249.1 → 183.4 tok/s, 25.9 % acceptance; the curated 106k EN+CJK file recovers +4–6 %); their AMD HIP path is explicitly unmeasured on physical AMD hardware | Every hit is another engine's product surface on the same model. SGLang's BF16 state-dtype default corroborates item 134's line — where state precision is configurable, it is held at the safe default, and MAD's GDN state precision stays a KL-gated question, never a default. PolyStrata's tiering is the item-62 residency family as a shipped feature (MAD is VRAM-resident — no tier to tune); its draft-vocab collapse is a **second external pricing of item 103's lesson** — draft-vocab restriction must be curated, not merely size-capped (MAD's shortlist-row draft is the curated form); the Instinct post and ninfer/Helmcode/pypto are architecture confirmations or wrong-silicon pages | **recorded as ecosystem pricing**; the draft-vocab collapse joins item 103's evidence line; nothing transfers |
| 140 | **This pass's nulls and the remaining in-window fragments**: the HF daily-papers API (30 entries — one domain-specific well-log hit, nothing on MoE/speculation/GDN/KV); two new arXiv queries (`all:"Gated DeltaNet"` and `ti:"speculative decoding"`, both empty — the twenty-second pass's two were also empty); #33815 (ggml-cuda: honor accumulator precision in FA tiles, 00:40 — a sibling of item 126's accumulator theme, CUDA-only); #35143 (HIP GCN mmvq tuning, 00:32 — wrong ISA); #35349 (`--process-title`, 01:27 — server tooling); stew675/llama.cpp's top commit is the Quark merge (#34041) at 12-20 21:53 UTC and the rdna-boosts repo's is 12:57 UTC — both pre-window, item 94 stands from either repo; the DDG sweep "MoE expert cache warmup prefill time to first token llama.cpp December 2026" returned nothing | Fragments and nulls; nothing in them is new to the records beyond the one-line notes | **swept**; nothing transfers |

Net effect of the twenty-third pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 139's PolyStrata
draft-vocab collapse is worth keeping as a second pricing of item 103's curation lesson; no crate
code changed.

Sources: Niko1221/Strata commit list (API); llama.cpp #31495, #33815, #35143, #35349 (API + the
in-window issue list); HuggingFace daily-papers API; arXiv API (empty × 2, new query pair);
simplexai-labs/PolyStrata `docs/models/qwen4.md` (raw fetch, full read); SGLang Qwen4 docs, AMD
Instinct day-0 post, iamwavecut/ninfer-all, Helmcode, hw-native-sys/pypto-lib #2116 (DDG + pages);
stew675/llama.cpp and stew675/llama-cpp-rdna-boosts commit APIs; DDG sweeps ("Qwen4-35B-A3B GDN
recurrent state quantization inference December 2026", "MoE expert cache warmup prefill time to
first token llama.cpp December 2026" — no results).

## Twenty-fourth pass, 2026-12-21 (window ≈01:30→02:30 UTC 12-21: a GDN state-checkpoint cost report against draft-simple, a SoloSpec self-drafter PR, a knapsack TP-replication request, Fuzzy Speculative Decoding closed out; the Junie expert-cache post and the community benchmark aggregate priced from the DDG sweep)

The sweep window is everything after the twenty-third pass's sources (~01:30 UTC 12-21): the
llama.cpp issue list updated in-window (#35350, #35158, #18688) and the PR list updated in-window
(#35316, #29676, #32588, #35351 plus the pre-window entries the twenty-third pass already covered),
the Strata commit API (nothing past 12-20 23:42 — the twenty-third pass's item 137 is the last
upstream movement), the stew675 commit API (top still the Quark merge #34041 at 12-20 21:53 UTC —
item 94 stands), the `qwen4exp` repo search by push date (no in-window push; urakozz's 12-20 19:54
is item 111), two arXiv queries (both empty) and two DDG sweeps. Four items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 141 | **llama.cpp #35350** (open issue, 12-21 01:47): `--spec-type draft-simple` on a hybrid GDN target (`qwen4exp`, `qwen35`) reports `COMMON_CONTEXT_SEQ_RM_TYPE_FULL` because `need_n_rs_seq()` lists only MTP/EAGLE3/DFLASH/DSPARK/DFLASH2/LILICORR, so the server takes a **full recurrent-state checkpoint before every verify batch** and restores it on rejection; on 2×GB300 over RPC tensor-split that is 107–400 ms per verify cycle against 13 ms for a 1-token step — speculative decoding 4–9× *slower* than no draft — while on one GPU the device-local copy costs little; the reporter's one-line fix (add DRAFT_SIMPLE to `need_n_rs_seq`) aborts after the first verify, the draft type needs the same bounded rollback the others have | The recurrent-state checkpoint/restore cost family, priced from the other side: a GDN target's state traffic is the thing that must stay bounded per round. MAD's drafter is the in-file MTP block — already on the bounded-rollback list — and MAD is one card, one sequence, no RPC state path, so there is no per-cycle full-state checkpoint to fix. What transfers is the design line R3 carries: **per-branch GDN commit must stay a bounded state op, never a full checkpoint** — #35350 is the ecosystem's price for getting that wrong, and it corroborates the O2 close's picture of the fixed GDN/attention term as the dominant round cost | **recorded as evidence** for R3's design; no code |
| 142 | **llama.cpp PR #35316** (open draft, 12-21 01:51): **SoloSpec** (NVIDIA whitepaper, nvlabs.github.io/SoloSpec) — instead of a separate draft model, a light LoRA on the target makes the target its own diffusion drafter; 224 MiB FP16 adapter against DFlash2's 2,822 MiB, aggregate 53.5 → 85.8 tok/s (+60 %) on Muse Glimmer 1.5 30B Q8_0, best at draft depth 5, one-pass and two-pass variants | A self-drafter for models *without* an MTP block. Qwen4-35B-A3B ships one in-file MTP block that MAD already uses as its drafter — dense, ≈0.5 ms per draft step, not expert-bound, and exact; a LoRA diffusion drafter on the same weights has no advantage here and would add a training dependency and a distribution question the exactness rule gates. The PR is experimental/draft-stage upstream | **recorded as ecosystem pricing**; n/a under the built-in MTP; no code |
| 143 | **The in-window batch**: #35158 (open feature request, 01:48) — knapsack-style TP replication: keep selected attention layers whole on every device under `-sm tensor` so their post-attention all-reduce disappears; vLLM plugin prices it +5.8–9.9 % on 2×GB300 over one 400 Gb/s RoCE link, and llama.cpp's meta backend already has the `MIRRORED` split state to build it on; #18688 (closed 01:51) — **Fuzzy Speculative Decoding** (ACL 2025 Findings): a threshold T on the draft–target divergence trades a controlled quality loss for +10–50 % throughput over strict SD; #29676 (open PR, 02:21) — PTQ1_0 CUDA dequantization/MMVQ/MMQ (15 files, compile-only validation); #32588 (open PR, 01:56) — SenseNova Loop arch support; #35351 (open PR, 01:51) — SYCL fp32/fp16 path merge | #35158 is multi-GPU tensor parallelism over a slow interconnect — MAD is one card, one sequence, no all-reduce to skip (the item-62/TP family, seventh member). #18688 is the distribution-divergence family the engine's Rules forbid as-is ("Speculation never changes the target distribution") — its quality–throughput curve is worth one line as the pricing of what strictness costs, and of the acceptance-rate lever R3/O2 gate on. #29676 is CUDA weight-side quantization (MAD is IQ4_XS with hand-written kernels); #32588 is a second arch (the one-model rule); #35351 is the wrong backend | **swept**; nothing transfers |
| 144 | **The DDG-sweep pricing and the nulls**: the JetBrains Junie Local post (2026-12-17) runs Qwen4-35B-A3B at up to 167 tok/s on a 12 GB RTX 4070 SUPER via expert caching — the item-62 residency family on the NVIDIA side (host/offloaded expert tier), n/a against MAD's VRAM-resident 131072 design; llm-bench.io's community aggregate (best of 20 runs across 10 GPUs, 131.4 tok/s) is ecosystem pricing of the same band the Strata #9006 entry (item 130) and the DF section already price. Nulls: Strata's top commit is still 12-20 23:42 (item 137), stew675 still the Quark merge (item 94), no `qwen4exp` push in-window, arXiv empty for both `all:"Qwen4-35B-A3B"` and the MoE-speculative query, and the second DDG sweep ("speculative decoding MoE expert bandwidth RX 7900 XTX December 2026") returned nothing | Residency-family closes and benchmark aggregates; no new content | **recorded as ecosystem pricing**; nothing transfers |

Net effect of the twenty-fourth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 141 is worth keeping: it
prices the full-state-checkpoint mistake R3's per-branch GDN commit design must avoid. This
session's code work was not from the web — the twenty-fourth pass ran beside the WD2 chat half
(see `PROGRESS.md`).

Sources: llama.cpp issues #35350, #35158, #18688 and PRs #35316, #29676, #32588, #35351 (API +
bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API; GitHub repo search `qwen4exp`
by push date; arXiv API (empty × 2); DDG sweeps ("Qwen4-35B-A3B decode speed optimization Vulkan
RDNA3 gfx1100 December 2026" — standing hits only: items 41/42, the Unsloth docs, the Junie post,
llm-bench.io, "speculative decoding MoE expert bandwidth RX 7900 XTX December 2026" — no results);
nvlabs.github.io/SoloSpec (via the PR body).

## Twenty-fifth pass, 2026-12-21 (window ≈02:30→03:25 UTC 12-21: the #33871 Qwen4 crash thread prices the faulting kernel from the drafter side, the #35347 guard bug gets its fix PR, the mapped-KV determinism thread cross-checks against MAD's top-k tie rule, and a DDG sweep lands arXiv 2612.17739 — BudgetSpec's verification/drafting-cost split)

The sweep window is everything after the twenty-fourth pass's sources (~02:30 UTC 12-21): the
llama.cpp issue and PR lists updated in-window (#35353, #34803, #33871, #35354, #34174, #35352,
#35347, #30185, #35071, #34870, #34981, #34405, #35346, #34755, #34899, #35327), the Strata commit
API (nothing past 12-20 23:42 — item 137 stands), the stew675 commit API (top still the Quark merge
#34041 at 12-20 21:53 — item 94 stands), the `qwen4exp` repo search by push date (no in-window push;
urakozz's 12-20 19:54 is item 111), the sinference PR list (nothing past #62), the IdioticRemi
commit list (top unchanged, docs-only 12-20 14:45 — item 42 stands), two arXiv API queries (both
empty), the HF daily-papers API (50 entries, no relevant hit) and three DDG sweeps. Five items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 145 | **llama.cpp #33871** (open issue, updated in-window 03:20 UTC): the Qwen4-35B-A3B illegal-memory-access thread takes its sharpest turn yet — skemp117's follow-up on the RTX 4090 + RTX 3090 Ti pair now reproduces the fault within minutes, names the faulting graph node and makes it go away with a kernel swap: it is the **DFlash draft model's `FLASH_ATTN_EXT` on the CUDA MMA f16 kernel (head size 128, 4–8 query tokens), not an op of the target model**, on a second card of a different generation at the same GPC/TPC; the earlier PC-argument is retracted in the same comment | The draft/verify attention path as the crash-prone surface, priced from the kernel side and joining item 141's state-checkpoint pricing of the same family. MAD's drafter is the in-file MTP block and R3's tree verification reuses the *same* hand-written window kernels for all four columns behind the `col < 4` guard, with the P2/P3 bit-gates (`tree_gdn_vs_chain`, `tree_ple_vs_chain`, `window_vs_steps`) as the regression net — the lesson for R3 is that the tree path's kernel changes, not the target model, are where the ecosystem's faults land, so the per-column kernel gates stay the merge bar. No CUDA surface exists in MAD | **recorded as design evidence** for R3's kernel gates; no code |
| 146 | **llama.cpp #35353** (open PR, 03:23 UTC): the fix for #35347 (item 135) — `ggml_get_rows_back` now asserts `a->ne[1] >= b->ne[0]` before reading gradient rows, with the issue's ASan repro as a regression test (`test-get-rows-back-rows`, `test-backend-ops -o GET_ROWS_BACK`) | Item 135's family closes the way item 132's did: the guard bug was real enough that an upstream fix PR with a test landed within the hour. MAD has no ggml backend-op surface — its gather rows are hand-written kernels with their own bounds (`gather_rows.comp`, the expert-slot walk) | **recorded as item 135's closure**; no code |
| 147 | **llama.cpp #34174's determinism thread** (updated in-window; the comments run to 12-20 12:34): the mapped-QSA-KV PR's greedy-reproducibility reports — gulikoza's three identical greedy runs split into three outputs because the gathered rows follow `ggml_top_k` order (the fix class: sort the pool ids before `get_rows`, as #33774 does), mercant1982's sorted control identical to itself but not token-identical to baseline, and wuyongan's basalt field note (fixed-page ordered ring; "a stable tie-break in top-k should restore determinism without touching the hot path") | Cross-checked against MAD's code this session: `kernels/inc/attn_topk.glsl`'s header carries the rule — "larger score first and the lower block index on ties (as the reference's sort), written in ascending block order" — and the radix-select compaction takes the first `remain` keys equal to the threshold by ascending index; `docs/TODO.md`'s indexer-numerics row already pins it ("top-k exact with the reference's tie rule", `attn_xp_same_bits` / `attn_wide_same_bits` to 262,144 blocks). MAD is VRAM-resident, so there is no mapped-file gather to order in the first place. The ecosystem's determinism lesson is the rule MAD already ships and tests | **cross-checked against the code**; the lesson is already satisfied; no code |
| 148 | **arXiv 2612.17739** (submitted 10 Dec 2026, Luo/Sandler/Fioretto; surfaced by a DDG sweep, *not* by the arXiv API — its `ti:"speculative decoding"` query returned empty for this paper): **BudgetSpec** on top of SGLang's DSpark — budget-aware sparse drafting (the verification budget known before proposal sampling selects draft prefixes; packed-vocabulary projection and draft-token sampling run only for selected positions, preserving the target distribution), a CUDA-Graph-aware cost model (held-out decode-time MAPE −49 % against SGLang's additive model) and position calibration. Qwen3-8B on one A100 at concurrency 64: +6.07 % end-to-end over the raw-confidence baseline, +7.90 % over an STS reproduction; component split: graph-aware cost +5.46 %, sparse drafting +1.62 % over fused dense drafting (+1.80 % / +2.43 % on three more workloads and a long-output one) | Batch-64 serving economics — the cost model's value is in a scheduler that misses CUDA-Graph boundaries under concurrency. MAD is batch 1, one sequence, a static command buffer with no optimizer or graph boundary for a cost model to miss (item 132's adjacency rule holds by construction), and its drafter is the dense in-file MTP block at ≈0.5 ms per step, not expert-bound (items 141/142's line). The one transferable number is the component split: sparse drafting buys +1.6–2.4 % over dense drafting — external pricing of the draft-cost share R3's tree gates and S5(c)'s per-kernel profile measure directly on the card. The arXiv-API miss is worth keeping too: the `ti:`/`all:` queries have now been empty for a paper DDG found, so the API is not the reliable net the DDG sweep is | **recorded as ecosystem pricing** for R3's budget line; no code |
| 149 | **The in-window batch and the nulls**: #35071 (closed PR, 02:56) AscendC 310P GDN prefill with 16-token Cube tiles; #34803 (03:23) AscendC kernel build support + the gdn op; #34870 (02:56) CUDA CUMSUM split for grid Y/Z limits; #34405 (02:50) ARM NEON dotprod Q5_0 repack + GEMV/GEMM; #34899 (02:38) the HGGC backend; #30185 (02:58) OpenCL one-program-per-kernel for Adreno A6x; #35327 (02:36) CI arm64 Windows zip; #35352 (03:05) docs dead links; #34981 (02:52) CUDA compile bug; #34755 (02:39) Windows server stack overflow on first request; #35354 (03:12) MiniCPM5-15B-A2.5B `convert_hf_to_gguf` failure. Nulls: Strata top commit still 12-20 23:42 (item 137), stew675 still the Quark merge (item 94), no `qwen4exp` push in-window (item 111), IdioticRemi unchanged (item 42), sinference nothing past #62, arXiv API empty × 2, HF daily papers 50 entries with no MoE/spec/GDN/KV hit, and the DDG sweeps "Qwen4-35B-A3B decode speed optimization RDNA3 gfx1100 December 2026" and "speculative decoding MoE 600 tokens per second consumer GPU December 2026" both returned nothing; the third sweep's other hit is OPT-Tree (2024, adaptive draft trees — the family R3 already carries) | #35071/#34803 are GDN work on Ascend silicon — prefill-side tiling on a different ISA, and MAD's prefill is not the 600-tok/s bottleneck (5,100+ tok/s measured); the rest are CUDA/ARM/Adreno/HGGC/CI/docs layers or wrong-model pages; the nulls keep every standing item standing | **swept**; nothing transfers |

Net effect of the twenty-fifth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 145 is worth keeping as the
kernel-side pricing of the draft/verify surface R3's bit-gates guard; item 147 is this session's
code cross-check — MAD's top-k tie rule already is the stable tie-break the ecosystem is
rediscovering; item 148's API-miss note joins the records' search discipline. No crate code
changed, the engine never ran with a model, and the card was not touched (see `PROGRESS.md`).

Sources: llama.cpp issues #33871 (with its in-window comment thread) / #35347 / #34755 / #35354 /
#34174 (with its comment thread) and PRs #35353, #34803, #35352, #30185, #35071, #34870, #34405,
#35346, #34899, #35327 (API + bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API;
GitHub repo search `qwen4exp` by push date; IdioticRemi/qwen-rdna3-exp commit list (API);
sasasin/sinference PR list; arXiv API (empty × 2); HuggingFace daily-papers API; arXiv 2612.17739
abs page (full read); DDG sweeps ("Qwen4-35B-A3B decode speed optimization RDNA3 gfx1100 December
2026" — no results, "speculative decoding MoE 600 tokens per second consumer GPU December 2026" —
no results, "Vulkan RDNA3 speculative decoding draft tree verification optimization" — items 148
and OPT-Tree); `kernels/inc/attn_topk.glsl` (code cross-check for item 147).

## Twenty-sixth pass, 2026-12-21 (window ≈03:25→04:25 UTC 12-21: the #34598 tensor-split depthwise-conv regression, the EVICT adaptive-verification paper, the Cohere MoE-SD sweet-spot analysis, and the Carnelian/Arcan XTX kernel surfaces priced; one host-only tool shipped)

The sweep window is everything after the twenty-fifth pass's sources (~03:25 UTC 12-21): the
llama.cpp issue and PR lists updated in-window (#34598, #34961, #35356, #35357, #34866, #34899,
#35250), the Strata commit API (nothing past 12-20 23:42 — item 137 stands), the stew675 commit API
(top still the Quark merge #34041 at 12-20 21:53 — item 94 stands), the `qwen4exp` repo search by
push date (no in-window push; urakozz's 12-20 19:54 is item 111), the IdioticRemi commit list (top
unchanged, docs-only 12-20 14:45 — item 42 stands), the sinference PR list (nothing past #62), four
DDG sweeps, and full reads of the EVICT abstract (ACL Anthology), the Cohere MoE-speculative-decoding
blog, the Carnelian README and the Arcan README. This pass did **not** run the arXiv API or the HF
daily-papers API — item 148's note stands (the `ti:`/`all:` queries miss papers DDG finds), so the
net was DDG plus the direct pages. Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 150 | **llama.cpp #34598** (open issue, upd 12-21 03:50): `qwen4exp` with `-sm tensor -ts 50,50` on 2×RTX 3060 (CUDA) falls from 70–97 t/s to 10–16 t/s after #34164 — the Meta (tensor-split) backend has no `conv_2d_dw_direct`, so the PLE depthwise conv is assigned to the CPU every layer (server log: "direct depthwise conv not supported, set to disabled"); dense Qwen3.8-27B presets with `-sm tensor` + MTP also lose 7–13 %, `-sm layer` unchanged | A backend-support gap on the tensor-split path: the PLE conv lands on the CPU because the Meta backend lacks the op. MAD is one card, one sequence, no tensor-split mode and no Meta backend — its PLE conv is a hand-written Vulkan kernel (`gdn_conv*` / the PLE mat-vecs) that never leaves the device. The regression is llama.cpp's op-placement logic, not a kernel MAD shares | **n/a; recorded as evidence**; no code |
| 151 | **The in-window residency/ggml batch**: #34961 (open PR, 03:44) Apple `llama_moe_cache_mem_available` double-counts `vm.speculative_count` (already inside `vm.free_count`), over-reporting free memory by ~234 MiB at idle and delaying `LLAMA_MOE_CACHE_DIRECT_IO` auto-selection; #35356 (open PR, 03:32) `--moe-cache-fit` + `--fit off` sizes the expert cache into the mmproj's memory (fixes #35343, the residency family's CUDA OOM); #35357 (open, 04:10) `conv_2d_dw` ignores kernel strides, reading a non-contiguous kernel view out of bounds; #34866 (03:54) server chat-template capabilities of unloaded models; #34899 (03:57) HGGC backend; #35250 (03:59) Muse-Glimmer broken tool_calls | #34961 and #35356 are the item-62 residency-triage family once more (cache accounting and cache sizing on the host/offloaded expert tier) — MAD is fully VRAM-resident by design (131072 fits at 21,306 MiB with 657 MiB spare), every expert on the card at load, no cache to account for or size, and no mmproj in the serving route. #35357 is a ggml conv-op bounds bug — MAD has no ggml, its conv is hand-written with its own bounds. #34866/#34899/#35250 are server/host tooling, a new backend, and a different model | **swept**; nothing transfers |
| 152 | **EVICT** (EMNLP 2026 Findings, `2026.findings-emnlp.380`, Budapest): a training-free, hyperparameter-free, **lossless** adaptive-verification method for MoE speculative decoding — truncate the draft tree *before* target verification and keep only the cost-effective prefix, combining fine-grained drafter signals with an **offline-profiled verification cost**; up to 2.35× over autoregressive and 1.21× over EAGLE-3, "significantly reducing unnecessary expert activations during verification" | The tree-truncation family R3 carries, priced from the cost-model side. MAD's tree (`--spec-tree`) is built and **closed with the measurement** (default off; the long-class pooled-block bug must be root-caused first — `patches/draft-tree-r3.md`, TODO R3), and MAD's chain already gates draft 2 by its top-2 logit margin (`Depth::Margins([0.5,1.0])`). EVICT's distinguishing piece — an *offline-profiled* cost rather than a decision-time signal — is the same lever S5(c) measures on the card (the per-kernel `trunk_wait` profile) and S3 already priced from the other side (oracle headroom not predictable from decision-time signals). Its "unnecessary expert activations" line is the **seventh independent statement** of the unique-experts-per-window premise R3/O2 gate on (after items 14, 37, 99, 113, 118, 125) | **recorded as ecosystem pricing** for R3/S5(c); no code |
| 153 | **Cohere, "Why MoE models get more from speculative decoding"** (2026-04-21, full read): a MoE layer's arithmetic intensity is AI = T(k+S)/(N+S); sparsity keeps it low, so SD gains are **non-monotonic in batch size** — a sweet spot at moderate batch where decode and verify load nearly all experts anyway (verify tokens ~free), falling off at high batch where the layer turns compute-bound. The surprisingly high **BS=1** speedup is attributed to fixed-overhead amortization that routing analysis alone cannot explain; validated on production Command models with vLLM | The sweet spot is a serving-concurrency lever — MAD is batch 1, one sequence, no concurrency to amortize across. The blog's own BS=1 finding (fixed-overhead amortization dominates where routing overlap does not) is external pricing of exactly MAD's round shape: `research/12` §2 puts `trunk_wait` at ≈90 % of a ≈7.8 ms round, and the fixed per-round term is what a batch-1 engine pays regardless of expert overlap. The arithmetic-intensity framing corroborates `research/00`'s ceiling (compute is not the limit; 3.32 B active params ≈ 6.6 GFLOP/token vs 960 GB/s) | **recorded as ecosystem pricing**; the BS=1 amortization note joins the round-shape evidence line; no code |
| 154 | **The XTX kernel surfaces, read in full**: **Carnelian** (`android-imdad/Carnelian`, Strata `v0.2.33`/engine `0.1.83` tuned for one RX 7900 XTX, MIT) — fused `IQ2/IQ3/IQ4_XS` WMMA prefill (`STRATA_NH_IQD`, 6.4× on 4K MoE), Wave32 DPP `Q6_K` output head (758 GB/s, −398 MiB), Wave32 IQ + non-temporal MoE decode (`STRATA_HIP_WAVE32_GFX1100` + `STRATA_IQ_NT=2`, +2.0–2.3 % bit-exact), shared/mixer side-branch overlap (`STRATA_SH_STREAM` + `STRATA_SIDE_MIXER`, +8.3 %), Qwen4 MTP **311.7 tok/s** / DFlash2 **301.9 (pk 351.4)** on `IQ3_S`; **Arcan** (`Azcar15/Arcan`, native RDNA3 HIP for Inkling-2-Mini) — a 4-launch persistent 216-block decode megakernel, exact 2-stage `Q2→Q8` LM head (0.633→0.207 ms), non-temporal `down_coop` loads cutting `reduce_routes` 3–4× by preventing L3 eviction, and a **hybrid Scalar(`cnt≤4`) + INT8 WMMA(`cnt≥5`) MoE verify** | Both are HIP engines on one XTX — the same card, a different ISA and a different quant. Carnelian's headline band (301.9–351.4 tok/s on `IQ3_S` with DFlash2) sits in the same range as MAD's measured 310–340 tok/s on `UD-IQ4_XS` (smoke-20261221-0409), so neither engine is ahead by a lever the other lacks; the techniques are Strata/HIP kernel shapes MAD does not carry (MAD is Vulkan, hand-written, `IQ4_XS`). Arcan's hybrid verify splits at `cnt≤4` scalar — MAD's window is 1–4 columns (`MAX_COLS = 4`), so its scalar path already covers MAD's entire verify range and the WMMA branch exists for batch 8–64 verify MAD does not have. The non-temporal-load and side-branch-overlap shapes are kernel projects that need the card and the bit-gates (`window_vs_steps`, the KL gate), never a safe-now write | **recorded as ecosystem pricing**; the 311.7/301.9 band and the `cnt≤4` scalar coverage are worth keeping as external cross-checks; no code |
| 155 | **This pass's nulls and the shipped host tool**: Strata's top commit is still 12-20 23:42 (item 137), stew675 still the Quark merge (item 94), no `qwen4exp` push in-window (item 111), IdioticRemi unchanged docs-only (item 42), sinference nothing past #62 — every standing item stands. The DDG sweeps ("Qwen4-35B-A3B MoE inference optimization RDNA3 gfx1100 Vulkan December 2026", "speculative decoding MoE expert bandwidth 600 tokens per second RX 7900 XTX December 2026", "MoE expert deduplication speculative decoding verify tokens same expert 2026", "Vulkan gfx1100 RDNA3 non-temporal loads wave32 MoE decode optimization 2026") returned the standing repos (Carnelian, qwen-rdna3-exp, rdna3-qwen4-opt, Arcan, Avalon) and the known papers (2610.34440, MoE-Spec, EVICT, Apple router-coactivation), nothing past the records. **Shipped this session (host-only, no engine code):** `tools/expert-bytes.py` now also reads the serving server's `--expert-windows` log (the per-window JSONL `crates/server/src/rounds.rs::write_experts` writes — top-level `distinct`/`round_ms`/`cols`/`prompt_n`), auto-detected apart from the bench `experts.*.per_window` dump, so the bytes-over-bandwidth fit that answers O2's pre-question runs on a serving-length `--expert-windows` capture without a bench re-run. Verified against synthetic ground truth on both formats (recovers fixed term and 500 GB/s exactly, r = 1.000); the tool reads a file and touches no engine code, the consumer the `--expert-windows` log never had — the `heat-report.py` pattern applied to O2 | Nulls keep every standing item standing; the tool is the session's one safe addition | **tool shipped**; nothing else transfers |

Net effect of the twenty-sixth pass: no new shippable engine lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Item 152 (EVICT) is worth keeping
as the cost-model-side pricing of the R3/S5(c) family and the seventh statement of the
unique-experts premise; item 154's Carnelian band is an external cross-check that MAD's 310–340 tok/s
on `IQ4_XS` is level with the tuned XTX Strata fork on `IQ3_S`. The session's one code change is the
host-only `tools/expert-bytes.py` extension (item 155); no crate code changed, the engine never ran
with a model, and the card was not touched (see `PROGRESS.md`).

Sources: llama.cpp issues #34598 / #35250 and PRs #34961, #35356, #34866, #34899, #35357 (API +
bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API; GitHub repo search `qwen4exp` by
push date; IdioticRemi/qwen-rdna3-exp commit list (API); sasasin/sinference PR list; ACL Anthology
`2026.findings-emnlp.380` (EVICT abstract); arXiv abs 2602.16052 (MoE-Spec, known); Cohere
"mixture-of-experts-models-get-more-from-speculative-decoding" (full read);
android-imdad/Carnelian README (full read); Azcar15/Arcan README (full read); DDG sweeps (the four
queries above — standing repos and papers only); `tools/expert-bytes.py` + `crates/server/src/rounds.rs`
(the shipped host tool and the log format it now reads).

## Twenty-seventh pass, 2026-12-21 (window ≈04:25→10:25 UTC 12-21: the adaptive-MTP thread closes the depth question from the upstream side, Tencent's DSpine2-b8 opens the one drafter lead the window holds, RDNA-FAST arrives as a same-card RDNA3 engine, and the six00 target is priced against the measured round)

The sweep window is everything after the twenty-sixth pass's sources (~04:25 UTC 12-21): the
llama.cpp issue and PR lists updated in-window (#27210 and its 10:10 comment, #34174, #35383,
#35384, #35382, #35234, #35044, #33992, #33993, #25557, #33251, #34310, #33411, #35371, #35301,
#35165, #33674), the Strata commit API (nothing past 12-20 23:42 — item 137 stands), the stew675
commit API (top still the Quark merge at 12-20 21:53 — item 94 stands), the `qwen4exp` repo search
by push date (top is urakozz's 12-21 06:16 — item 111's family), the IdioticRemi commit list
(unchanged, docs-only 12-20 14:45 — item 42 stands), the sinference PR list (nothing past #62),
the rdna3-qwen4-opt commit list (unchanged since 12-07), two new engines read in full (RDNA-FAST's
README and its `docs/models/qwen4-35b-a3b.md`, nicejunjie/Strata-rdna3 issue #46), the HF
daily-papers API (50 entries, no hit), one arXiv query (empty) and three DDG sweeps. Eight items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 156 | **llama.cpp #27210** (stew675's `--spec-type draft-mtp-adaptive`, 107 comments, updated in-window 10:24 UTC): a counting state machine over the draft depth — a climb counter, a weighted drop-pressure accumulator (a miss adds N − acceptance, high depths fall fast, the floor holds), a hardened barrier past depth 3, floor and cold start 3, `--spec-draft-n-max ≥ 7` recommended. Two comments in the thread carry the load: **stew675 on this exact model (12-04): "I do not recommend using adaptive MTP with Qwen4-35B-A3B. This model seems to work best with a fixed MTP with a maximum depth of just 2. Adaptive MTP has nothing to work with if the optimal depth is so low."** And **jukofyork (in-window, 10:10)**: his selector is not a state machine but an *offline cost table* — `llama-batched-bench` over draft lengths 1…8 builds a per-width cost vector (`BATCH_PP`) and the depth is chosen by expected value from it | MAD measured the adaptive controller already and it never fired: **I1 closed 2026-12-16** (`--spec-adaptive` against the serving gate — tokens bit-identical on 20/20, draft counts identical, tok/s inside +0.25 % noise, the flag stays opt-in; "the cap cannot fire where acceptance is healthy"). MAD serves `--spec 2 --margins 0.5,1` — the fixed depth-2 the upstream author recommends for this model. The cost-table half of jukofyork's method is what `tools/draft-table.py` has done since the twelfth pass (TableTune/HybridSpec), and its one weak term — the fitted `verify = v0 + vc × width` — is what this session's `--verify-cost` replaces with a measured curve (item 163) | **recorded as external corroboration**; I1 stays closed, the serving depth stands; the cost-table method is already MAD's, now fed measured costs |
| 157 | **The same thread's acceptance data**: Jimbo-Works (12-04) on Qwen4-35B-A3B `UD-Q4_K_XL`, Vulkan, RX 6800 XT, 96K ctx, q8_0 KV, regular `draft-mtp` at n-max 3 — decode 35.2 → 30.5 → 25.7 tok/s and acceptance 0.49 → 0.42 → 0.27 from a short prompt to 8K to 60K; juraj-jumic's "seek ~50 % acceptance" rule checked against DSpark on a 7900 GRE (n = 5 is the ~50 % point on both Vulkan and ROCm, 4–5 % below each backend's best) | The depth-vs-context curve is the mechanism R3's tree attacks (more committed tokens per round at the same window, not a deeper chain), and MAD's own acceptance is 96.2 / 70.1 / 87.0 / 81.7 / 80.0 / 91.9 / 81.0 / 67.2 % across the eight bar workloads at a nearly constant 7.7–8.4 ms round — the spread is acceptance, not kernel speed (B7-20261210-051932). The ~50 % rule is the **third** pricing of A1/S3's verdict that the oracle gain is not predictable from decision-time signals (after S3's offline replay within ±0.3 % and S5's causal sweep) | **recorded as ecosystem pricing**; no code |
| 158 | **Tencent `Qwen4-35B-A3B-DSpine2-b8`** (HF, apache-2.0, last modified 12-18, 3,696 downloads; `tencent/Qwen4-35B-A3B-DSpine2-b8`, code `Tencent/DSpine`, SGLang plugin `sglang-dspine`): a **0.6B** draft model trained on 128K sequences for this exact target — 5 layers, hidden 2048, GQA 16/2 with head_dim 256, block 8 = 1 anchor + 7 proposals, taps on the target's layers 19/23/27/31/35, a mask token, `zero_draft_kv`. Three pieces: **CLSM** (shares the target's QSA KV cache and gates in its Gated DeltaNet states), **SDCB** (expected token embeddings passed between layers through a shortlist + dynamically selected vocabulary clusters) and a **causal tail corrector**. Its card table (3,000 prompts, eight task categories, 0–128K, temp 0.6 / top-p 0.95 / top-k 20, mean accepted length per verification step): **native MTP block 4 → 2.50**, DFlash2 (RadixArk 3.07, incoai 3.14, dymoo block 16 3.22), DMTP (Piggy12) 3.55, **DSpine2 4.02** (code editing 4.82, tool calling 4.73, JSON/SQL 4.02, chat 3.37), rising to 5.12 at 64–128K | This is the first external drafter whose numbers are *calibrated against MAD's own*: the card's native-MTP column (2.50) sits within 4 % of MAD's measured committed tokens per round (2.40 on DF's populated 64K run, 2.29 in `bench-local-rounds.jsonl` over 1,236 MTP rounds), so the table's relative gain (+61 % over native MTP) is worth pricing. It also satisfies **DF3's reopen condition literally** ("Reopen only for new drafter weights or a temperature-0 default" — 2026-12-10). The counterweight is MAD's own measurement of the previous generation: DFlash2's *claimed* 3.07–3.22 became **0.84–1.99 leading proposals confirmed of 7** (0.35–1.07, and 0.35–0.59 inside tool calls) when MAD replayed it on its own generated texts (`examples/dflash_taps` + `examples/dflash_replay`, `bench/DFLASH2-FINDINGS.md`), and on the GPU it lost on all four workloads (261.5 → 193.5/206.7 tok/s on reason, 267.9 → 161.8 on long). **Projection, not a measurement** (item 69's transfer rule): today's `long` is 2.48 tokens/round in 7.79 ms = 318 tok/s; at the card's ratio (4.02/2.50 = 1.61) and a DFlash2-class draft step (+1.6 ms over MTP's 0.77 ms) an uncapped 3.99 tokens/round would be 425 tok/s, and the same drafter truncated to MAD's 4-column window (~3.4 tokens, the 8-block prefix capped at 4) **362 tok/s — +14 % on `long`, not 600**. Six00 would need ≈4.7 committed tokens in the same 7.8 ms; no number in this window reaches that on this card | **the window's one real lead**; recorded with its projection and its cheap first step (below), no code |
| 159 | **RDNA-FAST** (`serrynaimo/RDNA-FAST`, pushed in-window 02:07 UTC; RX 7900 XT 20 GB, ROCm 10.1/10.2, built on ROCmFPX + llama.cpp, agent-oriented): Swift Qwen4-35B-A3B answers at **90–94 tok/s** with prompts at 2,118–2,257 tok/s, n-gram drafting takes copied text 90 → 201 tok/s and copied code 78 → 184, WMMA prompt processing through `rocm_wmma_gemm`, expert handoff to system RAM with the hot experts in VRAM, an SSD prompt cache, two agents sharing one pool. Its own negative result is the interesting line: **"drafts, answers at temperature 1 ran 6 % slower (80.3 → 75.3 t/s) and prompts 12–17 % slower: the head's own experts"** contend with the target's on a MoE | A same-card-class RDNA3 engine at 90–94 tok/s against MAD's 310–340 on the XTX — MAD is 3.4–3.8× it on the same model class, so nothing in its feature list is a lever MAD lacks: the n-gram/suffix drafting is MAD's `--suffix auto` (Z6), the expert handoff is the item-62 residency family against MAD's VRAM-resident design, the SSD cache is MAD's prompt cache/DC-section, and WMMA GEMM is prefill-side (MAD reads 4,537–5,100 prompt tok/s, not the decode bottleneck). The drafter-contention note is the **eighth** independent statement of the unique-experts-per-window premise (after items 14, 37, 99, 113, 118, 125, 152) and it prices item 158's external-drafter idea from the same-card side: a separate drafter's own experts cost the target's | **recorded as ecosystem pricing**; the contention line joins the premise; no code |
| 160 | **nicejunjie/Strata-rdna3 issue #46** (created 01:47 UTC 12-21) proposes four projects for an RDNA3 engine: **Engine Tuning Kit** (`1314521gjy/engine-tuning-kit`, apache-2.0, 12-18) — a kernel-iteration framework with source-hash compile caching (34.8 → 8.3 s), ~13 ms/candidate fast screening, single-process multi-arm benchmarking, ABBA interleaving, `memcmp` rejection of wrong candidates, 2,170 candidates/hour over 931 variants; **RDNA-FAST** (item 159); **rocWMMA** fragment/tile/LDS/register-pressure techniques; **T0-GPU** (`GeisYaO/t0-gpu`) — a pure-Rust gfx1100 ISA encoder with direct KFD dispatch, published at 14.96 µs sync / 2.26 µs async against HIP's 20.5 / 2.6 | MAD already runs the kit's discipline: `window_ab` is "configs interleaved in one process, resolves 5–15 µs" (B1) and `tools/shaderstats.sh` screens VGPRs, spills and shared memory **without the card**; the kit's genuinely new piece for MAD is the two-stage fast/slow screening and the source-hash compile cache, which would pay off only inside an R3 kernel search (a search MAD has not started). T0-GPU's dispatch edge has no share to take: `research/11` puts the host stall at 9–27 µs of 0.1–0.3 % of a round. rocWMMA is HIP/CDNA-side and MAD's matrix work is prefill's, not the 600 bottleneck | **recorded**; the screening framework is worth adopting *if* R3's kernel search starts; no code |
| 161 | **The in-window llama.cpp batch, cross-checked against MAD's code**: #34174 + #35383 + #35384 (the mapped/pinned-KV family — `--kv-offload-dir` K/V read in place from a CUDA mapped buffer); #35382 (sum the softmax normalizer in double: an f32 sum drops the vocab tail below half an ulp and inflates every probability); #35044 (Vulkan coopmat FA test failures from infinities the compiler optimises away without strict handling); #35234 (Vulkan RoPE range-reduces angles into [−π, π] before sin/cos — on Intel Arc, native trig collapses past x = 102,943 and RoPE dim 0 evaluates θ = pos, so any model past ≈103K loses relative positioning); #33992 (`kv_rows` MMA flash attention on RDNA3/4 behind a `use_kv_rows` template parameter — unconditional `KV_indirection` costs RDNA3 25–29 % on dense prefill from VGPR pressure; with it, Qwen4-35B-A3B at 171K goes 24.9 → 62.8 decode tok/s); #33993 (a 4-token `TOKENS_PER_BLOCK` tile for the 4-head lightning indexer at n_batch 2–7, 1.85–3.65× on CUDA, 1.15–1.37× on RDNA3); #25557 (Q8_0 over the full byte range like Q4_0); #33251 (a Vulkan benchmark regression b12359 → b12774 on Intel ARL); #34310/#33411 (CUDA/HIP quantized MMQ); #35371 (DFlash2 copy/repeat removal) | Four of these are classes MAD **already closed by construction**, each verified against the tree this session: the mapped/pinned-KV family is the item-62 residency line and MAD is VRAM-resident by design (131072 fits at 21,306 MiB with 657 MiB spare, no host tier in the serving route); #35382's bug class cannot occur — MAD's sampler is an exact top-k over order-preserving u64 logit keys (`kernels/inc/sample.glsl`: `sample_key`, `SAMPLE_SELECT`'s top-64 without a sort) with no vocab-wide normalizer anywhere, and the server exposes no logprobs; #35044's infinities — MAD's kernels carry none (`grep` over `kernels/` finds only `nan_check.comp`'s guard and the `1e30` margin sentinel in `sample_max2.comp`), so there is no strict-IEEE dependence to lose; #35234's large-angle trig — `kernels/inc/rope.glsl` already reduces the angle in double (`sincos_f64`, a two-part Cody-Waite `TWO_PI_HI/LO` and a 14-term series, rounded once to f32) and matches `reference::ops::rope_cache` bit for bit, which is why MAD's needle tests pass to 250K where an f32-trig Vulkan backend breaks past 103K. #33992 and #33993 are the two that price mechanisms MAD already ships: the sparse-row gather is `attn_sparse.comp`, and the shared-K-read indexer tile is `attn_score_win.comp` ("every pooled key is read once for all columns", TODO Q6, with `ATTN_SCORE_WIN=0` as the first form). #25557 is a quality lever on MAD's Q8_0 K/V (`kquant.glsl`), not a speed one, and it is conversion-side. The rest are CUDA/HIP/Intel surfaces or a second model | **swept**; four classes cross-checked as already satisfied, two mechanisms confirmed as MAD's, nothing transfers as new |
| 162 | **The 600 target, priced** (this pass's question): the ecosystem's ≥600 tok/s numbers for this model are all one of three shapes — a much faster card at batch 1 (ninfer's RTX 5090: 1,288.6 tok/s structured and 860.3 copy-edit at C = 1, 5.72 / 5.68 ms steps, DFlash2 K = 7 at 92.1 % / 55.5 % acceptance; the same page's C = 32 rows are 9,197.5 / 6,210.5), concurrency (Backboard's 114,662 tok/s aggregate on one RTX PRO 6000; RDNA-FAST's 163 tok/s for two requests together), or expert caching on a small card (Junie Local's 167 tok/s on a 12 GB 4070 SUPER, item 144). MAD is batch 1, one sequence, VRAM-resident, on an XTX at 310–340 tok/s (S5 bar 05:30/05:31: long 318.8, reason 310.6, copy 298.0) | The arithmetic the records already imply: 600 tok/s is 1.67 ms per token, and MAD's round is 7.79 ms carrying 2.48 committed tokens — so 600 needs **≈4.7 committed tokens in the same round**, i.e. either a 2× cheaper round (the kernel theme is closed: `trunk_wait` ≈90 %, the K-series sweeps exhausted the mechanism space, S5's verdict is that the fixed per-round term is what is left) or ≈1.9× the committed tokens at the same cost. R3's tree is worth +3.5 % committed tokens (O1) and depth 3 pays −6 % on `long` (S2/B7). The only number in this window in that band is item 158's DSpine2 column (4.02 mean accepted length, 1.61× MAD's own native-MTP baseline), and even at face value it projects to 362–425 tok/s, not 600 | **recorded as the pass's answer to the user's target**: no lever in the window reaches 600 on this card; the plan stands (**R3 tree → S5(c)**) and DSpine2 is the one lead worth a cheap replay before any build |
| 163 | **This pass's nulls and the shipped host tool**: Strata's top commit is still 12-20 23:42 (item 137), stew675 still the Quark merge (item 94), IdioticRemi unchanged docs-only (item 42), sinference nothing past #62, rdna3-qwen4-opt unchanged since 12-07, arXiv empty for `all:"Qwen4-35B-A3B"`, the HF daily papers' 50 entries carry no MoE/spec/GDN/KV hit, and the DDG sweeps ("Qwen4-35B-A3B 600 tokens per second decode optimization December 2026", "speculative decoding adaptive draft depth MTP Qwen4 December 2026", "RDNA3 gfx1100 Vulkan MoE decode kernel optimization December 2026") returned the standing repos and papers plus items 158–160. **Shipped this session (host-only, no engine code):** `tools/draft-table.py --verify-cost MS,MS,…` — the measured per-width verify cost replaces the fitted `v0 + vc × width` term, every row says whether its cost is measured or fitted, widths past the list fall back to the fit, a non-monotone curve warns instead of failing, the predicted best depth is marked, and the transfer rule (item 69) is printed with it. This is jukofyork's `BATCH_PP` idea (item 156) fed from MAD's own `window_ab` / `round_profile` widths instead of a batched bench. Verified on `bench-local-rounds.jsonl` (1,236 MTP rounds, 30 % margin-censored): with the fit the best depth is 2 at 291.0 tok/s, with the `window_ab` curve 5.70/6.85/7.70/9.40 ms it is 2 at 301.4 tok/s; the error paths (`--verify-cost x`, a non-monotone curve, `--verify-cost` under MEASURED) were exercised | Nulls keep every standing item standing; the tool is the session's one code change | **tool shipped**; nothing else transfers |

Net effect of the twenty-seventh pass: **no new shippable engine lever** — the plan stands unchanged
(**R3 tree → S5(c)**), with item 96's QSA short-prefix bypass ahead of R3 only if S5(c) shows the
short-context indexer share. Two things are worth carrying: **item 158** (Tencent DSpine2-b8, the
first external drafter whose table is calibrated against MAD's own native-MTP measurement, and the
one number in the window that could move the decode rate — its cheap first step is MAD's own DF3
instrument, not a build: a CPU reference of `Qwen4DSpine2DraftModel` replayed through
`examples/dflash_taps` / `examples/dflash_replay` on the recorded positions, which is what killed
DFlash2 before any GPU work and would settle DSpine2 the same way; note that no DSpine2 GGUF exists
yet — only the safetensors, an MLX conversion and an NVFP4 one — so the GGUF path needs a
conversion first) and **item 162**, the priced answer to the 600 target. Item 156 closes the
adaptive-depth question from the upstream side and item 161 records four bug classes MAD already
satisfies by construction. The session's code change is the host-only tool (item 163); no crate code
changed, and this pass ran no engine with a model and touched no card (the card cycles inside the
window belong to the concurrent AR2 session — see `PROGRESS.md`).

Sources: llama.cpp #27210 (with its 12-04 and 12-21 comment threads) / #34174 / #35383 / #35384 /
#35382 / #35234 / #35044 / #33992 / #33993 / #25557 / #33251 / #34310 / #33411 / #35371 (API +
bodies); HF `tencent/Qwen4-35B-A3B-DSpine2-b8` (config.json, model card, full read) and
`Tencent/DSpine`; explainx.ai's DSpine2 post (full read); serrynaimo/RDNA-FAST README +
`docs/models/qwen4-35b-a3b.md` (full reads, commit API); nicejunjie/Strata-rdna3 issue #46 (full
read); `1314521gjy/engine-tuning-kit` (commit API); Neroued/ninfer `docs/performance/qwen4-35b-a3b.md`
(full read); Niko1221/Strata commit API; stew675/llama.cpp commit API; IdioticRemi commit list;
sasasin/sinference PR list; Theblackcat98/rdna3-qwen4-opt commit list; android-imdad/Carnelian
commit API (Strata v0.2.36.1 merged in-window, item 154's delta); arXiv API (empty); HF daily papers;
DDG sweeps (the three queries above); `kernels/inc/rope.glsl`, `kernels/inc/sample.glsl`,
`kernels/attn_score_win.comp`, `kernels/sample_max2.comp`, `bench/DFLASH2-FINDINGS.md`,
`tools/draft-table.py` (the code cross-checks and the shipped tool).

## Twenty-eighth pass, 2026-12-21 (window ≈10:25→12:25 UTC 12-21: the kv_rows HIP follow-up and the MADV_POPULATE_READ load fix price two more families, the 11:04 close batch's PLE-history and indexer-rotation fixes cross-check against MAD's code, and the GB10 runtime note re-prices DFlash2 from the NVIDIA side)

The sweep window is everything after the twenty-seventh pass's sources (~10:25 UTC 12-21): the
llama.cpp issue and PR lists updated in-window (#35400, #34869, #35396, #35395, #35397, #35399,
#35401, #35261, #34901, #34310, #35394, #31509, #35284, #34174, #31637, #30715, #35398, #35039,
#33975, #35367, #35314, #35233, #35391 and the 11:04 UTC close batch #34431 / #33885 / #33886 /
#33787 / #33668 / #33071 / #32473), the Strata commit API (nothing past 12-20 23:42 — item 137
stands), the stew675 commit API (top still the Quark merge at 12-20 21:53 — item 94 stands), the
`qwen4exp` repo search by push date (top still urakozz's 12-21 06:16 — item 111's family), the
IdioticRemi commit list (unchanged, docs-only 12-20 14:45 — item 42 stands), the sinference PR list
(nothing past #62), the HF model search for DSpine2 and for Qwen4-35B-A3B by last-modified, one
arXiv query pair (both empty), the HF daily-papers API (50 entries, no hit), four DDG sweeps and two
full reads (the GB10 runtime note, the #35400 / #34869 / #33885 / #33886 / #31509 / #34901 bodies).
Six items:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 164 | **llama.cpp PR #35400** (open PR, 12:07 UTC): "HIP: enable kv_rows flash attention on RDNA3 and RDNA4" — the follow-up to #33992 (item 161): on `amd_wmma_available` GPUs `ggml_cuda_get_best_fattn_kernel` had been rejecting the kv_rows path, so Qwen4-35B-A3B logged "Flash Attention over K/V rows not supported" and attended over the full cache instead of the selected rows; the PR allows kv_rows for head sizes ≤ 256 (single-token decode through `flash_attn_ext_vec` with `use_kv_rows`, other batches through a `use_kv_rows` specialization of `flash_attn_ext_f16`), trims the instantiation matrix (102 kernels instead of #33992's 334 on gfx1201, −5.6 MB of device .text) and keeps CUDA/MUSA instantiating nothing | The sparse-row-gather mechanism MAD already carries as its own hand-written kernels: `attn_sparse.comp` + `xp_attn_topk`/`attn_topk_wide` over the QSA indexer's selected rows, with the `attn_xp_same_bits` / `attn_wide_same_bits` gates to 262,144 blocks (TODO's indexer-numerics row). The HIP-side cleanup is the wrong backend for a Vulkan engine, and the "was attending over the full cache" failure mode cannot occur in MAD — the selection path is the only path, not a rejected optimization | **recorded as evidence**; the mechanism is MAD's; no code |
| 165 | **llama.cpp PR #34869** (open PR, 12:13 UTC): `MADV_POPULATE_READ` instead of `MAP_POPULATE` for the mmap load path — synchronous read-prefaulting only what is needed and only when free RAM allows (10 % margin); Qwen4-35B-A3B Q8 load 10 → 3 minutes on a 24 GB-RAM system, first two example requests ~15 % faster end-to-end, disk reads 186 → 154 GB; no change when the model fits RAM or `--load-mode none/dio` | A load-time and memory-constrained-systems fix for file-backed weights that do not fit. MAD is VRAM-resident by design (21,306 MiB at 131072, every expert on the card), the serving route has no host tier and no mmap-over-SSD pathology, and load time is not the 600-tok/s goal (the round is). Changing the engine's load path is a card-gated change at best and out of the goal's scope here | **recorded as ecosystem pricing**; n/a to a VRAM-resident engine; no code |
| 166 | **The 11:04 UTC close batch's two qwen4exp-adjacent fixes**, cross-checked against MAD's code this session: **#33885** (closed) — PLE predecessors recovered in temporal/y/x order at each M-RoPE ubatch boundary, so image n-grams stay consistent when `-ub` splits visual tokens sharing a temporal position (a local C++ regression fails on base, passes with the fix); **#33886** (closed) — MiniMax-M3's indexer cache rotates Q *and* K before caching K, because context shifting applied its unrotate/RoPE/rotate sequence to unrotated indexer keys and corrupted sparse block selection (indexer block-score NMSE 0.25 → 5.4e-5, logits NMSE 0.06 → 1.6e-9 on the fixture) | (a) PLE history: MAD's `pf_ple` injects the PLE per chunk and advances the conv history in place ("history = the last 9 conv inputs of [history \| real tokens of the chunk]", `decode/prefill/ple.rs`), and every chunk's PLE embeddings are packed from the real token sequence the host holds — there is no cache-reconstructed PLE-history path for a ubatch-split bug to bite, and the serving route is text-only. (b) Indexer rotation: MAD's indexer projections carry the rotation contracted into them (TODO J2/J3: "the rotation is contracted, and is not what separates the cache from the oracle"), the indexer's pooled keys are F16 at every `--kv` (more than `-ctk q8_0`), and MAD does not context-shift — it parks and resumes sequences instead — so the K-shift-corruption class has no surface in the tree | **cross-checked against the code**; both classes already absent; no code |
| 167 | **llama.cpp IS #31509** (open issue, updated in-window 11:56): random all-NaN logits on a Radeon 680M (RADV REMBRANDT, RDNA2 iGPU) with Gemma-4 E4B Q5_K_S, occasional on ~3K-token prompts, gone with `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` — alternating A/B blocks over one night: 4 failures in 150 requests with the integer dot product enabled, 0 in 300 with it disabled; prefill also 12 % faster with it disabled on that stack (232 → 262 t/s) | The integer-dot-product-NaN class on RADV, priced from the RDNA2 side. MAD's kernels require `GL_EXT_integer_dot_product` (flake.nix pins glslang ≥ 16 for it) on gfx1100, and the tree already carries the triage surface the issue needs — `nan_check.comp` guards and the KL gates that would catch a selection-level corruption. Different GPU generation, different model, and the reporter's own perf trade (IDP off is faster on 680M) runs the other way on XTX-class cards where the IDP path is what the quant kernels were measured with | **recorded as evidence**; the class joins the nan_check triage notes; no code |
| 168 | **runtimenotes.com, "Beyond tokens per second: Qwen4-35B-A3B on a GB10"** (2026-12-12, full read): vLLM FP8 with Qwen4-35B-A3B on half a 128 GB GB10 — 52.5 tok/s single request, 111.7–113.1 for four agent sessions sharing one cached 128K prompt, decode falling < 5 % from 8K to 250K; the drafter rows against one-token MTP: three-token MTP +20.6 % code / +27 % structured / **−9.3 %**, DFlash2 +29 % / +42 % / **−9 to −18 %** (tonyd2wild's essay bench) | The DFlash2 row is the same drafter MAD replayed and closed — 0.84–1.99 leading proposals confirmed of 7 on MAD's own generated texts and a loss on all four workloads on the GPU (`bench/DFLASH2-FINDINGS.md`, item 69's transfer rule) — so this is the **second independent confirmation** that DFlash2's claimed gains are card/stack-specific and MAD's replay verdict stands. The −9 to −18 % structured-output line is the **ninth** independent statement of the drafter-contention / unique-experts premise (after items 14, 37, 99, 113, 118, 125, 152, 159), and the four-session row is the concurrency family against MAD's batch-1 design (item 153's BS=1 line). The GB10's 52.5 tok/s single-request band against MAD's 310–340 on XTX prices the same residency family as items 144/159 | **recorded as ecosystem pricing**; the DFlash2 double-confirmation is worth keeping; no code |
| 169 | **This pass's nulls and standing items**: Strata's top commit is still 12-20 23:42 (item 137), stew675 still the Quark merge (item 94), IdioticRemi unchanged docs-only (item 42), sinference nothing past #62, the `qwen4exp` search top still urakozz 12-21 06:16 (item 111's family), arXiv empty for `all:"Qwen4-35B-A3B"` and for the MoE-speculative query (the API's miss rate is now three passes running — item 148's note stands), the HF daily papers' 50 entries carry no MoE/spec/GDN/KV hit, and **DSpine2 still has no GGUF** (the HF search returns only `tencent/Qwen4-35B-A3B-DSpine2-b8` itself, the MLX conversion and the NVFP4 one — item 158's conversion-first note stands). The DDG sweeps: "speculative decoding draft tree verification RDNA3 Vulkan December 2026" and "Qwen4-35B-A3B DSpine2 GGUF draft model" returned nothing; the other two returned the standing family (MoE-Spec 2602.16052 and EVICT re-surfaced — items 152/known; the 5070 Ti "324 tok/s" and the Ryzen AI Max 109 TPS DFlash2 posts are the ninfer/Strix-Halo pricing family of items 144/159/162) | Nulls keep every standing item standing; item 158 remains the window-of-windows' one lead and remains un-buildable until a GGUF exists | **swept**; nothing new transfers |

Net effect of the twenty-eighth pass: no new shippable lever — the plan stands unchanged
(**R3 tree → S5(c)**), with I2 parked pending its A/B and item 96's QSA short-prefix bypass ahead
of R3's gates only if S5(c) shows the short-context indexer share. Two things are worth carrying:
**item 166**, the code cross-check that closes the PLE-history and indexer-rotation classes against
MAD's tree (both already absent by construction), and **item 168**, the second independent
confirmation that DFlash2's gains do not transfer — MAD's replay verdict stands, and item 158's
DSpine2 stays the one lead pending its GGUF conversion. No crate code changed, the engine never ran
with a model, and the card was not touched (the card cycles inside the window belong to the
concurrent AR2/AR3 session — see `PROGRESS.md`).

Sources: llama.cpp PRs #35400 / #34869 / #34901 / #35396 / #35395 / #35397 / #35399 / #35401 /
#35261 / #34310 / #35394 / #35039 / #33975 / #35367 / #35314 and issues #31509 / #35284 / #34174 /
#31637 / #30715 / #35398 / #35233 / #35391 plus the 11:04 UTC close batch #34431 / #33885 / #33886 /
#33787 / #33668 / #33071 / #32473 (API + bodies); Niko1221/Strata commit API; stew675/llama.cpp
commit API; GitHub repo search `qwen4exp` by push date; IdioticRemi/qwen-rdna3-exp commit list;
sasasin/sinference PR list; HF model search (`DSpine2`, `Qwen4-35B-A3B` by last-modified); arXiv API
(empty × 2); HF daily papers; DDG sweeps (the four queries above); runtimenotes.com GB10 post (full
read); `crates/engine/src/decode/prefill/ple.rs`, `docs/TODO.md` (the J2/J3 indexer-numerics row),
`kernels/inc/attn_topk.glsl`, `bench/DFLASH2-FINDINGS.md` (the code cross-checks for items 164/166/168).

## Twenty-ninth pass, 2026-12-21 (window ≈12:25→13:25 UTC 12-21: the arXiv API finally answers — five entries on the first try after three empty passes, among them LuckySpec's window-aware expert pruning and MappedAttention's virtual-page router; PR #35200's model-free ngram drafters and the Junie expert-cache post priced from the NVIDIA side)

The window's sources: the llama.cpp PR list (updated 13:22 UTC), the standing commit/PR APIs
(Niko1221/Strata, stew675, IdioticRemi, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt,
cennac/Strata-rdna3), the `qwen4exp` repo search, the HF model search (`DSpine2`), the arXiv API
(`all:"Qwen4-35B-A3B"`), two DDG sweeps and two full reads (the Junie local post, the 8 GB RTX 2060
post). Eight items, numbered on from 169:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 170 | **LuckySpec** (arXiv 2612.19204, 2026-12-11): window-aware expert pruning for speculative decoding in sparse MoE — CoPrune retains each token's top-k_min core experts, **reuses the window's core experts at zero marginal expert-weight fetch**, selects residual experts by aggregate routing utility with weight-sum-preserving renormalization; DriftGuard optionally relaxes draft acceptance. On a 24 GiB L4 running Qwen4-35B-A3B in Strata: +5.9–12.3 % decode over a distilled 32K-vocab MTP drafter, 86.2 % fewer PCIe misses under a 5,120-slot expert cache; on RTX PRO 6000 +18.7–20.1 % over unpruned spec decoding | The reuse half is **already built in MAD**: `MVR_DEDUP` serves one workgroup per expert across every window column that picked it (`matvec/rows.rs`), `decode/experts.rs` books distinct experts per layer over the window's columns and `spec/stats.rs` sums them — the per-window unique-experts count R3's gate needs is already measurable today. The pruning half changes the output (renormalized logits, relaxed acceptance) — the same exactness violation as item 14's MoE-Spec, and the engine rule stands: speculation never changes the target distribution. The L4 gains are PCIe-miss-driven; MAD is VRAM-resident with zero misses, so the mechanism has no surface here. The distilled-32K-vocab drafter is MAD's own `decode/shortlist.rs` + `data/draft_vocab.u32` family. This is the **tenth** independent statement of the unique-experts-per-window premise (after items 14, 37, 99, 113, 118, 125, 152, 159, 168) — and the first one measured on this exact model | **recorded**; the reuse half is MAD's; the prune half violates the exactness rule; it raises R3's gate value (unique experts per window, not just tokens/round) |
| 171 | **MappedAttention** (arXiv 2612.30315, 2026-12-18): the sparse-attention router key scan is 32.3 % of a Qwen4-35B-A3B decode step **at 1M tokens, batch 32**; a causal online virtual-page router (grouping similar blocks by key similarity + rotary span, local adjacency bonus, no KV movement) runs the in-model router 7.88× faster and the decode step 1.39× faster, at 77.6 % vs 76.3 % task average | Two premises MAD does not share at the measured point: MAD is batch-1 (item 153's BS=1 line — the router scan is a fixed per-step cost, not a per-key batch scan), and at 128K the indexer share is exactly what S5(c)/item 96 measures (the QSA short-prefix bypass sits ahead of R3 only if S5(c) shows that share). The page grouping also changes *which* keys are attended — a quality/selection change, not a bit-exact rewrite, so it could never ship under MAD's KL gates as-is | **recorded as the candidate design for S5(c)'s follow-up** if the 128K indexer share shows up; no code |
| 172 | **Qwen4-35B-A3B on One H100** (arXiv 2612.17856, 2026-12-11, full abstract): vLLM+SGLang+TokenSpeed+llama.cpp with MTP on/off at concurrency 1–64 — vLLM+MTP is the fastest single-user engine (355 tok/s conversational); MTP raises single-user speed 15–88 % on vLLM/SGLang/TokenSpeed but **not on llama.cpp**; **the recipe default of three draft tokens was not faster than two in any cell**; KV precision (NVFP4/FP8/BF16) moves vLLM decode by only a few percent; single-request decode stays flat to 256K prompts | Three independent confirmations of standing MAD decisions: depth 2 over depth 3 (M1's measured config, I2's park), q8-class KV over finer KV quantisation (the X-parked int4 family stays parked on quality grounds, and this prices its decode upside at "a few percent"), and the MTP-drafter value MAD already banks. The flat-to-256K line is the prefix-cache engines' property, not a lever against MAD's long-context band (299 tok/s at 128K vs 456 at copy — acceptance, not kernel speed, per B7) | **recorded as ecosystem pricing**; three confirmations worth keeping; no code |
| 173 | **llama.cpp PR #35200** (open, updated 13:22 UTC): experimental `ngram-tree`, `ngram-suffix` (online suffix automaton) and `ngram-skipgram` model-free drafters — branching or longer-history matches without a draft model; the PR's own measurements show **no overall improvement over `ngram-simple`** on Quokka 1 40B (RTX 3090 Ti), and the skip-gram fallback fired in 31/569 rounds | MAD's model-free drafting is `--suffix auto` (Z6), which fills the window on tool calls (the 370 tok/s toolcall row) beside the primary MTP depth-2 drafter; a weaker third source under a high-acceptance MTP drafter is the drafter-contention family again (items 159/168) | **recorded**; MAD's suffix drafter is the stronger form; no code |
| 174 | **llama.cpp PR #34174** (open): `--kv-offload-dir` keeps the K/V of sparse-attention layers (qwen4exp's QSA layers included) in a mapped sparse file, page-cached by the OS — context beyond what the device holds, no new ops | The same family as MAD's shipped tiered K/V cache (T2): MAD's variant keeps the card at the 131072 cost with the history growing in host RAM, and the serving route's 262144 already runs on it. A context-capacity feature, not a decode-speed lever | **recorded**; MAD's variant is shipped; no code |
| 175 | **llama.cpp PR #35403** (open, 13:15 UTC): Vulkan falls back off-device for misaligned TOP_K input views (fixes #33228) — an 800232-byte F32 logits row puts row 1 at a 40-byte-past-64 offset and Intel Arc's `minStorageBufferOffsetAlignment` check rejects the op mid-graph, splitting rows across backends | A correctness class for a multi-backend scheduler; MAD is one model, one GPU, one backend, with its own scratch allocation and its own `sample_topk`/`sample_pick` family over buffers it owns — the failure mode has no surface | **recorded as evidence**; no code |
| 176 | **TwinCore** (arXiv 2026-12-17): bit-for-bit CPU-GPU heterogeneous serving — CPU runs the cold experts of a memory-constrained MoE at serving speed with logits matching the GPU pre-sampling | The residency family (items 62/144/152/159/162): it exists to serve models that do not fit the card. MAD's 21,306 MiB VRAM-resident plan has no cold experts to hand off | **recorded as ecosystem pricing**; n/a; no code |
| 177 | **The two DDG full reads**: the JetBrains Junie post (Strata-based, expert-cache warming during prefill, speculative-drafter vocabulary shrunk to free VRAM for +445 resident experts; 167 tok/s on a 12 GB 4070 SUPER, 324 on a 16 GB 5070 Ti, 321 on a 24 GB 3090) and the 8 GB RTX 2060 SUPER post (asymmetric `--k q8 --v turbo4` KV, 1,288/10,496 experts resident, `--mtp 2 --short 32`, the vision-OOM and compaction traps) | Both are the under-VRAM residency family priced from the NVIDIA side: every trick buys expert residency that MAD already has in full. The draft-vocab shrink is MAD's shortlist family; the `--v turbo4` int4-value class is the X-parked int4-KV family (item 172 prices its decode upside at a few percent); the 2060 post's MTP acceptance numbers re-price the same depth-2 choice from the low end | **recorded as ecosystem pricing**; no lever MAD lacks; no code |
| 178 | **This pass's nulls and standing items**: Strata's top commit is still 12-20 23:42 (item 137 stands), stew675 still the Quark merge at 12-20 21:53 (item 94 stands), IdioticRemi unchanged docs-only (item 42 stands), sinference nothing past #62, rdna3-qwen4-opt unchanged since 12-07, the `qwen4exp` search top still urakozz 12-21 06:16 (item 111's family), cennac/Strata-rdna3's 12-20 commits are dev/0.2.35 replica-mode notes (no decode change), and **DSpine2 still has no GGUF** (HF search: the tencent original, an MLX and the NVFP4-Infernix conversion — item 158's conversion-first note stands). The arXiv API's three-pass empty run is **broken** — `all:"Qwen4-35B-A3B"` returned five on-model entries this pass (items 170–172, 176), so item 148's miss-rate note is retired and the query goes back on the standing source list | Nulls keep every standing item standing; item 158 remains un-buildable until a GGUF exists | **swept**; the pass's yield is the arXiv reopening plus items 170–171 |

Net effect of the twenty-ninth pass: no new shippable lever — nothing in the window is safe to write
into the engine (the one idea with MAD-shaped halves, LuckySpec's, is half already built and half
exactness-forbidden). The plan stands unchanged (**R3 tree → S5(c)**), with two sharpenings: R3's
gate must count unique experts per window (item 170, the tenth premise statement and the first on
this exact model), and S5(c) gains MappedAttention-style virtual pages as its candidate follow-up
design if the 128K indexer share shows up (item 171). The arXiv API is back on the source list.

## Thirtieth pass, 2026-12-21 (window ≈13:25→14:25 UTC 12-21: SoloSpec's LoRA self-drafter lands as a llama.cpp PR for a different model, the ggml hardening batch's expert-ids class closes against MAD's own router, SYCL's chunked GDN prefill prices the mechanism MAD already ships, and the RTX 3060 hit-rate post prices the residency family from below)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35421, #35420, #35419,
#35418, #35417, #35416, #35415, #35414, #35413, #35412, #35411, #35410, #35408, #35406, #35403,
#35389, #35327, #35316, #35304, #35303, #35268, #35223, #35043, #35005, #34978, #34845, #31994,
#31637, #20697), the standing commit/PR APIs (Niko1221/Strata, stew675, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search, the HF model
search (`DSpine2`), the arXiv API (`all:"Qwen4-35B-A3B"`), the HF daily-papers API (50 entries),
three DDG sweeps (one empty) and two full reads (the SoloSpec PR body + its arXiv abstract, the
RTX 3060 post). Seven items, numbered on from 178:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 179 | **SoloSpec** (llama.cpp PR #35316 + arXiv 2612.23239, NVIDIA, updated in-window 13:27 UTC): a frozen AR model serves as its own speculative drafter — a LoRA trained on the attention layers lets the model draft a block bidirectionally in one forward pass, with the same weights verifying causally and preserving the output distribution; no separate draft model, no extra KV cache (reused from the verifier). Muse Glimmer 1.5-30B: 53.5 → 85.8 tok/s aggregate (1.60×), best at depth 4–5 (1.67–1.70×), a 224 MiB FP16 adapter against DFlash2's 2,822 MiB of draft weights; the PR's own table shows 6/8 exact matches at depth 2 | MAD's in-file MTP block (`blk.40`, 0.594 GB, the 2026-12-07 update) is **already the shipped form of self-drafting**: same weights file, no separate model, drafted tokens verified before they enter the output — the exactness rule SoloSpec's paper states is MAD's standing rule. The adapter is the blocker: SoloSpec needs per-model training and the PR's adapter is Glimmer-only — none exists for Qwen4-35B-A3B, and a diffusion drafter would be a new DF3 reopen candidate only with weights to replay through `examples/dflash_taps` / `examples/dflash_replay` (item 158's cheap first step). The VRAM-saving framing (224 MiB vs 2,822 MiB) is n/a for a VRAM-resident engine that keeps every expert on the card. The depth profile (best 4–5 at 1.67×, declining past 7) is another pricing of the depth-vs-acceptance curve (items 156/157/172), this time from a one-pass drafter's side; MAD serves depth 2 with margins 0.5/1 and the tree plan (R3) buys committed tokens per round, not depth. MAD already ships LoRA serving, so the mechanism's host side would exist if an adapter ever appeared | **recorded**; the self-drafter concept is MAD's; no Qwen4 weights exist; no code |
| 180 | **The ggml hardening batch** (IS #35412–#35420, one reporter, 14:18–14:20 UTC): unvalidated-input bugs across ops — `ggml_ssm_scan` ids read OOB state memory (silent garbage/SIGSEGV), `ggml_im2col` stride-0 SIGFPE, `ggml_arange` step-0 `INT64_MIN`, `ggml_rope_ext` zero-width segfault, `ggml_flash_attn_ext` head-count-0 SIGFPE, `ggml_mul_mat_id` expert ids, `ggml_mul_mat` quantized K not a block multiple, `ggml_quantize_chunk` n_per_row-0 SIGFPE, plus the allocator reuses (#35421/#35406) | The one with surface adjacency is **#35415** (`ggml_mul_mat_id` does not bound-check expert ids — moderate ids return finite garbage matching no expert, large ids SIGSEGV; adjacent #29128's LoRA-loader OOB write and #24591's duplicate-ids CUDA OOB). Cross-checked against MAD's code this session: expert ids cannot leave 0..255 in MAD — the ids are produced by MAD's own router (`kernels/inc/moe_route.glsl`: one workgroup per window column, thread *i* = expert *i*, top-8 by thread-index group-min selection over the 256 logits, so an out-of-range id has no producer); the `MAD_MOE_K` sentinel class (0xFFFFFFFF ranks) is explicitly checked — "the mvr/lora kernels check e >= 256 before collect_slots", and the host heat/distinct helpers skip ids outside 0..255 (`decode/experts.rs`). The duplicate-ids class is the speculation-dedup family MAD serves with `MVR_DEDUP`'s distinct-experts booking. The rest of the batch is the generic multi-op surface class: MAD is one model, one fixed shape, one backend, with its own graph and scratch | **cross-checked as already absent**; the class joins the evidence ledger; no code |
| 181 | **llama.cpp PR #35005** (SYCL, WIP, updated in-window 13:52): GDN chunked prefill — 32/64-token chunks processed as matmuls on the XMX units reusing the fused GEMM with online dequantization, instead of stepping one token at a time; the GDN operation itself ~2× on a B60, Qwen4-35B-A3B PP512/1024/2048 +5.35/+8.45/+7.94 % (1381→1455, 1629→1767, 1722→1858), decode unchanged, `GGML_SYCL_GDN_CHUNKED=0` kill switch; WIP on the F32→F16 downgrade precision | The mechanism is **already MAD's**: chunked GDN prefill over the 64-padded chunked trunk (`pf_gdn_conv` / `pf_gdn_conv_ba` / `pf_gdn_delta` families, the AR2 `prefill35d` gates at 16/16 argmax and KL 4.4e-6). The backend is wrong for MAD (SYCL/XMX vs Vulkan/RDNA3), prefill is not the 600 bottleneck (the decode round is — item 162), and the F32→F16 downgrade is exactly what MAD's KL gates forbid shipping. The "+2× the GDN op, ~5–8 % e2e PP, decode flat" shape re-prices MAD's own prefill-side verdict from the Intel side | **recorded as evidence**; the mechanism is MAD's; no code |
| 182 | **llama.cpp IS #35411** (14:02 UTC): an `lcp` context-checkpoint eviction strategy for agentic workloads — the ik_llama.cpp PR #3215 port — which lowers prompt tokens processed on captured agent sessions with subagents/compaction (−5.3/−7.6 % OpenCode, −24.5 % Pi-with-compaction, −9.2 % Hermes, replayed on Qwen4-35B-A3B IQ4_KS at `-np 1 --ctx-checkpoints 16`), opt-in | MAD's cache-reuse surface is the prompt cache + DC-section + park/resume, with the T2 tiered K/V cache carrying the 262144 serving route. This is a prefill-side capacity/latency feature for multi-request agent fleets — the serving route is one text session at a time — and processed-prompt-token counts are not the decode-round lever the 600 goal needs. The checkpoint-eviction family (also #20697's `--cache-disk`, updated in-window) stays in the capacity ledger MAD's T2 already covers | **recorded**; capacity family, not a decode lever; no code |
| 183 | **The kv_rows family stays live upstream**: IS #35043 (updated in-window 13:54) — a ROCm two-GPU Qwen4-35B-A3B Q6_K_XL user logs "resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled" — the same fallback-to-full-cache failure mode items 161/164 priced, still open on build 13258; PR #35223 (updated 14:05) — Vulkan Xe flash-attention decode with quantized KV over kv-row lists, an Intel Arc surface | The failure mode cannot occur in MAD: the sparse-row selection path is the only path (`attn_sparse.comp` + the `attn_topk_wide` family over the QSA indexer's selected rows), there is no rejected-optimization mode to fall back into, and the indexer-numerics gates (`attn_xp_same_bits` / `attn_wide_same_bits` to 262,144 blocks) are the selection-parity surface. The third independent pricing of the kv_rows mechanism (after items 161's #33992 and 164's #35400) | **recorded as evidence**; the mechanism is MAD's; no code |
| 184 | **The DDG pricing pair**: the thomaswildetech RTX 3060 post (full read) — decode is an expert-cache hit-rate number on a 12 GB card with 62 GB DDR4: Compact-v3 at 92.1 % hit / 56.4 → 70.9 tok/s with MTP on (+25.7 %, "costs no quality, because drafted tokens are verified before they enter the output"), Balanced-v3 at 77.6 % / 61.0; a 0.3 GiB larger expert cache at ~90 % hit bought nothing; the quant ladder inverts because bigger experts mean fewer resident; and the AMD day-0 Ryzen AI Max article (HIP EP, iGPU) prices the same model on an APU. The second DDG sweep ("speculative decoding draft tree MoE acceptance 600 tokens per second December 2026") returned nothing | The residency family (items 62/144/152/159/162/176/177) priced from below: the 3060 ladder's 56–71 tok/s against MAD's 310–340 on the XTX is the same-card-class spread item 159 started, and the post's MTP line states MAD's verified-draft exactness rule from the ecosystem side — the **+25.7 % no-quality-cost** number is the external price of what MAD's depth-2 spec already banks. MAD has no hit-rate cliff because it is VRAM-resident; nothing in the post is a lever MAD lacks | **recorded as ecosystem pricing**; no code |
| 185 | **This pass's nulls and standing items**: Strata's top commit is still 12-20 23:42 (item 137 stands), stew675 still the Quark merge at 12-20 21:53 (item 94 stands), sinference nothing past #62 (12-19), rdna3-qwen4-opt unchanged since 12-07, cennac/Strata-rdna3 unchanged (the 12-20 replica-mode notes), the `qwen4exp` search top still urakozz at 12-21 06:16 (item 111's family), the HF daily papers' 50 entries carry one irrelevant hit, the arXiv API is **empty again** after its one-pass reopening (item 178's "the API is back" becomes "the API is flaky" — the query stays on the source list, item 148's miss-rate note returns as a flakiness note), and **DSpine2 still has no GGUF** (HF search: the tencent original, the MLX conversion, and the NVFP4-Infernix one — updated in-window 05:46 but still NVFP4; item 158's conversion-first note stands) | Nulls keep every standing item standing; item 158 remains the one external drafter lead and remains un-buildable until a GGUF exists | **swept**; nothing new transfers |

Net effect of the thirtieth pass: no new shippable lever — nothing in the window is safe to write
into the engine. The one idea with a drafter shape (SoloSpec) needs a trained adapter that does not
exist for this model and its self-drafter concept is already MAD's in-file MTP block; the one idea
with a correctness shape (#35415's expert-ids class) is already closed by MAD's own router; and the
one idea with a prefill shape (#35005) is MAD's own mechanism on the wrong backend with the F16
downgrade the KL gates forbid. **The 600 goal's arithmetic stands as item 162 priced it** (≈4.7
committed tokens in the 7.8 ms round; nothing in this window reaches that band on this card) and
the plan stands unchanged (**R3 tree → S5(c)**). No crate code changed, no `patches/` file was
needed, the engine never ran with a model, the card was not touched, and the serving route stayed
up.

Sources: llama.cpp issues #35411–#35420 / #35043 / #35284-family and PRs #35316 / #35005 / #35223 /
#35389 / #35421 / #35403 / #35268 / #31637 / #34845 / #34978 / #31994 / #35304 / #35303 / #35327 /
#20697 (API + bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API;
sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit list; cennac/Strata-rdna3
commit API; GitHub repo search `qwen4exp` by push date; HF model search (`DSpine2`); arXiv API
(empty); HF daily papers; DDG sweeps (the three queries above); thomaswildetech.com RTX 3060 post
(full read); the AMD day-0 Ryzen AI Max article (abstract); `kernels/inc/moe_route.glsl`,
`crates/engine/src/decode/experts.rs` (the code cross-check for item 180).

## Thirty-first pass, 2026-12-21 (window ≈14:25→15:25 UTC 12-21: the hot/cold expert-precision request prices the conversion-side quant family, the merged Vulkan idle-group mat-vec fix (#34261) names this exact model and cross-checks as MAD's own parameterized skeleton, and the standing sources all stand)

The window's sources: the llama.cpp issue and PR lists (updated in-window: #35424, #35423, #35422,
#35421, #35406, #35384, #35383, #35371, #35358, #35284, #28777 and the rest of the in-window batch),
the full read of PR #34261 (merged 12-16, surfaced by the 12-17 beyondthe.news dossier), the
standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search, the HF `DSpine2`
model search, the arXiv API (0 bytes — flaky again), the HF daily-papers API (50 entries) and three
DDG sweeps (one empty). Five items, numbered on from 185:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 186 | **IS #35422** (14:32 UTC, in-window): a feature request for a **mixed-precision hot/cold MoE expert quantization pool** — split `ffn_*_exps` into hot and cold parts, keep the fired experts at higher precision and compress the rest, run both pools concurrently with routing synchronization; the motivation is the uniform per-layer quant rule forcing precision on all 256 experts when a handful fire per token | The conversion-side quant family (after item 115's E8G2 and item 94's r577 IQ4_NL-KV line): it needs a new quant layout and a re-quantized file, and MAD **protects UD-IQ4_XS** (QM01's protect rule — "protect UD-IQ4_XS, qualify a second quantization" is the only re-quant route). A per-expert precision change is a KL-gate class like the X box's int4-KV line. It is also a size/quality lever, not a decode-round lever: the 600 goal's gap is round time × committed tokens (item 162's ≈4.7 in a 7.8 ms round), and MAD has no miss path that would reward compressing cold experts — every expert is VRAM-resident (item-62 family), and the hotness signal MAD does have (`--expert-heat`, item 8's Jaccard result) has no consumer shape here | **recorded**; quant-family evidence; no code |
| 187 | **llama.cpp PR #34261** (merged 12-16 19:41, full read this pass via the 12-17 beyondthe.news dossier): "use the idle thread groups for small-K K-quant mat-vec" — the K-quant mat-vec shaders give each superblock to 16 threads, so a row with fewer superblocks than groups leaves spare groups idle (half the threads at K = 512, three quarters at K = 256); the fix lets spare groups compute other rows of the workgroup, partial sums returning to the row's slot before the existing reduce, Q2_K–Q6_K, full workgroups only, same barrier count. **The PR names this exact model**: the expert down projection of Qwen4-35B-A3B has K = 512 and Qwen4's hyper-connection projections K = 256. The same dossier carries #34096 (integer-dot matmul extended to five IQ1/IQ2 formats) | Cross-checked against MAD's own skeleton this session: MAD's matvec **inverts the geometry** — `kernels/inc/matvec.glsl` has LPR lanes (4/8/16/32) cooperate on one row, chosen ≤ units per row, so a row never leaves lanes idle; VLPR virtual lanes (K5) let each lane stand in for more while keeping the VLPR-lane form's bits (`--test matvec mv_virtual_lanes`); COLZ's column grid fills the card for small-row products (the 64-row beta/alpha case). The host picks LPR/VLPR/COLZ per matrix (`crates/engine/src/matvec.rs`), so the idle-thread class #34261 fixes upstream is **addressed by construction** — the same verdict shape as items 161's #33992/#33993 (mechanisms MAD already ships). #34096 is the conversion-side format class (item 186's rule; MAD protects IQ4_XS) | **cross-checked as already absent**; the mechanism class is MAD's; no code |
| 188 | **The in-window batch, all in closed families**: #35371 (remove redundant DFlash2 copies/repeats, 15:13 — the DFlash2 family MAD's own replay closed, measured 158–207 vs MTP 246–268, items 154/179); #35383 + #35384 (a CUDA mapped buffer type for host memory and `--kv-offload-dir` K/V kept in pinned memory the GPU reads in place — the residency family, items 114/122/127/133/151/161, MAD VRAM-resident by design); #35406 + #35421 (ggml-alloc plan reuse — item 180's hardening batch, MAD has no ggml); #35423/#35424 (the UI uri-template pair); #28777 (DFlash2 + `--split-mode tensor` assert — DFlash2 family); #35284 (SYCL2 invalid device); the CPU quant-path cluster (#34842 q8_K AVX/AVX2, #35358/#35395/#35410 PTQ1_0/q8_K CPU paths, #26157 MXFP8 CPU, #30715–#30718 JQ*_K, #27983 IQ2/IQ3_NL) — CPU-only ggml types with no MAD path (item 115's rule), and the conversion side (item 186's rule) | Four more pricings of families the ledger already closed: DFlash2, residency, ggml-hardening, CPU-quant. Nothing in the batch touches the decode round | **swept**; nothing transfers |
| 189 | **The DDG trio re-priced**: the RTX 3060 hit-rate post and the AMD Ryzen AI Max article are item 184's two sources (already full-read/abstracted — no new numbers in-window); the edenai per-token-vs-per-task post (Artificial Analysis's 116 output tok/s at Xhigh against 205K-token task times) prices the cloud-side deployment view; **KarlMagenDavid/Apex-Qwen4-35B-A3B** (pushed ≈12-17) is a full-BF16 post-training with a custom re-aligned DFlash 2 drafter (−23.0 % held-out val loss) — the DFlash2 family MAD's replay closed; `untocodes/llama-cpp-vega-boosts`' RDNA3 decode-fusion benchmark note is dated 2026-10-29, older than every standing repo | The Apex repo is the second independent "re-aligned DFlash2" attempt after the GB10 runtime note's row (item 185's ninth drafter-contention premise statement) — MAD's replay verdict stands without a new run. The vega-boosts note is stale prior art beside the rdna3-qwen4-opt repo (item 42) | **recorded as ecosystem pricing**; no code |
| 190 | **This pass's nulls and standing items**: Strata's top commit is still 12-20 23:42 (item 137 stands), stew675 still the Quark merge at 12-20 21:53 (item 94 stands), sinference nothing past #62 (12-19), rdna3-qwen4-opt unchanged since 12-07, cennac/Strata-rdna3 unchanged (the 12-20 replica-mode notes), the `qwen4exp` search top still urakozz at 12-21 06:16 (item 111's family), **DSpine2 still has no GGUF** (HF search: the tencent original, the MLX conversion, the NVFP4-Infernix one — item 158's conversion-first note stands), the arXiv API returned **0 bytes** (the flakiness note of item 185 stands; the query stays on the source list), the HF daily papers' 50 entries carry no relevant hit, and one DDG sweep ("MoE expert mixed precision quantization hot cold") returned nothing | Nulls keep every standing item standing; item 158 remains the one external drafter lead and remains un-buildable until a GGUF exists | **swept**; nothing new transfers |

Net effect of the thirty-first pass: no new shippable lever — nothing in the window is safe to
write into the engine. The one idea with a quantization shape (#35422's hot/cold expert pool) is
conversion-side against a protected file and not a decode-round lever; the one idea with a kernel
shape (#34261's idle-group mat-vec, naming this exact model's K = 512/256 products) is addressed
by MAD's own LPR/VLPR/COLZ-parameterized skeleton; and the rest of the window is four closed
families re-priced. No `patches/` file was needed either — there is no design to draft for a
mechanism MAD already carries. **The 600 goal's arithmetic stands as item 162 priced it** (≈4.7
committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**). No GPU
touched, the serving route stayed up, the engine never ran with a model.

Sources: llama.cpp issues #35422 / #35423 / #35406 / #35284 / #28777 and PRs #35371 / #35383 /
#35384 / #35358 / #35421 / #35424 / #34842 / #35395 / #35410 / #26157 / #30715–#30718 / #27983
(list APIs + the #34261 body); beyondthe.news Vulkan dossier (12-17); Niko1221/Strata commit API;
stew675/llama.cpp commit API; sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit
list; cennac/Strata-rdna3 commit API; GitHub repo search `qwen4exp` by push date; HF model search
(`DSpine2`); arXiv API (0 bytes); HF daily papers; DDG sweeps (the three queries above);
`kernels/inc/matvec.glsl`, `crates/engine/src/matvec.rs` (the code cross-check for item 187).

## Thirty-second pass, 2026-12-21 (window ≈15:25→16:25 UTC 12-21: the RDNA4 MMVQ batch cap and the RDNA-HIP moe-cache ops price the under-VRAM and cross-arch tuning families from the gfx1201 side, the DFlash-fit PR names this exact model's drafter-OOM, the closed adaptive-MTP-depth PR corroborates MAD's depth-2 config, and the llamaperf/Unsloth snippets price vanilla llama.cpp on this card class from below)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35430, #35432, #35431,
#35429, #35428, #35427, #35426, #35425, #35244, #35354, #33402, #35063, #35189, #35331, #35424,
#35423 and the rest of the in-window batch), four full reads (the bodies of #35430, #35432,
#35189 and #27210), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo
search, the HF `DSpine2` model search, the arXiv API (0 bytes — third consecutive flake), the
HF daily-papers API (50 entries) and five DDG sweeps (three empty, two with hits). Six items,
numbered on from 190:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 191 | **PR #35430** (open, 16:20 UTC, in-window): "mmvq: cap dense MMVQ batch size at 4 on RDNA4" — `ggml_cuda_should_use_mmvq` still lets dense matmuls reach `MMVQ_MAX_BATCH_SIZE` 8 on gfx1201 while the MoE path was already capped at 4; on the RX 9070 XT columns 5..8 are faster on MMQ than MMVQ, +9.6 % aggregate on a 6-slot NemoChonk-Nano-95B-A7B Q3_K_M run. Partially addresses #29820; intersects #35190/#24386 | The MMVQ quant family and the RDNA4-specific tuning path: MAD has **no MMVQ surface at all** (no `mmvq` in any crate — grep-confirmed this pass) and is gfx1100, not gfx1201; MAD's decode round is single-column (the window verify is the batched form, sized per matrix by `crates/engine/src/matvec.rs`'s LPR/VLPR/COLZ choice — item 187's skeleton). The batch-crossover class (which kernel shape wins at which column count) is a knob MAD's host already picks per matrix by measurement, and the +9.6 % is a 6-concurrent-slot aggregate, not a decode-round number | **recorded**; cross-arch/cross-format pricing; no code |
| 192 | **PR #35432** (open, 16:19 UTC, in-window): "moe-cache: enable in-graph cache ops on RDNA HIP (gfx1201)" — `GGML_CUDA_INTERNAL_CACHE_OPS` (in-graph victim/prefetch cache management) enabled on wave32 RDNA HIP devices with CDNA on the host fallback; verified on the RX 9070 XT, 25/25 test-moe-cache-ops | The moe-cache family (after #34318's fit, items 191's sibling #35189 below): it exists because a 16 GiB card cannot hold the model and **misses are paid**. MAD is VRAM-resident by design (item-62 family) — every expert is on the card, there is no victim/prefetch decision to make in-graph, and the only precision surface is the protected UD-IQ4_XS file (QM01). Same verdict shape as items 184/188's residency pricings, now from the RDNA-HIP side | **recorded**; residency family; no code |
| 193 | **PR #35189** (open, 15:45 UTC, in-window): "fit: measure DFlash draft contexts, keep the draft ubatch in --moe-cache-fit" — with a target-bound drafter (DFlash2/EAGLE3/Gemma assistant) `--moe-cache-fit` and `--fit` measure nothing because the draft context needs `ctx_other`; the PR pairs the contexts for measurement and keeps the draft ubatch. Its own body **names this exact model**: on an RTX 4090 "the whole Qwen4-35B-A3B goes to the device and the drafter fails to load with out of memory" | Two closed families in one PR: the DFlash2 drafter family (MAD's replay verdict stands — measured 158–207 vs MTP 246–268, items 154/179, and the Apex re-alignment was the second attempt, item 189) and the fit/residency family (items 191/192 above). MAD's drafter is the in-file MTP block — it cannot OOM beside the trunk because it lives in the same file and the same VRAM budget, and MAD has no `--fit`-style partial-offload path to measure | **recorded**; DFlash2 + residency pricing; no code |
| 194 | **PR #27210** (closed unmerged, updated 15:30 UTC, in-window): "spec: add adaptive MTP draft depth (draft-mtp-adaptive)" — a counting state machine (climb counter + weighted drop-pressure accumulator) over the MTP depth, floor 3, recommended `--spec-draft-n-max 12`, with the PR's own experimental finding that "an MTP depth of 2 or 3 is close to optimal for reasoning and prose" and that below depth 7 the algorithm cannot reach useful heights | The adaptive-depth class MAD **built and closed by measurement**: `--spec-adaptive` (I1) caps depth per position by measured acceptance — "never fires where acceptance is healthy, ±0.25 % noise; oracle headroom (+6.4 %) is not predictable from decision-time signals" (S3). #27210 is a third shape of the same controller family (decision-time state machine vs MAD's measured-acceptance cap), closed unmerged upstream, and its depth-2–3-optimal finding corroborates MAD's shipped depth-2 config from the upstream side. The R3 tree remains the answer to the tokens-per-round question, not depth control | **recorded as corroboration**; the class is closed in MAD by measurement; no code |
| 195 | **The same-card-class pricing pair** (DDG snippets): the llamaperf RX 7900 XT page's user benchmark of **Qwen4-35B-A3B** — 6,187.78 tok/s prefill and 125.83 tok/s decode on a 20 GB XT with 32 GB system RAM — and its XTX page's Qwen3.8 27B line (peak 351, MTP ≈312 tok/s, a different model); the Unsloth `Qwen4-35B-A3B-GGUF` card's cached XTX title (2.5k prefill, 86–147 generation, "11 GB embedding table lives in cheap DDR4" — the live card page now says its benchmark table is "being finalized", so the snippet is the priced form, flagged as such) | Vanilla llama.cpp on this card class, from below: 86–147 (XTX, embedding table in DDR4) and 125.83 (XT, partial offload) decode against MAD's 310–340 on the XTX is the same spread items 159/184 started, now with the model's own card page in the band; the 6.2K prefill snippet also confirms MAD's prefill is not the outlier the 600 goal cares about (decode round, item 162). No new lever — the lead over vanilla is the engine work the records already account for | **recorded as ecosystem pricing**; no code |
| 196 | **This pass's nulls, batch sweeps and standing items**: the arXiv API returned **0 bytes** a third time (the flakiness note of items 185/190 stands; the query stays on the source list); three of five DDG sweeps returned nothing; the standing repos are unchanged (Strata still 12-20 23:42 — item 137, stew675 still the Quark merge 12-20 21:53 — item 94, sinference nothing past #62 of 12-19, rdna3-qwen4-opt unchanged since 12-07 — item 42, cennac/Strata-rdna3 the 12-20 replica-mode notes); the `qwen4exp` search top is still urakozz at 12-21 06:16 (item 111); **DSpine2 still has no GGUF** (tencent original, MLX, NVFP4-Infernix — item 158's conversion-first note stands); the HF daily papers' 50 entries carry no relevant hit (the one keyword hit is a well-log benchmark paper). The batch sweeps: #35431 (CUDA mma layout for dp4a MMQ — CUDA surface), #35429 (zero-IO lazy tensors out of load progress — loader UX), #35244 (Vulkan BF16 matmul CI regressions — CI), #35354 (MiniCPM5 converter — other model), #35428/#33402/#34786/#35423/#35424 (chat-acceptance/UI/server surface), #35427/#34953/#34287/#33546 (Metal), #35426 (CANN Ascend), #35331 (RPC recursion), #35063 (CPU f32 exp/sigmoid/tanh vectorization — CPU-only, item 115's rule), #35425 (probe noise), #35371 now **closed** (the DFlash2 copies PR item 188 priced in-window — family unchanged), #34174 closed (item 178 priced), #35389 updated (expert-upload batching — residency family) | Nulls keep every standing item standing; item 158 remains the one external drafter lead and remains un-buildable until a GGUF exists | **swept**; nothing new transfers |

Net effect of the thirty-second pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's two RDNA-side kernel/cache PRs (#35430, #35432) price the
cross-arch-tuning and residency families from the gfx1201 side against MAD's by-construction
matvec skeleton and VRAM-resident design; the DFlash-fit PR (#35189) re-prices the DFlash2 family
MAD's replay closed and names this exact model's drafter-OOM as the under-VRAM case MAD does not
have; the closed adaptive-MTP PR (#27210) corroborates MAD's measured depth-2 config and its S3
closure of the decision-time-controller class; and the llamaperf/Unsloth snippets price vanilla
llama.cpp on this card class from below. No `patches/` file was needed — there is no design to
draft for a mechanism MAD already carries or a family it does not need. **The 600 goal's arithmetic
stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands
unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran
with a model.

Sources: llama.cpp issues/PRs #35430 / #35432 / #35431 / #35429 / #35428 / #35427 / #35426 /
#35244 / #35354 / #33402 / #35063 / #35189 / #35331 / #27210 / #35371 / #35389 / #35425 (list API
+ the four full bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API;
sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit list; cennac/Strata-rdna3
commit API; GitHub repo search `qwen4exp` by push date; HF model search (`DSpine2`); HF model page
`unsloth/Qwen4-35B-A3B-GGUF` (live card: benchmarks "being finalized"); arXiv API (0 bytes);
HF daily papers; DDG sweeps (the five queries above; llamaperf snippets); `crates/server/src/
known_options.rs` + `args.rs` (`--spec-adaptive`, item 194), crate-wide grep (no MMVQ surface,
item 191).

## Thirty-third pass, 2026-12-21 (window ≈16:25→17:25 UTC 12-21: the qwen4exp hyper-connection/delta-net fusion FR (#34187) prices the fusion family against MAD's own fused hc and GDN kernels from the RDNA3 side, the LiteTree series (#35096) lands an external per-branch recurrent-state commit shape for the R3 tree plan, the closed fused-MoE PR (#33745) re-prices the expert-fusion family, and everything standing stands)

The window's sources: the llama.cpp issue and PR lists updated in-window (#34187, #35096, #33745,
#35442, #35443, #35434, #35439, #35441, #35437, #35435, #35147, #35039, #34425, #26291, #35440,
#34309, #35433, #35438, #35428, #35283, #27428, #33871, #33743, #34862, #35389 and the rest of the
in-window batch), two full reads plus the whole #34187 comment thread (eight comments: the RX 580
reproduction, the sigmaSd power-profile note, the 780M KLD check, the one-token-per-step KLD table,
the 12-13 re-measure, the 12-20 `fast`-branch roll-up and the in-window Intel iGPU comment), the
#35096 body (the LiteTree series 2/4), the #33745 body, the standing commit/PR APIs (Niko1221/Strata,
stew675/llama.cpp, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the
`qwen4exp` repo search, the HF `DSpine2` model search, the arXiv API (0 bytes — fourth consecutive
flake), the HF daily-papers API (50 entries) and two DDG sweeps (one with hits, one empty). Five
items, numbered on from 196:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 197 | **IS #34187** (open since 12-09, updated in-window 17:01: an Intel Xe-LP iGPU comment; full thread read): fuse the qwen4exp hyper-connection mix and the delta-net prologue on Vulkan — the branch (now in sigmaSd's `fast` fork: five fusions, `hc_up_pre` SCALE→SILU→q8_0 MUL_MAT→gated HC_PRE, `hc_down_norm` grouped-norm+matvec, in-place delta state per #27973, the delta-net prologue and output norm inside the scan shader, plus `HC_POST_NORM`) measures **+11–16 % tg128 on this exact model** across three cards (RX 7600 XT 51.8→60.2 and 55.9→62.0 on re-measures, 780M iGPU +4.9 %, Intel iGPU +2 % tg / +3.4 % pp), with the one-token-per-step KLD table settling that the two logit-moving fusions sit at the same distance from a CPU reference as master's own existing fusions (reduction-order sensitivity, not a defect); the author's own `hc_down_norm` fusion is off-by-default because it "was no faster than the two jobs it replaces" | Cross-checked against the tree this pass: MAD's fusion family is **already shipped on the decode side** — `kernels/inc/hc_up.glsl` is the fused HC mixer part B (residual add + W_up GEMV + gated mix + inject in one dispatch, TODO 5.2/6.3) with the per-format fused variants (`hc_up_aq4/aq8/q5_k/q6_k/q8_0.comp`, `hc_down_*`, `hc_mix`, `hc_act`, `hc_combine`, `hc_norm`), and `kernels/gdn_delta.comp` runs **state in place with the beta/softplus/decay prologue inside the scan kernel** ("GDN gated delta rule, one token, state in place") — the two fusions upstream lacks and MAD has by construction. The external +16 % prices against upstream's ~13-small-jobs-per-layer baseline; the family MAD does not yet have is the Strata-0007 GDN fusion set (item 6, `patches/gdn-fusion-strata-0007.md`: 2D-grid a/b, conv+a/b fusion, split rec, out-norm occupancy) — this pass's external numbers raise that patch's expected value from the ecosystem side (an independent RDNA3 team found +11–16 % in exactly this fusion class on the same card family) but change no verdict and no plan | **recorded as corroboration**; the fusion family is MAD's open patch design (item 6); no code |
| 198 | **PR #35096** (open, updated in-window 17:15; LiteTree series 2/4, depends on #35095, followed by #35097 CUDA scan and #35098 perf): LiteTree drafting with explicit parent indices and **CPU tree verification for Nemotron-H** — a DFlash-backbone draft GGUF with an embedded `litetree.*` head proposes several continuations, the target evaluates all rows in one pass, and each Mamba (recurrent) layer reads its parent's state and stores the updated state per node through **snapshot slots**, so verification can continue from a sibling in the same batch; one server slot (`-np 1`), multi-slot planned | The tree-with-recurrent-state shape is **exactly MAD's open R3 plan** (`patches/draft-tree-r3.md`: the O1 window commits +3.5 % more tokens/round, blocked on TreeWY and **per-branch GDN commit**). LiteTree's snapshot-slot commit path — each tree node gets a recurrent-state snapshot, the accepted path's parent chain selects which slot commits — is an external reference for the per-branch-commit mechanism R3 needs, from a different model (Mamba2 hybrid, DFlash backbone) and a CPU-only verification step. MAD's R3 is the attention+GDN hybrid with the QSA sparse rows, its own draft trees are the MTP-block ones, and the plan stays R3 → S5(c); LiteTree joins the R3 design's external-reference list rather than reopening anything | **recorded as R3 design reference**; no code |
| 199 | **PR #33745** (closed unmerged 12-19, updated in-window 16:52): "vulkan: fused MoE expert kernels (gate+up, down + expert sum)" — gate+up combined with GLU in one workgroup (split-K dense / one-subgroup-per-row experts), down+multi_add fused with the expert sum and scale/bias; +5.6 % geomean across eight MoE models on an RTX 5090 (+10.1 % best on Qwen3.5-35B-A3B NVFP4) | The fusion family again, and MAD carries it already: the fused expert GEMMs (`gemm_expgu`/`gemm_expgu_iq4_xs` gate+up variants, `gemm_exps`, the `hc_up_*`/`hc_down_*` fused quant GEMVs) plus `moe_combine`; the PR's own numbers are an RTX 5090 NVFP4 surface. Closed unmerged upstream; the class needs nothing from MAD's side | **recorded**; fusion-family pricing, closed upstream; no code |
| 200 | **The in-window batch, all in closed or absent families**: #35442 (independent SWA KV cache types `-ctks`/`-ctvs` — MAD's attention surface is the QSA indexer's full/sparse selected rows, there is no SWA layer class); #35443 (SYCL FP16 DPAS GQA16 on BMG G21 — SYCL surface); #35434 (Vulkan lost-max in multi-pass softmax — an upstream Vulkan bug class; MAD's attention kernels are hand-written behind their own same-bits parity gates to 262,144 blocks); #35439/#35441/#35437/#35435 (the OpenCL Q4_0/Q8_0 view-corruption cluster — OpenCL surface, MAD is Vulkan); #35147 (Vulkan BF16 coopmat2 device loss — upstream bug); #35039 (ggml graph reuse with shared meta compute buffers — item 188's ggml-hardening/allocator family); #34425 (ARM64 NEON F16xF32 vec_dot — CPU, item 115's rule); #26291 (RPC cached-tensor hashing parallelism — loader/RPC); #35440 (server DNS-rebinding Host check — server hardening, not a decode lever); #34309 (merged: server picks the transcription language for Qwen3-ASR — server surface); #35433 (Metal metallib build fix — Metal); #35438 (GPU stays in high power state while idling, audio models — power, not decode); #35428/#35283 (Muse Glimmer/Spark chat parsers — other model); #27428 (draft-mtp halves prompt processing on multi-GPU layer split — multi-GPU, MAD is single-card); #33871 (CUDA illegal access on ~20K prefill with `-fa` on this model — CUDA eval bug); #33743 (Qwen4 template cannot disable thinking — template surface; MAD serves through its own route and template); #34862 (RFC: CPU flash-attention decode for quantized KV — CPU); #35389 (batch expert uploads via `ggml_backend_tensor_set_n` — residency family, updated in-window) | Nothing in the batch touches the decode round or MAD's surface; the residency and ggml families re-price once more (items 188/192) | **swept**; nothing transfers |
| 201 | **This pass's nulls and standing items**: every standing repo unchanged (Strata still 12-20 23:42 — item 137, stew675 still the Quark merge 12-20 21:53 — item 94, sinference nothing past #62 of 12-19, rdna3-qwen4-opt unchanged since 12-07 — item 42, cennac/Strata-rdna3 the 12-20 replica-mode notes); the `qwen4exp` search top is still urakozz at 12-21 06:16 (item 111); **DSpine2 still has no GGUF** (the tencent original, netprojects' MLX conversion and wallawalla47's NVFP4-Infernix — item 158's conversion-first note stands); the arXiv API returned **0 bytes a fourth time** (the flakiness note of items 185/190/196 stands; the query stays on the source list); the HF daily papers' 50 entries carry one irrelevant hit (a well-log benchmark paper); the DDG hits are all the under-VRAM/NVIDIA pricing band again — gizai's NV4 build at 6,901 tok/s at 32× concurrency on an RTX 5090, nmductech's 3060 guide (38–55 tg with DFlash2 + Q4_0 KV), JetBrains Junie at 167 tg on a 4070 SUPER, mindstudio's Basalt at 927 tg on Blackwell NVFP4 — no lever MAD lacks, the same spread items 159/184/195 priced; one DDG sweep returned nothing | Nulls keep every standing item standing; item 158 remains the one external drafter lead and remains un-buildable until a GGUF exists | **swept**; nothing new transfers |

Net effect of the thirty-third pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline item (#34187 and the sigmaSd `fast` branch) is the
strongest external pricing yet of the fusion family on this exact model and this card family
(+11–16 % tg128 on RDNA3), but cross-checking the tree shows MAD already ships the two fusions that
matter (the fused HC mixer part B and the in-place GDN delta with its prologue inside the scan) —
the external numbers raise the expected value of the open GDN-fusion patch (item 6) without changing
the plan; the LiteTree series (#35096) lands an external per-branch recurrent-state commit shape
that joins the R3 tree design's reference list; the closed fused-MoE PR (#33745) re-prices the
expert-fusion family MAD already carries. No `patches/` file was needed — there is no design to
draft for a mechanism MAD already carries. **The 600 goal's arithmetic stands as item 162 priced
it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree →
S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a model.

Sources: llama.cpp issues/PRs #34187 (full body + all eight comments, updated 17:01 UTC) / #35096
(series 2/4 body) / #33745 (body, closed unmerged) / #35442 / #35443 / #35434 / #35439 / #35441 /
#35437 / #35435 / #35147 / #35039 / #34425 / #26291 / #35440 / #34309 / #35433 / #35438 / #35428 /
#35283 / #27428 / #33871 / #33743 / #34862 / #35389 (list API + the three full bodies); Niko1221/
Strata commit API; stew675/llama.cpp commit API; sasasin/sinference commit API; Theblackcat98/
rdna3-qwen4-opt commit list; cennac/Strata-rdna3 commit API; GitHub repo search `qwen4exp` by push
date; HF model search (`DSpine2`); arXiv API (0 bytes); HF daily papers; DDG sweeps (the two queries
above); `kernels/inc/hc_up.glsl`, `kernels/hc_mix.comp`, `kernels/gdn_delta.comp`,
`kernels/hc_up_q8_0.comp` (the code cross-check for item 197).

## Thirty-fourth pass, 2026-12-21 (window ≈17:25→18:25 UTC 12-21: Strata 0.2.37 ships as the Qwen4-35B-A3B engine — the release lands in-window (tag published 18:16 UTC) and retires the standing "Strata cannot load it" note — its QSA H16 LDS-overflow fix cross-checks against MAD's wide top-k as absent by construction, its XTX in-place Q8_0 packing prices the under-VRAM family on MAD's own card, and the DDG band re-surfaces the upstream-lineage 376 t/s gist)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35440, #34482, #30715,
#35403, #35247, #33394, #35445, #12557, #34423, #31388, #21452, #35421, #34342, #35231 and the
just-pre-window tail #35358, #34946, #35332, #35387, #34687), the Niko1221/Strata commit API — four
commits the standing records did not carry (the 0.2.37 release commit `642d27b` 11:26, the cuda12
dp4a guard `454723e` 13:41, the 0.2.37 fixes `c7e819c` 15:08 with the BF16 `blk.40` MTP quantization,
the R9700 QSA fix `841d729` 16:15 and the control/qwen4 vision default `7c98495` 16:24) — the full
v0.2.37 release body (34 KB, published in-window 18:16 UTC), the `qsa_select.cu` diff (full read),
the `docs/QWEN4_35B.md` and `docs/AMD_HIP.md` patches, the DrBoria gist (full read, 24.6 KB), the
standing commit/PR APIs (stew675/llama.cpp, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt,
cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3), the `qwen4exp` repo search, the HF `DSpine2`
model search, the arXiv API (0 bytes — fifth consecutive flake), the HF daily-papers API (50
entries) and two DDG sweeps. Five items, numbered on from 201:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 202 | **Strata 0.2.37** (release commit `642d27b` 11:26 UTC + four follow-ups, tag `v0.2.37` published in-window 18:16 UTC): Strata ships **Qwen4-35B-A3B engine 0.1.89** as a "landmark" release — 340 community PRs from 178 contributors, multi-arch CUDA/HIP/SYCL/Metal, DFlash2 + `SuffixDrafter` v3 `LOOK` (and `BwDeepSpec`), all four GSQ-RCO sizes including Q2_K_XL, universal CPU-moe/KV spill, and a ready-made `strata-q4-lite-0.1.89-linux-x86_64-hip-rx7900` package. RDNA3-side numbers in the release table: RX 7900 XT Compact-v3 PP +41.4 %/+51.9 %, DF2 `d4k`/`d16k` 177.6→205.5 / 144.4→173.7 tok/s, 128K/512K PP 4,027/735 | This retires two standing notes: `research/00`'s "Strata cannot load it" (2026-12-04 — true when written) and item 137's baseline (Strata mid-flight on NemoChonk, top commit 12-20 23:42 — superseded; the new standing top commit is `7c98495` 12-21 16:24). Every Qwen4-side lever in the release lands in a family the records already priced or closed: **DFlash2** — MAD's replay verdict stands (items 154/179/189); **`LOOK` suffix drafting** — MAD's `--suffix auto` is the stronger form (item 184's #35200 note); **GSQ-RCO conversion** — MAD protects the UD-IQ4_XS file, conversion-side class (item 186); **universal spill / CpuMoeMissPool / KV-spill** — the under-VRAM family (items 191/192), and the release's own words say the pools are "100 % dormant when VRAM holds the full model" — MAD is VRAM-resident; **BF16 `blk.40` MTP quantization** — MAD ships `mtp-q4k` already. The multi-slot C1–C64 concurrency story is a batch-serving engine's headline; MAD is the single-stream batch-1 design (item 153) | **recorded; the standing Strata note is re-based on 0.2.37**; ecosystem competitor pricing, nothing transfers, no code |
| 203 | **Strata QSA H16 LDS-overflow fix** (`841d729`, 12-21 16:15, `engine/src/kernels/cuda/qsa_select.cu`, R9700/gfx1201; full diff read): the packed-word top-k histogram `block_topk_wide_h16_r9700_kernel` unpacked two block indices from one u32 word (`(w & 0xffff) >> 5` / `w >> 21`) into an LDS histogram with no cap — block indices ≥ 996 over ran the histogram; the fix masks each field to 15 bits and clamps the bin to 995, and the same commit adds the missing `row < reach` bound to the valid-row guard in the four block-score kernels (an out-of-range pooled-key read) | Cross-checked against MAD's tree this pass: MAD's wide indexer top-k (`kernels/attn_topk_wide.comp`) is a three-pass (11/11/10-bit) radix select over the raw score bits with a 2048-entry per-pass histogram whose bin index is always masked (`(key >> shift) & (nb - 1u)`), and every thread's key range is bounded by `nv` before any read — **both the histogram-overflow class and the unbounded-row-read class are absent by construction**; the narrow `attn_topk.comp` keeps ≤ 32 keys per thread in registers. The same commit's `STRATA_R9700_Q4` comment re-prices the FP16-score QSA selection band ("HALVES 257.7 GB → 128.8 GB HBM traffic at 128K" on gfx1201); MAD's indexer pooled keys are F16 at every `--kv` (item 166) | **cross-checked as absent by construction**; the fix is RDNA4-only and MAD's shape is immune; no code |
| 204 | **Strata 0.2.37's XTX measurement** (`docs/AMD_HIP.md` patch, `STRATA_Q8_INPLACE=1`): on gfx11 the default `STRATA_Q8_PACKED=1` keeps a second packed copy of the dense Q8_0 matrices for decode — 110 matrices / 1,275 MiB on Qwen4-35B-A3B; in-place packing reclaims that VRAM for expert slots when the experts do not all fit, same decode kernel, same bits. Measured on **the RX 7900 XTX — MAD's own card** (Windows, engine 0.1.78, nokeepai Q6_K with 29.6 GiB of experts, MTP `--spec 3`): 5,433→5,923 expert slots, decode 121.2→128.3 tok/s with MTP and 93.7→97.2 without, 8K prompt 2,851→3,083 | The under-VRAM/expert-slots family (items 191/192) priced on MAD's own card: the win exists only where the experts do not all fit on the card. MAD keeps all 17.4 GB of routed experts resident within the ≈22 GiB budget at 131072 (`research/00`), carries no second packed dense copy to reclaim, and the 0.2.37 release's own residency pools are dormant in exactly MAD's configuration. The same table's RDNA3 rows (7900 XT/6700 XT) re-price the card family once more | **recorded**; residency-family pricing, no surface for MAD; no code |
| 205 | **The in-window batch and the DDG band**: batch — #34482 (llama-imatrix `--cpu-moe` split copy names — imatrix tooling), #30715 (JQ2_K–JQ6_K quant types, CPU — item 115's CPU rule), #35247 (cuBLAS instead of MMQ for ne11 ≥ 256 on sm_80 — CUDA surface), #33394 (hint injection for tools — server/tool surface, not decode), #35445 (OpenCL docs), #12557 (weighted rounding with cumulative search — conversion side, item 186's rule), #34423 (Xe flash-attention prefill on Alchemist — Intel), #31388 (SYCL gputop usage report), #21452 (Metal `GATED_LINEAR_ATTN` op — the GDN class on the Metal surface; MAD is Vulkan and ships GDN natively), #35421 (ggml-alloc in-place source relayout — item 188's ggml-hardening family), #34342 (ergo ReLU² guard), #35231 (chat tool-choice allowlist), plus the just-pre-window tail (#35358 CPU tiled-matmul split, #34946 OpenCL lazy FA compile, #35332 chat-parser refactor, #35387 docs typo, #34687 CUDA PAD_REFLECT abort); #35440 re-updated in-window (priced at item 200). DDG — the DrBoria gist, full read: **376.7 t/s decode on the RX 7900 XTX** with `Maggus407/AMD-XTX-Qwen4-Engine` commit `36ccb52` — MAD's own upstream lineage (Crimson) — 2k prompt / 262144 context / MTP `--spec 2`, a 100 %-acceptance count prompt, with the gist's own A/B table (spec off 163.0 t/s; prose 258.9, code 334.8, predictable text 375.6) and ~4.7–4.9K t/s prefill: the acceptance-dependent spread and the prefill band the records already carry (items 159/184/195), from the fork's own parent engine; Sikianri/qwen4-35b-a3b-rdna3 (Strata HIP/DFlash2 210.18 t/s on XTX) quiet since 12-06; the xda "free speed boost" flag article (~12-16, outside the window) is bot-blocked on fetch and reads from its title (8 GB laptop, MoE models) as the expert-offload/under-VRAM family; the second DDG sweep re-surfaced #33945 (CUDA QSA indexer ~12 t/s at 100–190K — CUDA surface), #34069 (Intel iGPU GPU-bound), the Unsloth docs and the computingforgeeks RTX 4090 post | Nothing in the batch touches the decode round or MAD's Vulkan surface; the DDG hits are pricing-band again — the headline (the upstream-lineage gist) is MAD's own family measured on 12-12, before the fork's current state, and its methodology note (compare only on an identical prompt) is the records' own rule | **swept**; nothing transfers, no code |
| 206 | **This pass's nulls and standing items**: the arXiv API returned **0 bytes a fifth time** (the flakiness note of items 185/190/196/201 stands; the query stays on the source list); the HF daily papers' 50 entries carry no relevant hit (the two keyword hits are 3D-reconstruction papers); the `qwen4exp` search top is still urakozz at 12-21 06:16 (item 111); **DSpine2 still has no GGUF** (the tencent original, the MLX conversion, the NVFP4-Infernix one — item 158's conversion-first note stands); stew675 still the Quark merge 12-20 21:53 (item 94); sinference nothing past #62 of 12-19; rdna3-qwen4-opt unchanged since 12-07 (item 42); cennac/Strata-rdna3 still the 12-20 replica-mode notes | The one standing change is item 202's Strata re-base: the standing note becomes "Strata 0.2.37, Qwen4 engine 0.1.89, top commit `7c98495` 12-21 16:24 — a Qwen4-35B-A3B competitor whose levers are all closed families for MAD" | **swept**; the pass's yield is the Strata re-base and the QSA cross-check |

Net effect of the thirty-fourth pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline is Strata 0.2.37 arriving as a Qwen4-35B-A3B engine:
a competitor, not a lever — every Qwen4-side mechanism in it (DFlash2, `LOOK` suffix drafting,
GSQ-RCO conversion, universal spill) sits in a family the records already closed by measurement or
does not need because MAD is VRAM-resident, and the release's own text says its residency pools go
dormant exactly in MAD's configuration. The QSA H16 LDS-overflow fix cross-checks as absent by
construction in MAD's masked radix wide-top-k. The upstream-lineage 376 t/s gist re-surfaces the
acceptance-dependent pricing band the records already carry. **The 600 goal's arithmetic stands as
item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

Sources: llama.cpp issues/PRs #35440 / #34482 / #30715 / #35403 / #35247 / #33394 / #35445 / #12557 /
#34423 / #31388 / #21452 / #35421 / #34342 / #35231 / #35358 / #34946 / #35332 / #35387 / #34687
(list API); Niko1221/Strata commit API (`642d27b`, `454723e`, `c7e819c`, `841d729`, `7c98495`) +
release `v0.2.37` body (published 18:16 UTC) + the `qsa_select.cu` diff + the `docs/QWEN4_35B.md`
and `docs/AMD_HIP.md` patches; DrBoria gist (raw, full read); Sikianri/qwen4-35b-a3b-rdna3 commit
API; stew675/llama.cpp commit API; sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt
commit list; cennac/Strata-rdna3 commit API; GitHub repo search `qwen4exp` by push date; HF model
search (`DSpine2`); arXiv API (0 bytes); HF daily papers; DDG sweeps (the two queries above; the xda
article fetch was bot-blocked); `kernels/attn_topk_wide.comp`, `kernels/attn_topk.comp` (the code
cross-check for item 203).

## Thirty-fifth pass, 2026-12-21 (window ≈18:25→19:25 UTC 12-21: the Vulkan FP8-KV Flash-Attention PR prices the KV-quant family with no gain on MAD's own card class, the ngram-mod tag check and the hybrid-checkpoint server fix close against MAD's exactness rule and own-server design, the GDN-2 paper and the quivent MTP notebook land as architecture-side and R3-corroborating reads — nothing shippable)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35447, #35446, #35445,
#35443, #35439, #35384, #35377, #35020, #34105, #33856, #33394, #32486, #30715, #25592, #21452,
#12557), three full reads (the bodies of #35377, #33856 and #25592), the standing commit/PR APIs
(Niko1221/Strata, stew675/llama.cpp, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt,
cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3), the GitHub repo search `qwen4exp` by push date,
the HF `DSpine2` model search, the arXiv API (0 bytes — sixth consecutive flake) plus a direct fetch
of the GDN-2 abstract page, the HF daily-papers API (50 entries) and three DDG sweeps. Four items,
numbered on from 206:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 207 | **Vulkan FP8 KV Flash Attention** (PR #35377, open, updated in-window 19:07; full body read): extends llama.cpp's Vulkan FA to FP8 KV — on devices with native FP8 (the R9700/gfx1201 table: Llama-3.1-8B tg64 at 32768 cache 55.7→67.7 tok/s, gpt-oss-20b 512-row 33280-token K/V 3876→2833 µs) it runs Q/P in FP8 with Q·K and P·V in FP8; **on devices without FP8 hardware it converts to fp16 and runs the existing fp16 FA shaders** | The PR's own structure prices this against MAD twice over: the RX 7900 XTX (gfx1100) has no native FP8 matrix path, so MAD's card class would take the convert-to-fp16 branch — zero decode gain — and the native-FP8 branch carries the body's own "costs some accuracy" caveat. MAD ships Q8_0 KV at every context with the tiered cache (T2, item 11) and the records forbid numerical downgrades that do not pass the KL gate (the thirtieth pass's SYCL chunked-GDN F16 note is the standing example); int8 KV with rotation stays parked in X. The KV-quant family is closed for MAD by rule, and this PR adds no new surface to it | **closed family, re-priced**; no code |
| 208 | **The ngram-mod tag check and the hybrid checkpoint fix** (#33856, full body read; #25592, full body read): #33856 stores a 32-bit SplitMix64 tag per ngram-mod slot so a hash-collision lookup returns nothing instead of a wrong continuation — a 64-token draft chain stops at the bad link; #25592 re-implements the hybrid/recurrent checkpoint fix (restore only at the exact saved position, erase diverged checkpoints, end-of-prompt checkpoints exempt from `--checkpoint-min-step`, nearest-neighbor eviction) for agentic sessions | #33856 prices against MAD's exactness rule: MAD verifies every draft against the target, so a wrong ngram link costs one rejected round, not silent degradation — and item 184 already priced the model-free ngram-drafter class (#35200: no gain over ngram-simple; MAD's `--suffix auto` is the stronger form). #25592 is the llama.cpp server/session surface: MAD serves through its own batch-1 single-stream route and does not context-shift (the twenty-eighth pass's PLE-history note); checkpoint restore at exact positions is a mechanism MAD's session handling does not have a slot for | **closed families**; no code |
| 209 | **GDN-2 and the quivent MTP notebook** (arXiv 2605.22791, NVIDIA research page 12-09, abstract fetched direct; quivent/qwen-mtp-research, README full read, last push 2026-08-11): GDN-2 decouples the erase and write roles of the delta rule's scalar gate into channel-wise gates `b_t`/`w_t`, generalizing GDN and KDA, with a chunkwise WY algorithm for *training*; the quivent notebook is eight MTP variants for Qwen3.5-27B in llama.cpp — adaptive chain, predictive hidden, drift refresh, perturbed-head ensemble, branching tree with per-branch `id_last`, ensemble fast-path, rollback batching (N×T=1 rollback re-decodes as one T=N batch), per-position heads (design) — whose pre-fix speedups (1.16–2.5×) the repo's own write-up invalidates with a one-line cache-bookkeeping bug, post-fix only the tree/rollback family survives as sound | GDN-2 is architecture/training-side: MAD serves a fixed model's math, and the parked WY item (5, section E/C1) is about a bit-exact window scan of the *shipped* GDN form, not a new gate — the paper's WY is a training algorithm for a different rule. The quivent notebook is a different model, eight months old, and its own headline lesson (validate output text against ground truth) is the records' own parity rule; its surviving variants — tree-fork verify, per-branch `id_last`, rollback batching — are exactly the shape of MAD's open R3 tree plan, so it joins the R3 external-reference list next to LiteTree's snapshot slots (item 198); the drift-refresh (periodic plain decode to bound GDN recurrence drift) is a decision-time acceptance trade the records closed by S3's oracle-headroom measurement (item 10) | **R3 corroboration; architecture-side n/a**; no code |
| 210 | **This pass's batch, sweeps and nulls**: batch — #35447/#32486 (SYCL DPAS and F16-KV/re-tiled Q8_0 arms on Xe2 — the SYCL surface, item 200), #35446 (Metal fused FP32 add+scale / sigmoid+mul — the Metal surface, and the fusion family MAD already carries, items 197/199), #35439 and #35445 (the OpenCL view/docs pair, priced at item 205), #35020 (quantize-logic refactor out of libllama — tooling), #34105 (rpc tensor bounds validation — hardening), plus the pre-window tail already priced (#35384, #33394, #30715, #21452, #12557). DDG sweep 1 re-surfaced the under-VRAM/vanilla pricing band (vramladder ~93 tok/s with the n-gram table in RAM, fitgpu 121.7 at 4-bit, llm-bench.io 65.3 Q8_K_XL, getpcready, inferenceacademy — all below MAD's measured 310–340) and the DrBoria gist (full-read at item 205); sweep 2 (GDN kernel optimization) led to GDN-2 (item 209); sweep 3 (MTP acceptance) led to the vLLM/Raschka MTP docs (the MTP head MAD ships since M1, item 1) and the NodeNestor qwen3.5-27b-mtp repo (old, different model). Nulls: the arXiv API returned **0 bytes a sixth time** (the flakiness note stands; the direct abstract fetch worked, so the query stays on the source list), the HF daily papers' 50 entries carry one irrelevant hit (3D reconstruction), **DSpine2 still has no GGUF** (the same three models — item 158's conversion-first note stands), the `qwen4exp` search top is still urakozz at 12-21 06:16 (item 111), and every standing repo is unchanged (Strata top `7c98495` 12-21 16:24, stew675 12-20 21:53, sinference #62 of 12-19, rdna3-qwen4-opt 12-07, cennac/Strata-rdna3 12-20, Sikianri 12-06) | Nothing in the batch touches the decode round or MAD's Vulkan surface; the sweeps are pricing-band, architecture-side or R3-corroborating again | **swept**; no code |

Net effect of the thirty-fifth pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's two full-read PRs price closed families against MAD's own
structure (the FP8-KV PR's no-FP8-hardware branch means zero gain on MAD's card class on top of the
KL-gate rule; the ngram tag check is redundant under MAD's verify-every-draft exactness rule), the
hybrid-checkpoint fix is a server surface MAD's own route does not have, and the two reads with
design content (GDN-2, the quivent notebook) land as architecture-side context and external
corroboration of the open R3 plan rather than levers. **The 600 goal's arithmetic stands as item
162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

Sources: llama.cpp issues/PRs #35447 / #35446 / #35445 / #35443 / #35439 / #35384 / #35377 (full
body) / #35020 / #34105 / #33856 (full body) / #33394 / #32486 / #30715 / #25592 (full body) /
#21452 / #12557 (list API + the three full bodies); Niko1221/Strata commit API; stew675/llama.cpp
commit API; sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit list;
cennac/Strata-rdna3 commit API; Sikianri/qwen4-35b-a3b-rdna3 commit API; GitHub repo search
`qwen4exp` by push date; HF model search (`DSpine2`); arXiv API (0 bytes) + the direct
arxiv.org/abs/2605.22791 fetch; quivent/qwen-mtp-research README (raw, full read); HF daily
papers; DDG sweeps (the three queries above); `docs/IDEAS.md` items 1/5/10/11/158/162/184/197–199
and `research/00` (the records cross-checks).

## Thirty-sixth pass, 2026-12-21 (window ≈19:25→20:25 UTC 12-21: scoria — a second from-scratch engine for exactly this model on exactly this card — prices below MAD's band with every mechanism in a closed family, the two Dec-18 spec-decode papers price the separate-draft and fixed-shape families against MAD's single fused round and batch-1 design, the in-window llama.cpp batch and the standing repos transfer nothing — nothing shippable)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35455, #35421, #35454,
#35453, #35431, #35020, #35451, #35450, #32758, #35452, #28777, #35430, #33375, #35031, #33646,
#31968, #35449, #35432, #33475, #35448, #34961, #31509 and the just-pre-window tail), four full
reads (#35455, #33375, #35031, #35448) plus #32758/#35452 bodies and the #31509 comment tail,
**the scoria.wzh.ng site (full read, 17 KB) and the thiefyzheng/scoria repo API**, the standing
commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3), the `qwen4exp`
repo search (after one 403 rate-limit retry), the HF `DSpine2` model search, the arXiv API (0
bytes — seventh consecutive flake) with the direct `cs.DC/recent` listing read (two speculative-
decoding papers), the two abstract pages fetched direct, the HF daily-papers API (50 entries) and
two DDG sweeps (the scoria find). Four items, numbered on from 210:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 211 | **scoria** (`thiefyzheng/scoria`, site `scoria.wzh.ng`, full read; v0.2.2, created 2026-12-09, last push 2026-12-15 23:17 UTC, MIT engine + Apache-2.0 weights, 6 stars): "Lean Qwen4-35B-A3B inference engine for the RX 7900 XTX (gfx1100, HIP)" — from-scratch C++/HIP, "built specifically for RDNA 3's `v_wmma_f32_16x16x16_f16` and 96 MiB Infinity Cache", inspired by Basalt. Numbers on the same card: plain decode ~163 (stock) / ~174 (OC `g4u5d5`) tok/s, MTP `--mtp 3` ~209 bench / 190–290 tok/s (its own llama.cpp Vulkan baseline on the same 24-prompt specbench: ~94 plain / ~114 `draft-mtp`), prefill 512/2K/8K 3,394/5,334/5,760 and 32K/61K/131K/250K 5,542/5,221/4,597/3,782 tok/s, 1M-context decode 74.8 tok/s at 22.3 GiB **bit-exact**, lm_head gemv (q6g32) 967 GB/s (427 µs, −106 MiB). Default pack 5.31 bpw: routed experts on ik_llama.cpp's IQ5_KS/IQ5_K grids with a fresh imatrix plus per-layer sweeps (`dk20` down→IQ5_K first 20 layers, `hcu10` hyper-connection `input_mix_weight_up` f16 first 10, `h6` lm_head q6g32, `mq4` MTP-experts Q4_K for −75 MiB, `i8g64` the rest int8); code KLD 0.01408 vs UD-Q4_K_XL's 0.01619 (−13 %) and wiki KLD −9 %, top-1 96.24 %/93.07 %. Mechanisms: **host-RAM QSA KV streaming** (full FP16/INT8 KV in mapped pinned host RAM, indexer keys in VRAM, fronted by a direct-mapped GPU hot-group cache, bit-for-bit identical to VRAM-only KV to 1M), **8K macro-batch prefill** (BM=128 grouped MoE, VRAM KV staging, borrowing the MTP experts' VRAM during prefill and restoring it byte-exact), `--think-budget` (closes runaway thinking blocks, resumes from KV), a 512-token content-addressed SSD prefix cache, CPU vision, opt-in second NVIDIA GPU | Cross-checked against the tree and the records: decode 190–290 sits **below MAD's measured 310–340** (and the DrBoria gist's acceptance-dependent 163.0–375.6 spread, items 159/184/195), and its own llama.cpp baseline prices the card class from below like the rest of the band. Every mechanism is a closed family: the **v_wmma build** — MAD already carries the WMMA surface on the side it pays (prefill: B1/F6 one WMMA product per indexer-score round, 77→9 ms per 1,024 tokens at 123K; B3 single-f16 WMMA decode-in-kernel, 2,736→3,830 prompt tok/s; the `MAD_ENGINE_NO_WMMA` capability path) and the decode side is **measured** against it — "WMMA wastes 12 of 16 rows at ≤ 4 columns", C5's 8-column window ≈18.5 ms gaining nothing, and no 4-bit cooperative matrix on RADV (TODO line 3702); the **IQ5_KS packs** — the conversion side (item 186's rule: MAD protects the UD-IQ4_XS file, re-quant only through QM01's qualify route); the **host-RAM QSA KV streaming** — the T2 tiered K/V cache family MAD ships (item 11), its 74.8 tok/s at 1M the streaming-bandwidth price; the **8K macro-batch + MTP-expert VRAM borrow** — the prefill family and the drafter-contention premise the GB10 note and the DFlash2 replay verdicts already priced (items 154/179/189); `--mtp 3` — MAD's depth-2 is the measured config and the decision-time depth-controller class is closed by S3 (item 10, #27210); think-budget/prefix cache/serving — server surfaces MAD's own route does not have. The per-layer upgrade sweeps (`dk20`/`hcu10`/`mq4`) re-price the conversion family once more on this exact model | **recorded as a new standing competitor**; nothing transfers, no code |
| 212 | **The two Dec-18 speculative-decoding papers** (abstracts fetched direct after the API's seventh 0-byte answer): **Spec-MK** (arXiv 2612.30452) fuses target verification, acceptance decisions, KV-cache correction and drafting into **one persistent MegaKernel** on a B200 — drafting overlaps verification, a skippable fallback chain is prearranged with inputs ready per stopping position, draft operators are sliced into SMs freed by narrowing the target's allocation — 1.24–1.33× over the sequential baseline at batch 1, short contexts, 3-token chains, single-layer EAGLE3; **Padding-Aware Adaptive Speculative Decoding** (arXiv 2612.31105) keeps fixed-shape deterministic execution and reuses the reserved padding positions for speculative verification without changing the target shape, predicting candidate acceptance and round cost to pick batch-wide drafting depth and per-request verification lengths jointly — H200/Qwen3-32B, mean e2e latency −37.9 % | Spec-MK's premise is a **separate draft model with its own SM allocation to overlap** — MAD's drafter is the in-file MTP block and the round is already one fused window pass (draft + verify inside the same 7.8 ms round, depth 2): there is no separate draft work to overlap and no second model's allocation to narrow, and the persistent single-launch shape is the extreme of the single-round design MAD already has. Its prearranged fallback chain with per-stopping-position inputs is R3-adjacent reading (tree verification with rollback = the same input-prearrangement shape) and joins the R3 external-reference list next to LiteTree's snapshot slots (item 198) and the quivent notebook's rollback batching (item 209). Padding-Aware is **fixed-shape batch serving**: MAD is batch-1 single-stream (item 153), has no reserved padding positions to reuse, and acceptance-predictive depth/length control is the decision-time-controller class S3 closed by the oracle-headroom measurement (item 10; #27210 closed at item 191) | **closed families; Spec-MK joins the R3 reference list**; no code |
| 213 | **The in-window llama.cpp batch**: #35455 (full body: ggml-alloc must not reuse a broadcast src in place — the #35421 realloc/assert pair, the ggml-hardening family item 188 prices), #35453 (ggml_arange step/element-count validation — hardening), #35454 (CUDA non-contiguous I64 cpy), #35431 (CUDA dp4a MMQ with the mma data layout), #35449 (quantize: drop copied general.alignment), #35450 (convert: minicpm5moe leading_dense_block_count fix), #35451 (README docs), #35031 (full body: TiDAR self-speculative decoding for Zaya 1.5 — diffusion heads, single/two-forward modes, a different model; the speculation family is closed at M1's in-file MTP and the R3 plan), #33375 (full body: HIP DPP warp-reduce stride cases — "the gains are small or even none", the stated purpose is wave64 coverage for CDNA/GCN — the HIP surface; MAD is Vulkan wave32 with its own reductions), #35448 (full body: vulkan keep-views-before-readers epilogue placement — an upstream meta-backend reordering bug class; MAD's kernels are hand-written behind their own same-bits parity gates), #35452 + #28777 (Muse Glimmer 1.5 + draft-dflash2 `--split-mode tensor` crashes at ~10K prefill — a different model, and the DFlash2 family closed by MAD's replay verdicts, items 154/179/189/202), #32758 (body: `LLAMA_SERVER_CACHE_HUGEPAGE=1` THP for saved cache-state buffers — server surface, H100 TTFT numbers), #31509 (in-window update: the 680M all-NaN logits traced to Mesa's ACO compiler — an experimental `s_waitcnt_depctr 0x0fff` patch between back-to-back `v_dot4` on GFX10_3 — driver-side, a different chip than MAD's gfx1100, and MAD's dot products are its own parity-gated kernels; joins the nan_check triage notes), #35430/#35432 (closed in-window: the RDNA4 MMVQ cap and the RDNA-HIP moe-cache in-graph ops — both priced at item 191), #35421 (re-updated, item 200's family), plus the pre-window tail already priced (#35377, #33856, #25592 at items 207–208) | Nothing in the batch touches the decode round or MAD's Vulkan surface; the ggml-hardening, conversion-tooling, CUDA, HIP, SYCL, server and driver bands all re-price once more | **swept**; nothing transfers, no code |
| 214 | **This pass's nulls and standing items**: the arXiv API returned **0 bytes a seventh time** (the flakiness note of items 185/190/196/201/206/210 stands; the direct `cs.DC/recent` listing worked and yielded item 212's two papers, so the listing stays a fallback source); the HF daily papers' 50 entries carry no relevant hit; the `qwen4exp` search top is still **urakozz at 12-21 06:16** (item 111) — the new entries are CPU-side (Virathamere/hawk-llm, a Rust AVX-512 engine for a Ryzen H 255 laptop — item 115's CPU rule) or a different model/backend (DevDock-AI/Speedy for Qwen3.8-Flash-Next, drwolfen/radiance-vllm on the R9700); **DSpine2 still has no GGUF** (the same three models — item 158's conversion-first note stands); every standing repo unchanged (Strata top `7c98495` 12-21 16:24 — item 202's re-base stands, stew675 12-20 21:53 — item 94, sinference #62 of 12-19, rdna3-qwen4-opt 12-07 — item 42, cennac/Strata-rdna3 12-20, Sikianri 12-06); the DDG sweeps: scoria (item 211), Strata issue #8136 (the Dec-5 "Balanced .strata decodes at 8.8 tok/s on XTX" report — a broken-build user bug, not a lever), the consumer pricing band (geeky-gadgets/neowin laptop guides at 40–67 tok/s, thomaswildetech's RTX 3060 expert-cache post — the under-VRAM family) and Basalt (jesdga95/basalt, 9,136 stars, NVIDIA Blackwell, pushed in-window 12-21 20:19 — the records already carry it, item 201's band; scoria cites it as inspiration; NVIDIA-only, no lever for this card) | The one standing change is item 211's scoria note: the standing list gains "scoria v0.2.2, HIP/v_wmma, XTX-only, MTP 190–290 tok/s — a competitor below MAD's band whose every mechanism is a closed family" | **swept**; the pass's yield is the scoria standing note and the R3-reference addition |

Net effect of the thirty-sixth pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline is **scoria**, the second from-scratch engine built
for exactly this model on exactly this card: its decode (190–290 tok/s MTP) prices below MAD's
measured 310–340, and every mechanism in it — the RDNA3 WMMA build, the IQ5_KS conversion packs,
the host-RAM QSA KV streaming, the macro-batch prefill with the MTP-expert VRAM borrow, `--mtp 3`
— sits in a family the records already closed by measurement (decode WMMA row-waste, C5/B3) or
that MAD already ships (the T2 tiered cache, depth-2 MTP, the prefill-side WMMA products) or
protects by rule (the UD-IQ4_XS file). The two Dec-18 papers price the separate-draft overlap and
the fixed-shape padding-reuse families against MAD's single fused in-file-MTP round and batch-1
design, with Spec-MK's prearranged fallback chain joining the R3 external-reference list. **The
600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round)
and the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up,
the engine never ran with a model.

Sources: llama.cpp issues/PRs #35455 (full body) / #33375 (full body) / #35031 (full body) /
#35448 (full body) / #32758 (body) / #35452 (body) / #35421 / #35454 / #35453 / #35431 / #35020 /
#35451 / #35450 / #28777 / #35430 / #33646 / #31968 / #35449 / #35432 / #33475 / #34961 / #31509
(comment tail) (list API + the full bodies); `scoria.wzh.ng` site (full read) + `thiefyzheng/scoria`
repo/commit API + `jesdga95/basalt` repo API; Niko1221/Strata commit API; stew675/llama.cpp commit
API; sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit list; cennac/Strata-rdna3
commit API; Sikianri/qwen4-35b-a3b-rdna3 commit API; GitHub repo search `qwen4exp` by push date;
HF model search (`DSpine2`); arXiv API (0 bytes) + the direct `arxiv.org/list/cs.DC/recent`
listing + the 2612.30452 and 2612.31105 abstract pages; HF daily papers; DDG sweeps (the two
queries above); `docs/TODO.md` lines 3702/4819/4865/4880/4890/4896/4898/4900 (the WMMA-family
records), `research/rdna3-external-review/REPORT.md` + `runs.csv` (the `MAD_ENGINE_NO_WMMA`
cross-check) and `docs/IDEAS.md` items 11/154/158/159/162/179/184/186/189/195/198/201/202/209
(the records cross-checks).

## Thirty-seventh pass, 2026-12-21 (window ≈20:25→22:25 UTC 12-21: the OpenCL qwen4exp pair prices the sparse-attention and narrow-batch families against MAD's own shipped designs, the RDNA3 Vulkan coopmat zero-sign bug cross-checks as absent by construction in MAD's NONE-guarded f32 attention, the two direct-listing papers are architecture/training-side — nothing shippable)

The window's sources: the llama.cpp issue and PR lists updated in-window (#28356, #35463, #35464,
#35431, #25592, #35362, #30185, #23683, #34760, #35445, #35457, #30077, #34494, #34291, #35237,
#35461, #35020, #35459, #35455, #34482, #34321, #33149, #35456, #35452, #35421, #31509, #34961,
#35454, #35453, #35451, #35450, #32758, #28777, #35430, #33375, #35031, #33646, #31968, #35449,
#35432, #33475, #35448, #35354, #34504, #21452, #35439, #34105, #35377, #33856, #35384, #33394,
#35447, #32486, #35443, #35446, #12557, #30715, #35440), two full reads (#35463, #35464) plus the
#34760 body and the #28356 body, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-
rdna3, thiefyzheng/scoria), the `qwen4exp` repo search, the HF `DSpine2` model search, the arXiv
API (0 bytes — eighth consecutive flake) with the direct `cs.DC/recent` listing read, two abstract
pages fetched direct (2612.31103, 2611.25813), the HF daily-papers API (50 entries) and three DDG
sweeps. Five items, numbered on from 214:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 215 | **The OpenCL qwen4exp pair** (#35463 + #35464, both full bodies, both open, updated in-window 22:12; Adreno X2-90/850, the same qwen4exp architecture MAD serves): **#35463** — the OpenCL FA was ignoring the `n_kv_max` hint (op param 4) that qwen4exp's sparse attention layers set, attending over the whole cache; fix 1 keeps a sparse mask off the int8 `KQV` GEMM (a sparse mask leaves masked entries in almost every 32-entry block, and the #34148 GEMM re-sums such a block from the f16 V at ≈50× the GEMM's own cost — the prefill takes the f16 decomposed path instead), fix 2 gathers the visible cells (when `n_q * n_kv_max` covers at most half the cache, padded to 256) with their K/V/mask rows into dense scratch and runs the existing kernels over that; Adreno X2-90 Qwen4-35B-A3B Q4_0: pp512@d4096 123.1→329.2 tok/s (2.67×), tg64@d32768 58.8→135.0 (2.30×), KL unchanged, `GGML_OPENCL_FA_SPARSE=0` off-switch. **#35464** — Qwen4 prefill/narrow-batch routing: split-K for narrow q4_0/q4_1/q8_0 GEMMs, dp4a GEMM for M not a multiple of 64, 256-row admission for long-K q4_0 (the 260-row hyper-connection projections 260×8192 were the worst shape), per-column q4_0/q5_0 GEMVs for the 2–8 columns speculative verification produces, a 4-row q4_K GEMV for ≤512-row weights (+3.7 % decode on a 4-layer qwen4exp Q4_K_M test model, 159.9→165.8), a tiled dim-0 concat and an LMT ssm_conv tile; pp512 409.7→510.0 (+24.5 %), tg128 +2.2 % | Both price closed families against MAD's own shipped designs. MAD ships **sparse attention as the design** — the QSA indexer (`attn_topk_wide.comp`'s masked three-pass radix top-k), the sparse/prefill-attention kernels with explicit NONE guards, Q8_0 KV at every context plus the T2 tiered cache (item 11) — so "the backend ignored the sparsity hint" is a bug class of a backend that never implemented sparsity, and the "gather the visible cells when they are under half the cache" optimization is the shape MAD's own indexer-driven gather already has. MAD's narrow-batch surface is its own LPR/VLPR/COLZ-parameterized matvec skeleton (item 191 priced #34261 against exactly these K=512/256 products), and the decode round's 2–4-row verify is C5's measured shape; the Adreno dp4a/coopmat kernel structure does not transfer to RADV Vulkan wave32, and the prefill side is already MAD's WMMA-products family (B1/F6/B3) | **closed families, re-priced on the same architecture**; no code |
| 216 | **The RDNA3/RDNA3.5 Vulkan coopmat1 flash-attention zero-sign bug** (#34760, open, updated in-window 21:46; the body read): on RDNA3/RDNA3.5 devices with `KHR_coopmat` but without `NV_coopmat2`/`xe_fa` (8060S, 780M, 890M, 9060 XT expected), `flash_attn_cm1.comp`'s P·V accumulator is fp16 and a −inf-masked KV cell holding a **negative V** changes some outputs by 1 fp16 ulp — the masked cell's P = 0 makes the P·V term −0 (`0 × negative V = −0`), so the output depends on data the mask should hide; the reporter traces master's `flash_attn_base.glsl` O_TYPE and finds no fix commits | Cross-checked against MAD's tree this pass: MAD's attention **never forms a masked P×V product at all** — `pf_attn_q8.comp`'s phase 3 gates every cell with `c0c != NONE ? el[…] * dscale(…) : 0.0` (a masked cell never touches V, so no zero-sign term is ever created), `attn_dense.comp`/`pf_attn_q8.comp` mark empty chunks with NINF and `attn_combine` skips m = −inf, and the accumulators are f32 (the hi/lo split ACC) behind MAD_VERIFY's same-bits parity gates against the CPU reference — a zero-sign class that shifts an fp16 accumulator cannot pass MAD's gate silently. The bug is llama.cpp's coopmat shader path, which MAD does not use; it joins the nan_check triage notes (item 213's 680M ACO note) as a known zero-sign-adjacent class on RDNA3 hardware | **cross-checked as absent by construction and gate-covered**; no code |
| 217 | **The two direct-listing papers** (abstracts fetched direct): **Joint Runtime Optimization of Expert Count and Precision** (arXiv 2612.31103, submitted 2026-12-18) — on-device MoE inference jointly optimizes expert count and per-expert precision per token and layer under a shared average bit budget, with calibration-aware error prediction that evaluates candidate configurations without executing their experts plus phase-aware sensitivity and online budget control; Qwen3-30B-A3B on Jetson Orin Nano / Pixel 11, 2.45–4.15× decode over uniform 4-bit and −50–74 % decode energy. **G-MTP** (arXiv 2611.25813, submitted 2026-11-19, resurfaced by a DDG sweep) — a training-side MTP extension for the Gemma family: one shared drafting head with target-activation injection, zero-copy KV-cache cross-attention that bypasses the drafter's prefill, and a clustered vocabulary projection; up to 3.1× server-side and 2.2× on-device | Both are architecture/training-side, not engine levers for a fixed shipped model. 2612.31103 is the under-VRAM/offloading family (storage-I/O-bound expert offload — items 191/192/204/211) on a device class MAD is not (MAD is VRAM-resident: all 17.4 GB of routed experts within the ≈22 GiB budget at 131072, `research/00`), and its runtime token/layer bit allocation is the decision-time-controller class S3 closed by the oracle-headroom measurement (item 10); re-quantizing the experts would hit item 186's protected UD-IQ4_XS rule. G-MTP's premise — a drafter whose prefill needs bypassing — is the separate-drafter shape Spec-MK priced against MAD's single fused round (item 212); MAD's in-file MTP block at depth 2 is the measured config (M1, item 1) and there is no drafter prefill to bypass; the clustered vocab projection is a model-side change | **architecture/training-side; both join the reference lists**; no code |
| 218 | **This pass's batch, sweeps and nulls**: batch — #28356 (body read: `--reasoning-budget 0` still emits 382 reasoning tokens on Qwen 3.8 because the FORCING state consumes the newline after the opening thinking tag as if it were the closing tag — the common/template server surface on a different model; MAD's template crate is its own and was just re-validated on the UNDEFINED `reasoning_effort` semantics, commit `a9870cc`), #35456 (server keep-alive timeout closes idle connections, breaking pooled HTTP clients — server surface), #35362 (CUDA RoPE + SET_ROWS fusion preserved through cache views/reshapes — the CUDA fusion family), #34494 (Vulkan multi_add fusion without RTE fp16 support — the Vulkan surface and the fusion family MAD already carries), #34291 (MMVQ with emulated integer dot product on GCN — the GCN surface), #30077/#33149 (CUDA q4_0/q5_0 V-dequant on Blackwell and UE4M3/F8_E4M3→fp32 decode — CUDA), #35461 (Metal zero-dst-row for a skipped mul_mv_id slot), #30185 (Adreno one program per kernel), #35119 (Vulkan+zendnn build failure), #34321 (imatrix CUDA0 size inconsistency), #35459 (CUDA multi-GPU peer-access hangs on Windows), #35440 (server DNS-rebinding check — security hardening), #34961 (Apple moe-cache double-counting speculative pages), #33646 (CI nightly rocm gfx900/906/90c), #31968 (SYCL FP16 FA tile tuning), #35457 (standalone chat_template.jinja support), #35431 (CUDA dp4a mma layout — priced at item 213), plus the hardening/conversion tail (#35335, #23683, #34504, #35237, #35354, #35449/#35450) | Nothing in the batch touches the decode round or MAD's Vulkan surface; the CUDA/Metal/SYCL/GCN/OpenCL-Adreno and server/tool bands all re-price once more | **swept**; no code |
| 219 | **This pass's nulls and standing items** (continued): the arXiv API returned **0 bytes an eighth time** (the flakiness note of items 185/190/196/201/206/210/214 stands; the direct `cs.DC/recent` listing worked again and yielded item 217's first paper, so the listing stays the known fallback); the HF daily papers' 50 entries carry one irrelevant hit (WorldMirror 3, 3D reconstruction); **DSpine2 still has no GGUF** (the same three models — tencent original, netprojects MLX, wallawalla47 NVFP4-Infernix — item 158's conversion-first note stands); the `qwen4exp` search top is still **urakozz at 12-21 06:16** (item 111); every standing repo unchanged (Strata top `7c98495` 12-21 16:24 — item 202's re-base stands; stew675 12-20 21:53 — item 94; sinference #62 of 12-19; rdna3-qwen4-opt 12-07 — item 42; cennac/Strata-rdna3 12-20; Sikianri 12-06; scoria 12-15 — item 211); the DDG sweeps: the DrBoria gist and Sikianri again (both carried, items 205/213), pulse.ecneproject's dual-RX-7900-XTX case (127.5 plain / 176 MTP-code tok/s on two cards at UD-Q6_K_XL — multi-card, priced below MAD's single-card 310–340 band), the localmodel.run "can I run" gap page and vramladder (the under-VRAM band), and MAD-Engine itself re-surfacing in the search results | The pass's standing change is nil beyond the item 215/216 cross-checks | **swept** |

Net effect of the thirty-seventh pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline is the **OpenCL qwen4exp pair**: two new PRs for the
same architecture MAD serves, and both price families MAD already closes with its own designs —
the sparse-attention-hint fix is a backend-implements-sparsity-late bug class next to MAD's
indexer-driven sparse attention as the shipped design, and the narrow-batch GEMM/GEMV routing
re-prices the LPR/VLPR/COLZ skeleton and C5's measured 2–4-row verify shape on a different
instruction surface. The RDNA3 Vulkan coopmat zero-sign bug (#34760) cross-checks as **absent by
construction**: MAD's attention never forms a masked P×V product (explicit NONE guards), its
accumulators are f32 behind same-bits parity gates. The two papers land architecture/training-side.
**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route
stayed up, the engine never ran with a model.

Sources: llama.cpp issues/PRs #28356 (body) / #35463 (full body) / #35464 (full body) / #34760
(body) / #35431 / #25592 / #35362 / #30185 / #23683 / #35445 / #35457 / #30077 / #34494 / #34291 /
#35237 / #35461 / #35020 / #35459 / #35455 / #34482 / #34321 / #33149 / #35456 / #35452 / #35421 /
#31509 / #34961 / #35454 / #35453 / #35451 / #35450 / #32758 / #28777 / #35430 / #33375 / #35031 /
#33646 / #31968 / #35449 / #35432 / #33475 / #35448 / #35354 / #34504 / #21452 / #35439 / #34105 /
#35377 / #33856 / #35384 / #33394 / #35447 / #32486 / #35443 / #35446 / #12557 / #30715 / #35440
(list API + the full bodies); Niko1221/Strata commit API; stew675/llama.cpp commit API;
sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit list; cennac/Strata-rdna3
commit API; Sikianri/qwen4-35b-a3b-rdna3 commit API; thiefyzheng/scoria commit API; GitHub repo
search `qwen4exp` by push date; HF model search (`DSpine2`); arXiv API (0 bytes) + the direct
`arxiv.org/list/cs.DC/recent` listing + the 2612.31103 and 2611.25813 abstract pages; HF daily
papers; DDG sweeps (the three queries above); `kernels/pf_attn_q8.comp` and `kernels/attn_dense.comp`
(the code cross-check for item 216) and `docs/IDEAS.md` items 1/10/11/153/158/162/186/191/202/205/
211/212/213 (the records cross-checks).

## Thirty-eighth pass, 2026-12-22 (window ≈22:25 UTC 12-21→00:25 UTC 12-22: the qwen4exp draft-mtp kpool crash pair prices the ggml-alloc leaf-input bug class against MAD's own no-ggml MTP path as absent by construction, the in-window batch and the standing sources transfer nothing — nothing shippable)

The window's sources: the llama.cpp issue and PR lists updated in-window (#35475, #35474, #35473,
#35472, #35471, #35470, #35469, #35468, #35467, #35466, #35465, #35463, #35445, #35431, #35332,
#35229, #35196, #35189, #35088, #34869, #34823, #34742, #34721, #34534, #34494, #34450, #34298,
#34291, #34187, #33992, #33640, #32764, #31484, #30860, #30185, #28356), the #35474 body (full
read) and the #30860 comment thread (all 8 comments, the last one landing in-window 00:22 UTC),
the #34187 comment tail (unchanged since 12-10), the standing commit/PR APIs (Niko1221/Strata,
stew675/llama.cpp, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3,
Sikianri/qwen4-35b-a3b-rdna3, thiefyzheng/scoria), the `qwen4exp` repo search by push date, the
HF `DSpine2` model search, the arXiv API (0 bytes — ninth consecutive flake), the HF daily-papers
API (50 entries) and the DDG sweeps (the specific queries returned no results; only the generic
llama.cpp band answered). Three items, numbered on from 219:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 220 | **The qwen4exp draft-mtp kpool crash pair** (#35474, new in-window 00:18 UTC, full body; #30860, updated in-window 00:22 UTC, all comments read; the qwen4exp architecture family MAD serves): **#35474** — with `--spec-type draft-mtp`, a request that follows one which generated 0–1 tokens aborts in `ggml_compute_forward_get_rows` (`GGML_ASSERT(i01 >= 0 && i01 < ne01)`); root cause: `llm_graph_input_kpool`'s `pool_mask` is a **leaf-only graph input** whose size grows with the pooled-block count (960→1088 rows between two requests) while `ggml_gallocr_needs_realloc()` only compares sizes for graph nodes and their sources — graph leafs are never checked, so the leaf keeps its old too-small region, the next `set_input` writes past it, the overflow lands on the adjacent `tokens`/`mtp_h_rows` inputs, and `get_rows` reads two F16 `-inf` mask values (`0xFC00FC00`) as a token id (`i01 = -67044352` vs `ne01 = 248320`); fix directions: extend the realloc check to `buft_get_alloc_size` vs `size_max` for every graph leaf, or make `can_reuse()` rebuild when the pool shapes differ. **#30860** — the startup half of the same input family: the MTP draft probe graph reads none of `k_idxs`/`new_pool_*`, the allocator gives them no buffer, `set_input` fills them anyway → `GGML_ASSERT(buffer)`; the thread carries the local 4-line `ggml_build_forward_expand` patch (several users running it since 11-08) and the still-draft #30592; the in-window comment confirms the patch and hands off to #35474 as the second, now-reachable crash | Cross-checked against MAD's tree this pass: MAD has **no ggml at all** (the `quant` crate only replicates ggml dequantisation bit-exact; no meta-backend, no graph instances, no leaf allocator, no shared input buffers) and its MTP draft is its own single fused round — `crates/engine/src/decode/mtp.rs` writes the draft cache cells through explicit `record`/`record_append` into its own cache (append-only, TODO Q3), with per-round buffers the recorder owns. The bug class needs both a shared graph whose leaf inputs grow across requests and an allocator that never checks leaf sizes — neither exists here, and MAD's verify-every-draft exactness rule plus the same-bits parity gates would catch any corrupted draft input anyway. The pair joins the ggml-hardening family (items 188/200) as the qwen4exp draft-mtp instance, next to the #35421 realloc/assert pair | **cross-checked as absent by construction**; no code |
| 221 | **The in-window batch**: #35475 (server: null draft-model deref with embd batch and draftless spec — the llama.cpp server surface), #35473 (`--min-checkpoint-tokens` — server), #35472 (SYCL `group_barrier` deprecation tidy), #35471/#35470 (OpenCL Adreno kernel-library path / A7x classification), #35469 (HIP/CUDA non-contiguous IM2COL src0), #35468 (HIP/CUDA global-memory argsort for rows wider than shared memory), #35467 (CUDA RMS_NORM→MUL→ADD→RMS_NORM→MUL fusion), #35466 (Muse grammar: reject misplaced control tokens), #35465 (docs links), #35088 (non-object tool-call arguments → Jinja HTTP 500), #34869 (MADV_POPULATE_READ TTFT — updated, already priced at item 205), #34823 (ggml-hrx MUL_MAT for F32/F16/BF16 — a new backend surface), #34742 (ggml-hip: SSD for Mamba-2 prefill on RDNA3/3.5/4 — the storage-offload family), #34721 (Vulkan: more rows for q8_0 dequant mat-vec on GCN when n>1 — the GCN surface, priced like #34261 at item 191 against MAD's LPR/VLPR/COLZ skeleton), #34534 (HIP packed-table IQ4/MXFP4 dequant), #34298/#32764 (webgpu: all compatible adapters as separate devices), #33992 (HIP kv_rows flash attention on RDNA3/4 — updated), #33640 (OpenCL MoE q4_1/q5_* dp4a bin kernels), #31484 (OpenCL: cache flash-attention programs on disk), #30185 (Adreno one program per kernel), #35196/#34450 (quantize: manual tensor-type override counters / `--tensor-type` skipping the type query), #35229 (config path split `~/.config/llama` vs `~/.llama`), plus the in-window updates of the already-priced #35463/#35431/#35189/#34494/#34291 (items 215/213/218), #34187 (the fusion FR — item 197, comments unchanged since 12-10) and #28356 (the reasoning-budget FORCING bug — item 218) | Nothing in the batch touches the decode round or MAD's Vulkan surface; the CUDA/HIP/SYCL/OpenCL-Adreno/webgpu and server/template/tool bands all re-price once more; the two Vulkan entries (#34721, #34494) are GCN/multi_add surfaces MAD does not carry, and MAD's narrow-batch shape is C5's measured 2–4-row window | **swept**; no code |
| 222 | **This pass's nulls and standing items**: the arXiv API returned **0 bytes a ninth time** (the flakiness note of items 185/190/196/201/206/210/214/219 stands; the direct `cs.DC/recent` listing was not needed this short window and stays the known fallback); the HF daily papers' 50 entries carry no relevant hit (the benchmark/harness/agentic band dominates); **DSpine2 still has no GGUF** (the same three models — tencent original, netprojects MLX, wallawalla47 NVFP4-Infernix — item 158's conversion-first note stands); the `qwen4exp` search top is still **urakozz at 12-21 06:16** (item 111); every standing repo unchanged (Strata top `7c98495` 12-21 16:24 — item 202's re-base stands; stew675 12-20 21:53 — item 94; sinference #62 of 12-19; rdna3-qwen4-opt 12-07 — item 42; cennac/Strata-rdna3 12-20; Sikianri 12-06; scoria 12-15 — item 211); the DDG sweeps returned nothing new — the specific queries (Qwen4-35B-A3B + 7900 XTX, MAD-Engine, RDNA3 MTP optimization) found no results and only the generic llama.cpp band answered | The pass's standing change is nil beyond the item 220 cross-check | **swept** |

Net effect of the thirty-eighth pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline is the **qwen4exp draft-mtp kpool crash pair**: a new
root-caused report (#35474) on top of the standing startup abort (#30860), both in llama.cpp's
ggml meta-backend for the architecture family MAD serves — a leaf-only graph input that grows
without a realloc check. MAD is immune by construction (no ggml, own recorder, append-only MTP
cache cells, verify-every-draft exactness), so the pair joins the ggml-hardening family as a
cross-check, not a lever. The batch and the standing sources all re-price as before. **The 600
goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and
the plan stands unchanged (**R3 tree → S5(c)**, the draft in `patches/draft-tree-r3.md`). No GPU
touched, the serving route stayed up, the engine never ran with a model.

Sources: llama.cpp issues/PRs #35474 (full body) / #30860 (body + all 8 comments, the last landing
in-window) / #34187 (comment tail) / #35475 / #35473 / #35472 / #35471 / #35470 / #35469 / #35468 /
#35467 / #35466 / #35465 / #35463 / #35445 / #35431 / #35332 / #35229 / #35196 / #35189 / #35088 /
#34869 / #34823 / #34742 / #34721 / #34534 / #34494 / #34450 / #34298 / #34291 / #33992 / #33640 /
#32764 / #31484 / #30185 / #28356 (list API + the full bodies); Niko1221/Strata commit API;
stew675/llama.cpp commit API; sasasin/sinference commit API; Theblackcat98/rdna3-qwen4-opt commit
list; cennac/Strata-rdna3 commit API; Sikianri/qwen4-35b-a3b-rdna3 commit API;
thiefyzheng/scoria commit API; GitHub repo search `qwen4exp` by push date; HF model search
(`DSpine2`); arXiv API (0 bytes); HF daily papers; DDG sweeps (the three queries above);
`crates/engine/src/decode/mtp.rs` (the `record_append` MTP-cell cross-check for item 220) and
`docs/IDEAS.md` items 11/94/111/158/162/186/188/191/197/200/202/205/211/215/218 (the records
cross-checks).

## Thirty-ninth pass, 2026-12-22 (window ≈00:25→01:25 UTC 12-22: the llama.cpp mid-draft stop-cache PR (#32771) prices the stop-boundary family against MAD's own session model — EOG is already cut by the verdict, but a stop-string/disconnect inside an accepted group still books the group's tail into the session; the fix touches engine-core commit semantics, so it lands as a patch design, not tree code)

The window's sources: the llama.cpp issue/PR list updated in-window (#35477, #35476, #35475,
#35471, #35441, #35439, #35252, #34519, #34465, #33640, #32772, #32771, #32769, #32768, #32743,
#32739, #32737, #32736, #32732, #32710, #32709, #31485, #31484, #30004, #24348, #24345, #23854,
#14635), the #34519/#32771/#35441/#35439/#35477/#32772/#35476 bodies (full or lead read), the
standing commit APIs (Niko1221/Strata, thiefyzheng/scoria), the `qwen4exp` repo search, the HF
`DSpine2` search, the arXiv API (0 bytes — tenth consecutive flake; the direct `cs.DC` listing
returned 0 entries this time too), the HF daily papers (50 entries) and the DDG sweeps (the three
queries: two returned nothing, one re-surfaced the standing band). Three items, numbered on from
222:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 223 | **The mid-draft stop-cache parity PR** (#32771, updated in-window 01:04 UTC, body read; the spec-decode/server family on exactly MAD's shape — a hybrid Qwen3.5-4B with built-in MTP is the reporter's own second test): when several draft tokens are accepted at once and a stop condition fires partway through the group, llama.cpp's slot cache keeps the whole group — the next request on the slot starts from tokens the user never saw, and on hybrid/recurrent models it can force reprocessing of a large part of the prompt (#28049 cited). The PR trims the cache once per round after the stop check, restoring cache parity between speculative and draftless requests. **Cross-checked against MAD's tree this pass** (`spec/machine/round.rs`, `spec/machine/solo.rs`, `spec/machine.rs`, `spec/accept.rs`, `spec/session.rs`, `api/chat/sink.rs`, `engine_worker/run.rs`): (1) **EOG is already cut** — `verdict()`/`tree_verdict()` stop `taken` at the first EOG token, so the EOG half of the PR class is absent; (2) **a stop-string or client disconnect inside an accepted group is not** — `self.seq.extend(&taken)` runs before `on_tokens`, the sink's stop sets `cancelled` and ends the loop, but `finish()` books `sess.seq = self.seq.clone()` gated only on `!cut` (`cut` is the prefill-side external cancel), so the group's tail — up to the draft depth tokens the user never saw — lands in the session; (3) the damage is **bounded, not corrupting**, because MAD's session is one live sequence plus checkpoints (`ckpt_every` prompt / `ckpt_gen` generated tokens) and a request resumes from `seq`'s end only when its prompt contains all of it — a re-rendered assistant turn is trimmed, so the extra tokens drop out of the common prefix and the request falls back to the latest checkpoint. Two real costs remain: the stats count the group's tail as generated (over-count ≤ depth per stopped request), and the MTP cache was kept in step with the whole group (`sess.spec`), so a commit-side trim must stay consistent with the checkpoint/MTP rollback machinery. The fix changes engine-core commit semantics (the `on_tokens` contract, `finish()`'s booking, or a server-side trim command) and needs the parity gates run before it ships | **real but bounded**; the fix is not safe to write blind — design + code sketch in `patches/mid-draft-stop-trim.md`, gate list there (`spec_equals_plain`, stop-string parity with and without speculation, long-context quality); no tree code |
| 224 | **The Vulkan scalar flash-attention head-256 register spill** (#34519, updated in-window 00:25 UTC, body read): llama.cpp's generic scalar FA path at head size 256 switches to `block_rows` 16 above 1k KV and spills on GCN iGPUs (Vega 7, wave64: 252 VGPRs + 736 B scratch vs 125 VGPRs clean at the cap of 8; a 4096-token prefill's attention 140 s → 18.8 s with the Qualcomm-style cap); the reporter offers iGPU-side tuning patches behind env vars | The mechanism is prefill-side and backend-side at once: MAD's attention is its own hand-written Vulkan kernel family (`pf_attn_q8.comp` et al.) compiled for gfx1100 wave32, never llama.cpp's scalar FA, and prefill is not the 600 bottleneck — the decode round is (item 162's ≈4.7 committed tokens in the 7.8 ms round). The register-spill-on-wide-tile shape is a known GCN pattern MAD's kernel tuning already prices (the `attn_topk_wide` family's tile choices); nothing here transfers to the decode round | **recorded as evidence**; no code |
| 225 | **The in-window batch and this pass's nulls**: #35441/#35439 (OpenCL Q4_0/Q8_0 view readback + MUL_MAT dispatch — the Adreno/TTS view family, items 215/218's band), #35477 (Rusticl argsort pointer casts — Adreno), #35475/#35471/#31485/#31484/#33640/#34465/#35252 (server/OpenCL items already priced or updated in-window), #32772 (the KV-buffer/logical-context decoupling FR — MAD's tiered K/V cache already decouples the ring from the addressable context above 131072, item 11's T2/T5 family), #35476 (Muse Glimmer + draft-dflash2 CUDA illegal access — the eval-bug band, different model and backend), #32768/#32769/#32743/#32739/#32737/#32736/#32732/#32710/#32709/#30004/#24348/#24345/#23854/#14635 (the tail: webgpu/GTT/inkling2/quantize/feature bands, nothing on the decode round). Standing sources: Strata unchanged (top `7c98495` 12-21 16:24 — item 202's re-base stands), scoria unchanged (12-15 — item 211), `qwen4exp` search still urakozz-topped at 12-21 06:16 (item 111), DSpine2 still GGUF-less (item 158), arXiv 0 bytes ×10 and the direct `cs.DC` listing 0 entries this time (both fallback shapes flaked), HF daily papers' 50 entries no relevant hit, DDG re-surfaced only the standing band (rdna3-qwen4-opt item 42, the #33945 launch-overhead band, the under-VRAM DGX-Spark/RTX-3060 band below MAD's numbers) | Nothing in the batch touches the decode round or MAD's Vulkan surface | **swept**; no code |

Net effect of the thirty-ninth pass: one design-content item — **#32771's mid-draft stop-cache
parity class**, cross-checked as half-present in MAD (EOG cut by the verdict, stop-string/
disconnect tail booked into the session, bounded by the checkpoint fallback) — and it lands as a
patch design (`patches/mid-draft-stop-trim.md`), not tree code, because the fix changes engine-core
commit semantics and owes the parity gates a run. **The 600 goal's arithmetic stands as item 162
priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree →
S5(c)**, the draft in `patches/draft-tree-r3.md`). No GPU touched, the serving route stayed up, the
engine never ran with a model.

Sources: llama.cpp issues/PRs #32771 (body) / #34519 (body) / #35441 (body) / #35439 (body) /
#35477 (body) / #32772 (body) / #35476 (body) / #35475 / #35471 / #31485 / #31484 / #33640 /
#34465 / #35252 / #32769 / #32768 / #32743 / #32739 / #32737 / #32736 / #32732 / #32710 / #32709 /
#30004 / #24348 / #24345 / #23854 / #14635 (list API + the full bodies); Niko1221/Strata commit
API; thiefyzheng/scoria commit API; GitHub repo search `qwen4exp` by push date; HF model search
(`DSpine2`); arXiv API (0 bytes) + the direct `cs.DC` listing (0 entries); HF daily papers; DDG
sweeps (the three queries above); `crates/engine/src/spec/machine/round.rs` /
`spec/machine/solo.rs` / `spec/machine.rs` / `spec/accept.rs` / `spec/session.rs`,
`crates/server/src/api/chat/sink.rs`, `crates/server/src/engine_worker/run.rs` (the item-223
cross-check) and `docs/IDEAS.md` items 11/42/96/111/158/162/202/211/215/218 (the records
cross-checks).

## Fortieth pass, 2026-12-22 (window ≈01:25→02:25 UTC 12-22: two new standing sources land on exactly MAD's card and below it — the strata-gfx1100 fork (prefill-only, decode in spread) and the Avalon llama.cpp fork (RAM-experts, 151 t/s on a 7900 XT) — both price closed families, the in-window llama.cpp batch is the OpenCL/SYCL/Metal/CUDA bands, nothing shippable)

The window's sources: the llama.cpp issue/PR list updated in-window (#35480, #35479, #35478,
#35477, #35476, #35475, #35471, #35441, #35439, #35437, #35435, #35392, #35355, #35196, #35175,
#35030, #34949, #33640, #32772, #32771, #32769, #32768, #32743, #32739, #32737, #32736, #32732,
#32710, #32709, #31485, #30646, #30004, #28446, #24348, #24345, #23854), the #35030/#35355/#35479/
#35480/#30646/#35392 bodies (full or lead read), the standing commit APIs (Niko1221/Strata,
thiefyzheng/scoria, sasasin/sinference, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3,
Theblackcat98/rdna3-qwen4-opt), the `qwen4exp` repo search, two DDG re-surfaced repos checked
directly (carrotciallo/strata-gfx1100, freriadoc/Avalon — incl. the fork's own bench page), the HF
`DSpine2` search, the arXiv API (0 bytes — eleventh consecutive flake) with the direct `cs.DC`
listing as fallback (worked this time, ~50 titles), the HF daily papers (50 entries) and the DDG
sweeps (three queries). Three items, numbered on from 225:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 226 | **Two new standing sources, both re-surfaced by the DDG sweeps and checked direct**: **carrotciallo/strata-gfx1100** (Strata fork, pushed 12-20 18:24 UTC, 1 star) — "Strata tuned for the RX 7900 XT (gfx1100, RDNA3): Qwen4-35B-A3B on HIP with faster prefill (PP890 fused MoE, #8433 GEMM kernels), 512K context"; their own bench page (docs/bench-results/2026-12-18-gfx1100-qwen4) says prefill +30–114 % from 1K to 32K (2926→5621 tok/s across lengths, PP890 +48 % at 4K) and **"decode stays the same"** — measured decode 206–281 tok/s with the drafter, "single runs move between 147 and 313 tok/s with the drafter's acceptance". **freriadoc/Avalon** (llama.cpp fork, pushed 12-21 11:34 UTC, 665 stars) — "Fast llama.cpp fork for MoE models on one consumer GPU, **experts in RAM**: Qwen4-35B-A3B 151 tok/s on an RX 7900 XT, 120 tok/s on a 12 GB RTX 4070"; recent commits are CUDA/server surface (MOE4 + prefill-ring CPU share default on NVIDIA, disk prompt cache) | Both land in closed families on exactly MAD's hardware class. strata-gfx1100 is the prefill-only tuning band: prefill is not the 600 bottleneck (item 162's ≈4.7 committed tokens in the 7.8 ms decode round), its PP890 fused-MoE/GEMM prefill work is the WMMA-prefill family MAD already ships (B1/F6/B3, research/09–10), and its decode band (147–313 tok/s on a 7900 XT, acceptance-bound) prices **below** MAD's 310–340 XTX band — a re-price of the Strata-on-this-card family (items 202/215), joining cennac/Strata-rdna3 on the standing list. Avalon is the host-RAM expert-offload family (items 191/192/204/211): 151 tok/s on the same card class MAD serves VRAM-resident at 310–340 — the under-VRAM trade MAD deliberately does not make (all 17.4 GB of routed experts fit the ≈22 GiB budget at 131072, research/00), and its latest work is CUDA/NVIDIA-side | **both join the standing-repo list as closed-family re-prices**; no code |
| 227 | **The in-window llama.cpp batch**: #35030 (OpenCL CPY f32→q8_0/q4_0 for the KV-cache shift + 32-bit row-index math in kernel_fwht — 23.9→1.16 ms on Adreno 740; the OpenCL KV-shift surface), #35355 (SYCL FA mask scan: the shared mask's sequence index was not wrapped, sequences after the first read past the mask — wrong-result bug on Intel Arc), #35480 (Metal: guard row bounds in kernel_mul_mv_t_t_4_impl for odd ne01 — one row past src0), #35479 (Windows/CUDA: ungraceful llama-server exit leaves VRAM claimed, next run OOMs on a GTX 1650), #30646 (Adreno: trans-weight GEMM threshold 512→128 for narrow q4_0 weights — K/V projections and gate/projection shapes, the l4_lm fallback was 5–11 GFLOPS vs 300–500; pp +275–674 % on gemma-4/3/granite, tg unchanged), #35392 (Windows/Snapdragon packaging scripts), #35175/#34949 (CUDA fused RMSNorm→q8_1 "too many resources" on Pascal sm_61), plus the in-window updates of the already-priced band: #35441/#35439/#35437/#35435 (the OpenCL view pair — **now closed/merged**, item 215's pricing stands), #35477/#35475/#35471/#31485/#30646-adjacent #28446 (QK-norm+RoPE OpenCL fusion, updated), #35196 (quantize counters), #33640 (OpenCL MoE dp4a bins — merged), #32772/#32771 (items 223/225), #32769/#32768/#32743/#32739/#32737/#32736/#32732/#32710/#32709/#30004/#24348/#24345/#23854 (the standing tail) | Nothing touches the decode round or MAD's Vulkan surface. #30646 re-prices the Adreno narrow-batch family one more time (item 215's #35464 pricing: MAD's own answer is the LPR/VLPR/COLZ skeleton and C5's 2–4-row verify shape); #35030's KV-shift CPY is a quantized-K-shift bug class of the OpenCL backend — MAD's tiered K/V cache has its own ring shift path and never shifts a q8_0 KV block through a generic CPY; the SYCL/Metal/CUDA entries are other backends' correctness bands | **swept**; no code |
| 228 | **This pass's nulls and standing items**: the arXiv API returned **0 bytes an eleventh time**; the direct `cs.DC/recent` listing **worked** (recovering from the 39th pass's 0-entry flake — both shapes flake independently, keep both as fallbacks) and its ~50 titles are the scheduler/distributed/MoE-systems band: the near-hits are 2612.31105 (Padding-Aware Adaptive Speculative Decoding — the adaptive-draft controller family, priced against MAD's own spec-adaptive and S3's closed decision-time-controller class, item 10), 2612.31103 (already item 217), 2612.28716 (TwinCore, memory-constrained MoE — the under-VRAM family), 2612.29939 (KV-restoration stalls — server serving family); the HF daily papers' 50 entries carry no relevant hit; **DSpine2 still has no GGUF** (the same three models, item 158); the `qwen4exp` search top is still **urakozz at 12-21 06:16** (item 111); every standing repo unchanged (Strata top `7c98495` 12-21 16:24 — item 202; scoria `e2fc39b` 12-15 — item 211; sinference #62 of 12-19; cennac/Strata-rdna3 `fa4a381` 12-20; Sikianri 12-06 — item 42; Theblackcat98 12-07); the DDG sweeps re-surfaced only the standing band (the DrBoria 376 t/s gist — item 205, the kuruinference/fitgpu aggregation pages, the AMD day-0 blog, MAD-Engine itself, the nokeepai Strata q4_lite discussion) plus item 226's two repos | The pass's standing change is the two item-226 repos | **swept** |

Net effect of the fortieth pass: no new shippable lever — nothing in the window is safe to write
into the engine. The window's headline is the two new standing sources: a Strata fork tuned for
exactly MAD's card whose **prefill-only** gains leave decode in its run-to-run spread below MAD's
band, and an active llama.cpp fork doing the host-RAM expert offload MAD deliberately does not
make. The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in `patches/draft-tree-r3.md`).
No GPU touched, the serving route stayed up, the engine never ran with a model.

Sources: llama.cpp issues/PRs #35030 (full body) / #35355 (full body) / #35479 (body) / #35480
(body) / #30646 (body) / #35392 (body) / #35480 / #35478 / #35477 / #35476 / #35475 / #35471 /
#35441 / #35439 / #35437 / #35435 / #35196 / #35175 / #35030 / #34949 / #33640 / #32772 / #32771 /
#32769 / #32768 / #35392 / #32743 / #32739 / #32737 / #32736 / #32732 / #32710 / #32709 / #31485 /
#30004 / #28446 / #24348 / #24345 / #23854 (list API + the full bodies); Niko1221/Strata commit
API; thiefyzheng/scoria commit API; sasasin/sinference commit API; cennac/Strata-rdna3 commit API;
Sikianri/qwen4-35b-a3b-rdna3 commit API; Theblackcat98/rdna3-qwen4-opt commit API; GitHub repo
search `qwen4exp` by push date; carrotciallo/strata-gfx1100 repo + commits + its
`docs/bench-results/2026-12-18-gfx1100-qwen4` page (the decode-unchanged quote); freriadoc/Avalon
repo + commits; HF model search (`DSpine2`); arXiv API (0 bytes) + the direct `cs.DC/recent`
listing (~50 titles); HF daily papers; DDG sweeps (the three queries above); `docs/IDEAS.md` items
10/42/111/158/162/191/202/205/211/215/217/223/225 (the records cross-checks).

## Forty-first pass, 2026-12-22 (window ≈02:25→03:25 UTC 12-22: stew675/llama-cpp-rdna-boosts — the most active RDNA patch series on exactly MAD's card class, pushed in-window, joins the standing list; the qwen4exp CUDA IMA thread (#33871) deepens into a drafter-triggered FA-kernel fault on the target's SWA layers and re-prices the crash family MAD's own AR4 wedge already lives beside; Spec-MK prices the persistent-megakernel family against MAD's single fused round — nothing shippable)

The window's sources: the llama.cpp issue/PR list updated in-window (40 items incl. #34298,
#35484, #35474, #35470, #35384, #34165, #35483, #33871, #33780, #35481, #35270, #35477, #35471,
plus the in-window updates of the already-priced #35437/#35441/#35435/#35439 pair closures,
#35480, #35355, #35392, #31485, #28446, #30646, #35030, #35479, #35478, #34949, #35196, #35175,
#35475, #32771, #35476, #23854, #24345, #24348, #30004, #32709, #32710, #32732), the
#35484/#35384/#33871 (all 11 comments)/#35474 (new root-cause comment)/#35270/#34298 bodies, the
standing commit APIs (all unchanged: Strata `7c98495` 12-21 16:24, scoria `e2fc39b` 12-15,
sinference #62 12-19, cennac/Strata-rdna3 `fa4a381` 12-20, Sikianri 12-06, Theblackcat98 12-07,
carrotciallo/strata-gfx1100 12-20 18:23, freriadoc/Avalon 12-21 10:03), the `qwen4exp` repo search
(still urakozz-topped at 12-21 06:16), the HF `DSpine2` search (still GGUF-less — the same three
models), the arXiv API (0 bytes — twelfth consecutive flake) with the direct `cs.DC/recent` listing
as fallback (worked, 50 titles), the HF daily papers (50 entries) and the DDG sweeps (three
queries, one of which re-surfaced the new standing source). Three items, numbered on from 228:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 229 | **stew675/llama-cpp-rdna-boosts** (625 stars, pushed in-window 12-22 01:26 UTC, README read; re-surfaced by the gfx1100 DDG sweep) — a 21-block RDNA patch series (20 official + a temporary 0300) re-cut weekly onto a pinned llama.cpp base for gfx1100/gfx1150/gfx1151/gfx1200/gfx1201: RDNA-tuned flash attention, quantized prefill GEMM (MMB), k-quant decode, chunked gated-delta-net prefill, the MoE host tier, compute-buffer / CUDA-graph replay work, MTP draft depth, server prompt admission, **qwen4exp implementation**, streamed KV, APU expert store, host-expert pool — under an explicit numerics-assurance mantra ("correctness always has priority over performance"; lossy high-speed arms never default-on, bit-exact MMB reproduction on RDNA4 pinned mode). Current in-flight work (`wip/kv-window-parity`, three commits in-window): graph-capture declined → stage overlap lost on the kv-stream, with a 240K frozen-sidecar A/B | A llama.cpp/HIP patch series, not MAD's Vulkan surface — but the most active RDNA source on exactly MAD's card class and model family, so it joins the **standing list** (next passes diff its commits). Every family it touches is already priced on MAD's side: MTP draft depth = MAD's own single fused MTP round (items 1/162); chunked GDN prefill + WMMA FA + fused MoE prefill = the WMMA-prefill family MAD ships (B1/F6/B3, research/09–10, item 226's strata-gfx1100 pricing); host-expert pool / APU expert store = the under-VRAM/offload trade MAD deliberately does not make (items 191/192/204/211/226); the numerics-assurance discipline is MAD's own rule set (parity gates, KL gate, same-bits). Its `wip/kv-window-parity` graph-capture/stage-overlap bug is the same *shape* as MAD's just-closed AR4 wedge (long cumulative GPU work, submission-boundary dependent) on a different driver — evidence the class is real, nothing to port | **joins the standing-repo list**; no code |
| 230 | **The qwen4exp CUDA IMA thread deepens** (#33871, updated in-window 02:48, all 11 comments read): CUDA illegal memory access on ~20K prefill with Qwen4-35B-A3B (`qwen4exp`) and `-fa on`, crash point pinned at 18,445 tokens, ~50 % failure rate; skemp117's 12-20→12-22 comments narrow it twice — the **drafter is the trigger** (off = stable) but the faulting node is the **target model's** `FLASH_ATTN_EXT` on the MMA f16 kernel (head 128, verify batch of 4–8 query tokens) in the sliding-window layers, on two NVIDIA generations; levoniust shows it is not Windows/WDDM-only (Linux RTX 3090 ×2, `-ub 128` crashes, `-ub 1024` clean — a race keyed on ubatch size); carlonox shows accumulation across requests on a 10 GB card. The 18.4K crash point is a coincidence of scale, not a shared mechanism | Cross-checked against MAD: no ggml, no CUDA, no llama.cpp — MAD's verify attention is its own hand-written Vulkan kernel family with the verify-every-draft exactness rule and the parity gates (items 223/225's pricing), and MAD's own long-prompt wedge class (AR4, closed 2026-12-22, `Recorder::set_flush_every` fix) was a radv mid-command-buffer stall under sustained WMMA load — submission-boundary-dependent like this race, but a different backend, driver and failure mode, already fixed and gated (KL 16/16, worst 4.4e-6). Nothing here transfers to the decode round or to MAD's surface; the thread's value is as a re-price of the **qwen4exp crash family** (with #35474's new root-cause comment: `ggml_gallocr_needs_realloc` ignores graph leafs, fix in PR #33921 — the 38th pass's item already priced this class as absent by construction in MAD's no-ggml MTP path, and the comment confirms the root cause) | **recorded as evidence**; no code |
| 231 | **The in-window batch, the papers and this pass's nulls**: #35484 (kv-cache `layer_reuse_cb` elimination — internal cleanup), #35384 (CUDA `--kv-offload-dir` K/V in pinned memory read in place by the GPU — the under-VRAM/sparse-indexer family, items 191/192/204), #34165 (Metal unified-memory blit for MoE offload — same family), #35270 (attention-mask fill optimization in `llm_graph_input_attn_no_cache` — CPU-side graph band, fixes #34378), #34298 (webgpu multi-adapter enumeration, closes #32764 — the standing webgpu item), #35483/#33780/#35478/#35481 (convert/jinja/packaging bands), #35470/#35471/#35477/#31485/#28446/#30646/#35030 (the Adreno/OpenCL tail, updates of items 215/225/227's priced bands), #35479/#35478/#34949/#35196/#35175/#35475/#32771/#35476/#23854/#24345/#24348/#30004/#32709/#32710/#32732 (the standing tail). arXiv API **0 bytes a twelfth time**; the direct `cs.DC/recent` listing worked (50 titles): the near-hits are **Spec-MK (2612.30452)** — draft+verify+KV-correction fused into one persistent MegaKernel on a B200, 1.24–1.55× over SGLang/vLLM — priced against MAD as absent-by-shape: MAD's MTP is already a single fused round in one submission (the shape Spec-MK buys on a multi-launch stack), and grid-wide persistent kernels are forbidden by MAD's rules with the ceiling measured (item 13/P); Padding-Aware Adaptive Speculative Decoding (item 228's pricing stands), TwinCore (item 226's family), the rest scheduler/server/MoE-systems band. HF daily papers (50 entries): no relevant hit. `qwen4exp` search unchanged; DSpine2 GGUF-less; every standing repo unchanged; the DDG sweeps re-surfaced only the standing band (the JetBrains Junie expert-caching 167 t/s on a 12 GB RTX 4070 SUPER — under-VRAM family, hon6-qwen4-inference — Strix Halo/gfx1151 ROCm, different silicon) | Nothing in the batch touches the decode round or MAD's Vulkan surface | **swept** |

Net effect of the forty-first pass: no new shippable lever — nothing in the window is safe to
write into the engine. The window's headline is the new standing source (**stew675/
llama-cpp-rdna-boosts**, item 229): the most active RDNA patch series on exactly MAD's card class
and model family, every block in a family MAD already ships or deliberately declines, but worth a
standing diff each pass — and its in-flight kv-window-parity bug is a third independent sighting
of the submission-boundary-sensitive long-GPU-work class (next to AR4's radv wedge and #33871's
CUDA race). The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the
7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in
`patches/draft-tree-r3.md`). No GPU touched, the serving route stayed up, the engine never ran
with a model.

Sources: llama.cpp issues/PRs #33871 (all 11 comments) / #35474 (new root-cause comment) / #35484
(body) / #35384 (body) / #35270 (body) / #34298 (body) / #35470 / #35471 / #35477 / #35483 /
#33780 / #35481 / #34165 / #35478 / #35480 / #35355 / #35392 / #31485 / #28446 / #30646 / #35030 /
#35479 / #34949 / #35196 / #35175 / #35475 / #32771 / #35476 / #23854 / #24345 / #24348 / #30004 /
#32709 / #32710 / #32732 (list API + the full bodies); stew675/llama-cpp-rdna-boosts repo +
commits + README; Niko1221/Strata, thiefyzheng/scoria, sasasin/sinference, cennac/Strata-rdna3,
Sikianri/qwen4-35b-a3b-rdna3, Theblackcat98/rdna3-qwen4-opt, carrotciallo/strata-gfx1100,
freriadoc/Avalon commit APIs; GitHub repo search `qwen4exp` by push date; HF model search
(`DSpine2`); arXiv API (0 bytes) + the direct `cs.DC/recent` listing (50 titles); arXiv 2612.30452
abstract; HF daily papers; DDG sweeps (the three queries above); `docs/IDEAS.md` items
13/162/191/204/211/215/223/225/226/227/228 (the records cross-checks) and the AR4 close
(`docs/PROGRESS.md`, commit e2ac6e5).

## Code-and-docs review, 2026-12-22 (no web pass, no GPU, no code changed)

A direct read of the engine hot paths (`decode/window.rs`, `decode/window35.rs`,
`matvec.rs`, `moe.rs`, `hc.rs`, `spec/{machine,depth,adaptive,stats}.rs`,
`gpu/{exec,record}.rs`), the frozen baseline (`bench/PROTOCOL.md`, B7,
`bench/results/acceptance-*-20261222-*`), and the closed-box records
(`patches/draft-tree-r3.md`, `patches/gdn-fusion-strata-0007.md`,
`patches/qsa-shortprefix-bypass.md`) against the 600 tok/s target. HEAD
`9f98fce`; no engine code, GPU test, build or push was made in this review.
The pre-existing dirty worktree (images, `tools/run-qwen4-*.sh`, untracked
`bench/results/*`, `configs/tool-routing/test-results.json`) is untouched.

| # | Finding (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 232 | **600 is a committed-tokens problem, not a kernel-tuning problem, and the standing plan is stale.** The arithmetic of item 162 stands: 600 tok/s is 1.67 ms/token; the round is 7.79 ms carrying 2.48 committed tokens, so 600 needs ≈4.7 committed tokens in the same round (or a ~2× cheaper round). `trunk_wait` is ≈90 % of the round, the K-series sweeps exhausted the matvec mechanism space, and the host wall-minus-GPU gap is only ~0.11 ms/token — host work is not the main lever. The old plan line **R3 tree → S5(c)** is superseded by measurements already in the tree: the R3 P4 A/B (`patches/draft-tree-r3.md`) is −3.6…−10.2 % on every class (tree trunk_wait 8 307 vs 7 221 µs on long80k, +0.03 tokens/round) and failed long parity at `nv > 512` (top-k subset selection after a `[0, 2]` conversion, first divergence at token 102/287/106); the GDN fusion set is closed 2026-12-19, pieces 1–2 measured flat, 3–4 closed by premise check. `--spec-tree` therefore stays off, depth 3 on `long` stays −6 %, `--spec-adaptive` stays a no-op where acceptance is healthy, and expert caching / host offload stays declined (all experts are VRAM-resident on the XTX). Current measured state: prose 300–312 tok/s, acceptance 74–82 %; agentic tool-call 381.5 tok/s at 90.9 % with the serve config (below); B7 `long` 284.6, `reason` 347.5, `copy` 456.0 tok/s | Items 162/163 (arithmetic, DSpine2 projection), 158, 10 (adaptive closed), `patches/draft-tree-r3.md` (ship decision: default off, R3 closed), `patches/gdn-fusion-strata-0007.md` (closed, flat) | **plan corrected**: S5(c) first — profile `trunk_wait` by kernel on short contexts before any kernel work; no new kernel lever is asserted without a premise measurement |
| 233 | **The one proven, already-shipped lever is configuration, plus the verify-cost tooling that already exists.** The acceptance sweep of 2026-12-22 (`bench/results/acceptance-20261222-140252`, `bench/results/acceptance-tools-20261222-145021`, commit `c171bd4`, clocks high): `--spec 2 --margins 0.5,1` (the SERVING depth, `spec/depth.rs`) beats the auto depth ≤3 default on tool-call decode by +10 % (381.5 vs 346.0 tok/s, acceptance 90.9 % vs 73.4 %) while prose is unchanged (serve vs default within ~1 tok/s, drift ≤0.3). `--spec-tree` regresses prose to 266–280 tok/s at 53–58 % acceptance. `tools/draft-table.py --verify-cost MS,MS,…` already accepts measured per-width verify costs (from `round_profile` / `window_ab`) instead of the fitted `v0 + vc × width` term, and `round_profile` / `bench` already emit per-window `distinct[40]` expert counts — the S5(c) inputs exist, no new tooling is needed first | `spec/depth.rs` SERVING/Margins([0.5, 1.0]); item 163 (`--verify-cost` shipped); acceptance-sweep addendum in `PROGRESS.md` | **use as-is**: pass `--spec 2 --margins 0.5,1` explicitly for agentic/tool serving; keep the prose default; do not re-measure this pair |
| 234 | **Ranked next work, in order, each with its gate.** (1) **S5(c) profile first**: `round_profile --widths` + `--expert-every` (`per_window` distinct[40]) on short contexts, then `draft-table.py --verify-cost` from the measured widths — decide from the kernel-share table whether any kernel is worth touching; the QSA short-prefix bypass (`patches/qsa-shortprefix-bypass.md`, design only) is gated on this: it only pays if the indexer share at short contexts is ≳0.2 ms/round (at depth it is already 138–139 µs, so tens of µs are expected). (2) **DSpine2, cheap first step only**: CPU-reference replay through `examples/dflash_taps` / `examples/dflash_replay` on recorded positions, exactly as DFlash2 was killed there (claimed 3.07–3.22 → 0.84–1.99 confirmed); no GGUF conversion and no GPU work until the replay shows a win — the item-158 projection is 362–425 tok/s, not 600, and a DFlash2-class draft step (+1.6 ms over MTP's 0.77 ms) eats the gain. (3) **Draft-side research only**: ReAnchor / Graft — no verifier-distribution change, but the code question (can the MTP projections of a rejected row be reused?) is unchecked; research note before any build. (4) **Kernel micro-ideas only with a fresh premise check against the current fused HC / `matvec` code**: the 2026-12-04 audit's 2-column HC mixer and Q5_K/Q4_K shared-sum proposals predate the current `hc/fused.rs` and `matvec` LPR/COLZ state, so they are re-priced, not assumed. (5) **Model change last**: Q3_K / GSQ-RCO quantization is a KL-gate, user-decision step, not a first move. Prefill (≈4.3–5K tok/s) is a TTFT/end-to-end lever only, not a decode-600 lever | Item 158 (DSpine2 projection + replay step), item 96 / `patches/qsa-shortprefix-bypass.md` (premise-first), `research/2026-12-04-inference-performance-audit.md` (HC/shared-sum audit), item 162 (quant = model change) | **ordered backlog, nothing built**: S5(c) → DSpine2 CPU replay → ReAnchor/Graft research → premise-checked kernel micro → QSA bypass if premise passes → quantization only on user decision |

Net effect of the review: no engine code changed and no GPU touched. The
600 goal's arithmetic stands as item 162 priced it; the plan is corrected
from **R3 tree → S5(c)** to **S5(c) profile → DSpine2 CPU replay → research /
premise-checked micro-work**, because the R3 tree and the GDN fusion set are
already closed by measurement and the serve config is already measured.

## Muse Glimmer plan, 2026-12-22 (plan only, no code)

235. **Muse Glimmer 1.5-30B as a second model** (`meta-models/Muse-Glimmer-1.5-30B`, GGUF arch `muse-glimmer`): a dense, all-attention 52-layer transformer (hidden 6656, 3 local SWA-2048 + 1 global layer pattern, GQA 32/2, head_dim 128, gated attention, QK-norm with `qk_scale_factor` 3.87, RoPE θ 500,000 on local layers only, SwiGLU 19968, logit softcap 20.0, vocab 202,048) — nothing like the Qwen4 hybrid in the tree. The closed `Arch`/`Config::check` shape table and `Weights::from_gguf`'s qwen4exp-only refusal make this a second-architecture port, not a lever: the plan is written up in `todo/2026-12-22-muse-glimmer.md` (MG0 inventory → MG1 inspection-only loader → MG2 CPU reference → MG3 plain step → MG4 verify window / DFlash-2 draft, SoloSpec spike separate → MG5 prefill → MG6 server guard → MG7 vision separate → MG8 performance only after a measured baseline). Reuse is the matvec/dense-attention/plain-residual/server-dispatch contracts; new work is the `Arch::MuseGlimmer` config fields, `glimmer.rs` views, an attention-only window (window35 is GDN-shaped), SWA cache semantics, head_dim-128 kernel constants and the softcap head. Every prior record priced Glimmer as a different model/backend (items 106/142/179/200/213/225); this is the first design for serving it here. No code, no GPU, no file pinned yet — MG0 decides the exact norm/RoPE metadata from a real header before any coding.

236. **Glimmer MG0 pinned (host only).** The HF cache already held the
    full set (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, revision
    `916bf4e6…`): main INT4-Q4_K 15.69 GB (731 tensors, 418× Q4_K +
    313× F32, all 52 blocks identical), dflash drafter 1.88 GB, mmproj
    1.66 GB. Header verification (see `todo/2026-12-22-muse-glimmer.md`,
    "MG0 result") confirmed the SWA pattern, full-dim local RoPE, norm
    names/eps, absorbed 3.87/1.0 QK-norm constants and the softcap head.
    Next is MG1 (inspection-only loader); Qwen4/AREX2 untouched.

237. **Glimmer MG1 done (host only).** `Arch::MuseGlimmer` +
    dedicated config parser, `crates/model/src/glimmer.rs` views with
    exact tensor coverage, `mad-engine info` support; `Weights` refuses
    it. 4 tests green on the real file; clippy/model tests clean. Next
    is MG2 (CPU reference); tamper tests need a GGUF fixture writer
    before MG3.

238. **Glimmer MG2 done (host only).** `crates/reference/src/glimmer.rs`
    CPU reference (embedding norm without weight, QK-norm before NORM
    RoPE on local layers only, gate from pre-attention state, post-norms
    on branch output at eps 1e-8, softcap head, SWA 2048). Parity vs
    llama.cpp CPU: KL 9e-4–3.1e-3 on 3 prompts, top-1 agrees. Free-running
    greedy first flips at step 5 — a 0.051-margin near-tie (teacher-forced
    12 steps: 11 exact, 1 near-tie, 0 hard misses), so the gate is
    teacher-forced distribution parity, not literal 128-token identity;
    window-boundary crossing is pinned by `window_start` unit tests and
    deferred to MG3 snapshots. Next is MG3 (plain step, card via
    `tools/card-cycle.sh`); Qwen4/AREX2 untouched.

239. **Glimmer MG3 done (card).** `GlimmerStep` (`crates/engine/src/
    glimmer.rs`) runs one token through all 52 layers on the XTX: Q4_K
    matvecs, `Plain` norms at vpt 26, F32 K/V cache, five new kernels
    (`glim_embed`, `glim_qk`, `glim_vcache`, `glim_attn`, `glim_head`).
    Gate vs the MG2 reference, teacher-forced on the card's own tokens:
    9/9 argmax on all three prompts, worst KL 2.6e-12, 25.6 ms/token;
    layer bisection green for every n = 0…52. The long part was not the
    kernels but ordering: `Recorder::dispatch` inserts no pipeline
    barriers, and `glim_attn`'s online softmax divided by `ssum` twice —
    exact at one cell, wrong from the second (`glimmer_step_positions`,
    which feeds both sides the same tokens and diffs every layer's K/V
    cache, is the test that found it). Next is MG4 (verify window, then
    DFlash-2); the 2048-cell SWA boundary still needs a ctx > 2048 run.

## Forty-second pass, 2026-12-25 (window ≈03:25 UTC 12-22 → 06:00 UTC 12-25, the wide window the Glimmer MG3–MG4 sessions sat in: stew675 r618–r628 — eleven releases in one day on exactly MAD's card class, one genuinely new drafter-side lead priced into `patches/`; llama.cpp #32771 merges upstream, closing the stop-boundary question from the outside; ReSink prices the eviction-seam family MAD's no-eviction design already avoids — no tree code)

The window's sources: the stew675/llama-cpp-rdna-boosts commit API (r618–r628, all 12-23→12-24,
every release message read), the llama.cpp issue/PR lists updated in-window (#35848, #35835/#35849,
#35794, #35800, #34851, #35847, #35846, #33988, #35833, #34649, #35708, #35351, #32750, #34703,
#35845, #35844, #35843, #35842, #35063, #35840, #35826, #32302, #33487, #32194, and the in-window
merge of #32771), the arXiv API (0 bytes twice — thirteenth and fourteenth flakes; the direct
`id_list` fetch of 2612.32186 worked and its abstract was read; the `cs.DC` recent listing came
back empty this window), the HF daily papers (20 entries, one relevant hit — ReSink) and three DDG
sweeps (the Qwen4-35B-A3B speed band, RDNA3/gfx1100 + MTP, and the standing-repo re-surfacing).
Four items, numbered on from 239:

| # | Idea (source) | Records / rules say | Verdict |
| --- | --- | --- | --- |
| 240 | **stew675 r618–r628, the 12-24 burst** (eleven releases in one day, every message read) — the blocks that touch MAD's families: **r626/PR #632 "qwen4exp sparse-MTP draft KV window"** (block 0014 — the drafter's KV bounded by a window on exactly this model family); **r624/PR #626 "the ngram-mod share of the recurrent rollback window"** (default ON, `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill switch — ngram drafts share the rollback window on a recurrent-state model); **r625/PR #630 "gfx1100 Q8_0 verify-width rows per block + dense row concat"** (verify-window row-width tuning on exactly MAD's card); **r628/PR #629 "non-identity MoE gate+up+GLU decode fusion with independent gate_ids"**; **r627** (non-cliff MoE arena fit, identity graduation, draft-aware `--fit` balance, narrow-ubatch MTP reserve); **r623** (script-balanced multilingual `--spec-draft-mtp-vocab` subset); **r622** (decode graph-cache retention, M4-D device h_nextn ping-pong); **r621** (RDNA3.5-scoped MXFP4/k-quant); **r619/r618** (prefill MoE up+gate split merge; parallel qd=12 decode) | Block by block: the **draft KV window (r626)** is the one lead the window adds that MAD does not already ship or decline — MAD's MTP drafter drafts over a checkpoint cache with no bound on the drafter-side KV at depth; a bounded draft window would cut drafter traffic and KV at long ctx, but it changes what the drafter sees, so the drafter's distribution moves and the KL/exactness gates must own it — engine-core, so it lands as `patches/mtp-draft-kv-window.md` (design, not tree code). The **ngram rollback share (r624)** is the mixed-draft family: MAD has the ngram drafter (`crates/model/src/ngram.rs`, `crates/benchrun/ngram.rs`), but a share rule inside the recurrent rollback window changes spec-commit semantics — same patch family, no code. The **verify-width rows (r625)** re-price the verify-window row-width surface from the HIP side; MAD's Vulkan counterparts (`attn_topk_wide1/2`, `pf_attn_q8`) are the same family and the tuning is card-gated kernel work under the standing open lever — corroboration, nothing to port. The **non-identity gate+up+GLU fusion with independent gate_ids (r628)** is the MoE decode-fusion family MAD already ships (`gemm_expgu`, `swiglu_pack`); independent gate_ids is a model-side property Qwen4-35B-A3B does not have (gate/up share expert ids) — closed family. **r627's arena/fit/offload balance** is the under-VRAM trade MAD deliberately does not make (items 191/192/204/211/226). **r621's MXFP4/k-quant** is RDNA3.5-scoped — n/a on gfx1100. **r623's MTP-vocab subset** prices against MAD's `data/draft_vocab.u32` — a drafter-vocab decision, not a round-time lever. **r622's graph-cache retention / h_nextn ping-pong** is llama.cpp's graph-replay surface; MAD has no graph replay on this path | **one design note** (`patches/mtp-draft-kv-window.md`), the rest closed families or corroboration; no tree code |
| 241 | **llama.cpp #32771 merges in-window** ("server: fix stale tokens in slot cache when generation stops inside an accepted draft") — the stop-boundary fix the thirty-ninth pass priced as an open upstream PR (item 223): when a stop fires partway through an accepted draft group, the group's tail is trimmed from the slot cache instead of being booked into the session | MAD's own exposure is the same class and was already written up as `patches/mid-draft-stop-trim.md` (boundary-aware `OnTokens` + boundary checkpoint); the upstream merge does not change MAD's gates — the design still needs its own box, the switch beside the plain path, `spec_equals_plain` and the stop-string parity with and without speculation. The patch note's status line now records the merge (the class is no longer "an upstream PR in flight" — it is merged upstream and still open on MAD's side) | **status line updated** in `patches/mid-draft-stop-trim.md`; no code |
| 242 | **ReSink** (arXiv:2612.32186, HF daily papers, abstract read): hybrid language models (linear recurrence + softmax attention — exactly this architecture family) that evict historical KV while retaining recurrent states fall into severe repetition loops; a zero initial linear state maps any boundary word to a shared sink key with a non-zero sink value; carrying short-conv or recurrent state across an eviction seam erases the trigger; ReSink is a training-free rule that re-evaluates only the boundary token from a zero linear state | Speed-side: n/a — MAD does not evict (q8_0 KV ships full-window; the LW3/LW4 depth boxes measure, they do not evict). Quality-side: it prices the **eviction-seam family** as a hazard class MAD's no-eviction design avoids by construction, and it is the referee any future KV-eviction or streaming-compaction idea would have to pass (a zero-state virtual sink that works on pure transformers induces state drift on hybrids) — recorded against the LW boxes so nobody re-proposes eviction as a "speed" lever without this citation | **recorded**; no code, no box — a constraint on future boxes |
| 243 | **The ecosystem band re-surfaces** (DDG): n1n.ai's 114,662 tok/s Qwen4-35B-A3B on one RTX PRO 6000 (batched/multi-stream aggregate — a different metric than the single-stream 600 goal, no comparison value); gate.com's 710 tok/s on an RTX 5090 (newer, faster silicon, same model — corroborates that 600+ single-stream is a hardware-band number, not an algorithmic one; MAD's XTX band is 285–456 with a ≈740 perfect-acceptance ceiling, item 162's arithmetic unchanged); thomaswildetech's RTX 3060 70 tok/s "the expert cache decides which quant" (the residency family — closed, items 226/204); neowin's Strata-on-a-laptop 40 tok/s (Strata family already on the standing list, item 34th pass); the medium hybrid-CPU/GPU 24 tok/s post (offload family — declined). The arXiv API flaked twice more; the `cs.DC` direct listing was empty this window (unusual — noted, not chased) | The band prices from below and above and transfers nothing: the 600 goal's arithmetic (item 162) and the plan (R3 tree → S5(c), `patches/draft-tree-r3.md`) stand | **recorded**; nothing shippable |

**Window verdict**: no tree code — the only new lead (the draft KV window, r626) changes drafter
semantics and lands as `patches/mtp-draft-kv-window.md`; #32771's merge updates an existing patch
note's status; ReSink becomes a recorded constraint on the eviction family; the ecosystem band
prices unchanged. The Glimmer MG3 card result (item 239) and the open plan (R3 tree → S5(c)) are
untouched by this window.
