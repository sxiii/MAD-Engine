# PROGRESS — 2026-12-25 session: sixty-sixth web pass — a ROCm-side 4× decode headline on MAD's exact card and model (ROCm/plasm PR #114) resolves as a VRAM-spill fix whose premise the VRAM-resident rule declines and whose KFD placement family is absent by construction on MAD's Vulkan path; kernel-anvil prices the profile-guided per-shape kernel-config family and lands as the methodology note on the occupancy patch's card sweep; citri re-prices the Vulkan-on-XTX band below MAD's — docs + one patch status line, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-sixth pass ran on the
window ≈19:00→20:00 UTC 12-25: DDG (three queries), the GitHub commit/repo search (`hot buffers`
Qwen4, `citri`), ROCm/plasm PR #114's body read in full, kazuho/citri's README, the llama.cpp
list updated in-window (#34109, #35888 read; #33639 re-updated), the standing-source APIs (stew675
releases + commits — both 404 again, Brontir/NInferno issue list — unmoved 12:41 UTC, DSpine2
model API + file tree — unmoved 16:24 UTC, safetensors-only, the twenty-third GGUF-less pass),
`git fetch crimson` (unmoved at `26954af`), the arXiv RSS (0 bytes on cs.CL), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-sixth pass (items 368–372).

## What the window added

- **ROCm/plasm PR #114** (item 368) — the headline: 4.02× decode (58.27 → 234.30 tok/s) and
  6.73× TTFT on an RX 7900 XTX with Qwen4-35B-A3B, by keeping the hot repack buffer and the
  kernarg arena in VRAM (spill whole-GiB chunks first; kernargs in uncached PUBLIC VRAM). The
  premise is a Q4_K_M build that does not fit 24 GiB — MAD serves UD-IQ4_XS VRAM-resident at
  131072 with 657 MiB free, so there is no spill to fix; the mechanism is ROCm KFD placement,
  absent by construction on MAD's Vulkan path; its 234 tok/s ceiling is below MAD's 270–370
  band. The transfer is the sizing heuristic — spill the largest chunks first so the per-step
  hot buffers stay resident — the second outside price of the buffer-sizing rule stew675 r637
  carried.
- **apollosenvy/kernel-anvil** (item 369) — profile-guided per-shape GEMV config generation for
  llama.cpp on ROCm/Triton; the runtime kernel-config family MAD does not carry (fixed-shape
  Vulkan, per-shape census), and its claim sits in an underfit regime far below MAD's band. The
  transfer is methodological and lands as one status line on `patches/rdna3-few-waves-occupancy.md`:
  a guided per-shape cap sweep is the instrument that makes #636's "every shape is its own
  measurement" census affordable across the seven 192-VGPR shipped shapes — a candidate-list
  generator, never a verdict, under the patch's own gates.
- **kazuho/citri-qwen4-rx7900xtx** (item 370) — an independent Vulkan Qwen4 engine on exactly
  this card (IQ3_XXS + external DFlash2, 256K window): decode 170–304 tok/s, below MAD's band;
  its two distinguishing arms are the quant-change family (the KL gate's) and the external-drafter
  family (guide p.1 declined). A below-band re-price and one more engine-shape confirmation.
- **The batch and the nulls** (items 371–372) — llama.cpp #34109 prices the closed adaptive-depth
  family from outside a fourth time; #35888/#33639 are tallied families; the DDG band (Backboard's
  114k tok/s batch-throughput regime, AMD's APU day-0 numbers, Junie Local's expert-cache story,
  the RTX 3060 run) is all closed-family or below the band; stew675's API 404s again on both
  endpoints; NInferno, DSpine2 and Crimson all unmoved; arXiv RSS flaked.

## Why no engine code shipped

Every item in the window lands on a family the records closed (adaptive depth, offload/VRAM-resident,
quant change, external drafter), a backend MAD does not carry (ROCm KFD placement, llama.cpp runtime
configs), or a band below MAD's. The one open MAD patch family the window touches — the occupancy
cap — is kernel work whose every step past the cache needs the card as referee; shipping a cap blind
would break the bit-identity and no-spill gates the patch itself sets. The plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob — now with a profiling instrument noted beside
it — and the I2 step-3 A/B on the card list behind them). The serving route stayed up and the card
was not touched; the only build command run was `cargo check --workspace` (green). The pre-existing
dirty worktree (the Glimmer MG session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: sixty-fifth web pass — the standing drafter lead moves for the first time since r637: stew675 r638 lands in-window (commit `da8b38e9`, 18:58 UTC; release tag still prepared, newest published stays r637) — contributor PR #646 integrated into blocks 0004/0012/0014/0016: a head-128 GQA-16 q8_0-K WMMA flash-attention kernel for RDNA3 (prefill from 192 tokens, decode/verify 1..8, fixed 96-part key partition; prefill +5/+11/+18 % at 8K/48K/108K re-measured +3.5 %/+0.8 % at review, VRAM ≈400 MiB lower) plus a one-launch DFlash-2 draft-conv fusion, measured on gfx1100 (MAD's own card generation) with Muse Glimmer 1.5 30B + its DFlash2 drafter — but the kernel is NOT bit-identical (KLD 0.00042–0.00044, greedy differs at 48K/108K: the KL gate's family, and MAD's attention is the sparse-indexer shape on hand-written Vulkan, nowhere near the round's critical path), and the conv fusion is an external drafter (the guide p.1 model-change family declined); the llama.cpp in-window batch (#35898 server prompt-cache save on slot switch — the server-side cached-state family absent by construction, #35899 OpenCL 2.0 Adreno symbol guard — a backend MAD does not carry, #35897 Gemma3TextModel conversion — n/a) is families MAD does not carry; the DDG band re-surfaces SpecMoE (item 136's tally stands), the wiseaser 8 GB run (below the band), the Niko1221/Strata q4_lite 3× V100 recipe (multi-GPU), the szafranski Qwen3.8-27B log (different model) and luochenyi2025/AMD-Engine-7900XTX (MAD's own lineage); every other standing source unmoved (NInferno 12:41 UTC, DSpine2 16:24 UTC safetensors-only — twenty-second GGUF-less pass, Crimson 26954af); arXiv RSS empty on both feeds; HF papers with no MoE/spec/GDN/KV lever — docs only, no code, no patch line

The user asked for a fresh survey against the 600 tok/s goal. The sixty-fifth pass ran on the
window ≈18:30→19:00 UTC 12-25: DDG (two queries, one returned), the llama.cpp list updated
in-window (#35898, #35899, #35897 read in full; the rest tallied as the prior passes' in-window
updates), the stew675 commit list and PR #646's README/RESOLUTION/benchmark record (read in full),
the NInferno issue list, the DSpine2 model API + file tree, the HF daily-papers API (25), the
arXiv RSS (0 bytes on both feeds), `git fetch crimson` (unmoved at `26954af`), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-fifth pass (items 364–367);
the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; docs only, no patch line

- **The standing drafter lead moves — PR #646 on MAD's own card generation** (item 364) —
  stew675 r638 integrates a head-128 GQA-16 q8_0-K RDNA3 WMMA attention kernel plus a one-launch
  DFlash-2 conv fusion, measured on a 7900 XTX with Muse Glimmer 1.5 30B. Three families, none
  open on MAD's side: the kernel is lossy by its own record (f32 accumulation, KLD ≈4e-4, greedy
  differs at 48K/108K — the KL gate's family), its shape does not match MAD's sparse-indexer
  attention on hand-written Vulkan, and MAD's round is bandwidth-bound on trunk-dense + expert
  weights with attention off the critical path at single-stream depth 2 — the fork's own
  re-measured decode side (+0.8 % tg64 at 2K) says the same. The conv half is an external
  drafter (declined on the guide p.1 fixed-model rule; DFlash2 died on MAD's own CPU-reference
  gate). Glimmer is MAD's plan-only second-model track (MG0–MG8) — if it ever runs, this kernel
  is the first place to look and the lossy verdict gets re-priced against MAD's own gates. The
  WMMA codegen note (clang splitting 32-bit-word operands; an empty asm barrier 30.5 → 26.9 ms)
  is a ROCm-clang observation with no Vulkan counterpart. No code, no patch line.
- **The llama.cpp in-window batch** (item 365) — #35898 (the server saves the outgoing
  conversation to the RAM prompt cache when another conversation takes the slot; 7k re-processed
  tokens per switch → 25, turn 2.7–4.1 s → 1.2–1.7 s, greedy matching): the server-side
  cached-state family, absent by construction on MAD's one-worker queue — one more price on the
  boundary-sensitive cached-state class line. #35899 (OpenCL Conv3D_GMEM avoiding a direct
  OpenCL 3.0 symbol on Adreno, silent fallback to the standard kernel): a backend MAD does not
  carry; its guard shape joins the measure-first line. #35897 (causal Gemma3TextModel converts
  as gemma3): the converter family, n/a.
- **The DDG band and the nulls** (items 366–367) — SpecMoE re-surfaces (item 136's offload-
  prefetch tally stands); wiseaser's 8 GB-card run, the Strata q4_lite 3× V100 recipe, the
  szafranski Qwen3.8-27B log and luochenyi2025's fork of MAD's own lineage are all tallied,
  below the band, or confirmation of the engine shape. NInferno unmoved, DSpine2 unmoved — the
  twenty-second GGUF-less pass, item 158's blocker standing — Crimson unmoved (`26954af`),
  arXiv RSS flaked on both feeds, HF papers with no lever (The 2KB Token and Looped WSP
  re-appearing, both tallied).

**Why no code shipped**: the window's one genuinely new fact is an outside price on the
attention-kernel family from MAD's own card generation — and it lands on MAD's side as a
lossy, wrong-shape, off-critical-path kernel for a plan-only second model, with an external-
drafter half the records decline. There is no safe tree change here and nothing that could
break the engine. The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed
tokens in the 7.79 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, with the
item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The serving route
stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is untouched,
and only this session's files were committed.
# PROGRESS — 2026-12-25 session: sixty-fourth web pass — the DDG band around MAD's own engine lineage surfaces SelfRef/exllamav3-rdna, a ROCm EXL3 fork with measured gfx1100 tunings (projection bundles −3.7 %, act/gnorm folded into the input transform, the GDN b/a projection's weight re-read fixed ~34 → ~5 µs per call) — the GDN-fusion family's next outside price, landing as one status line on patches/gdn-fusion-strata-0007.md (the family stays open on Strata's recipe, referee unchanged; MAD's own `ba` mass is 11.5 µs per round, where the fork's fix would land); routhjim/llama.cpp-lab prices the ragged-verify/adaptive-gate family from the gfx1151 side ("a per-token p_min gate lost every test" on ubatch splits — the I1/S3 closure line); the llama.cpp in-window batch (#35872 the #35860 Vulkan backward fix, #35896/#35886 json-schema-to-grammar pattern classes, #35895 CUDA IQ4_NL get_rows naming qwen4exp's per-layer n-gram table, #31156 graph arenas per topology, #29738 re-updated) is families MAD does not carry or lines already standing; the zubenelakrab/victoralcazardev/jarojarojaro fork band is MAD's own lineage below MAD's band or on the SC117 quant family the KL gate owns (the 7900 XT fork's native Vulkan DFlash2 drafter is an external drafter — the model-change family declined on the guide p.1 fixed-model rule); every standing source unmoved (stew675 r637 newest, NInferno 12:41, DSpine2 16:24 — twenty-first GGUF-less pass, Crimson 26954af); arXiv RSS flaked on both feeds; HF papers with no MoE/spec/GDN/KV lever — docs + one patch status line, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-fourth pass ran on the
window ≈18:00→18:30 UTC 12-25: DDG/Tavily (four queries, all returned), the llama.cpp list updated
in-window (#35872, #35896, #35886, #35895, #31156 read in full; #29738 tallied as re-updated), the
SelfRef/exllamav3-rdna and routhjim/llama.cpp-lab repo states and read-me bands, the fork-band repo
states (zubenelakrab, victoralcazardev, jarojarojaro, ryanmurf), the HF daily-papers API (25), the
arXiv RSS (892 bytes on both feeds), the standing-source APIs (stew675 releases/tags/commits,
NInferno, DSpine2 + file tree), `git fetch crimson` (unmoved at `26954af`), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-fourth pass (items 359–363);
the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch status line

- **The GDN-fusion family's next outside price, on MAD's own card generation** (item 359) —
  SelfRef/exllamav3-rdna (ROCm, last push 12-06) carries measured gfx1100 tunings: projection
  bundles as one launch (−3.7 % on the XTX), act/gnorm folds into the next matmul's input
  transform, and the GDN b/a projection's per-token re-read of the 1 MB weight fixed to one packed
  pass (~34 → ~5 µs). MAD's side of the same family is already measured end to end — three
  bit-exact negatives rejected by the endpoint referee, the trial space closed 2026-12-19 — and
  MAD's round mass table puts `ba` at 11.5 µs, two orders of magnitude below the mass the fork's
  fix buys. The status line lands on `patches/gdn-fusion-strata-0007.md`; the family stays open on
  Strata's recipe with the referee unchanged.
- **The ragged-verify price from gfx1151** (item 360) — routhjim/llama.cpp-lab: mixed draft lengths
  split the decode into small ubatches (~205 ms per step) and a per-token `p_min` gate "lost every
  test" because of that — the adaptive/verify-shape family's failure mode priced from the Strix
  Halo side; the I1/S3 closures stand. The dense-dominance row (57 % dense vs 21 % experts at np1)
  corroborates MAD's own single-stream expert-union accounting; the n-gram row joins NInferno
  #1789's reading.
- **The llama.cpp in-window batch** (item 361) — #35872 (the #35860 Vulkan backward-strided fix —
  item 278's training-path tally; the support-predicate shape joins the "validate at the boundary"
  line), #35896/#35886 (json-schema-to-grammar pattern classes — the host-side grammar family's
  next price), #35895 (CUDA IQ4_NL get_rows for non-256-multiple rows, naming qwen4exp's
  `per_layer_token_embd.weight` — CUDA, and MAD's IQ4_NL path is fixed-shape under the per-shape
  census), #31156 (graph arenas per topology — the graph family absent by construction, item 253's
  tally stands), #29738 re-updated (server-side slot save/restore, tallied at the fifty-eighth
  pass).
- **The fork band around MAD's own lineage** (item 362) — zubenelakrab's 7900 XT fork carries a
  native Vulkan DFlash2 drafter (7 drafts in 0.95 ms): an external model file, the model-change
  family declined on the guide p.1 fixed-model rule (DFlash2 died on MAD's own CPU-reference gate;
  DF8's note stands), and the SC117 quants are the KL gate's family. jarojarojaro (254.7 t/s) and
  victoralcazardev (179–260 t/s to 337K) are below MAD's band; ryanmurf/qwen-kernel is pre-window;
  the news band (5090/Basalt/Strix Halo/GB10) is NVIDIA hardware, external engines, or below the
  band.
- **The standing sources and the nulls** (item 363) — stew675 r637 newest with the commit list quiet
  since 16:47 UTC (item 344's read stands); NInferno unmoved; DSpine2 unmoved — the twenty-first
  GGUF-less pass, item 158's blocker and its 362–425 tok/s projection standing; Crimson unmoved;
  arXiv RSS flaked twice more; the HF papers' re-appearing titles all tallied.

**Why no code shipped**: the window's headline is an outside price on a family MAD has already
measured to closure on its own side — the fork's b/a win is priced against an upstream kernel shape
MAD never carried, and the launch-folding premise is the one the endpoint referee rejected here.
Everything else lands on closed, declined or not-carried families. The 600 goal's arithmetic stands
as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is
untouched, and only this session's files were committed.# PROGRESS — 2026-12-25 session: sixty-third web pass — DDG surfaces two un-tallied items, both landing on families the records already closed or declined: Orthrus-Qwen3's trainable diffusion module with an "identical output distribution" claim (the model-change family, declined on the guide p.1 fixed-model rule — a trainable module on frozen weights is a different model, and MAD's drafter is the in-file MTP block by construction) and Speculative Verification (arXiv:2509.24328 — a companion model adapting verification length on information gain; the adaptive-depth family I1/S3 closed by measurement, priced from outside a third time, at batch sizes 4–80 the single-stream goal does not count); the llama.cpp in-window batch (#35894/#35414 K-multiple rejection, #35890 AVX2 repack, #33715 FreeTPU, #31802 CUDA fused KV dequant, #33639 on-demand shaderc, #35893/#35891/#35892 server n_predict=0) is families MAD does not carry; #24055 updated (ctx-checkpoints invalidated on hybrid/recurrent models) is the server-side cached-state family with no MAD counterpart; every standing source unmoved (stew675 r637, NInferno 12:41, DSpine2 16:24 — twentieth GGUF-less pass, Crimson 26954af); arXiv RSS flaked; HF papers with no MoE/spec/GDN/KV lever — docs only, no code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-third pass ran on the
window ≈17:35→19:00 UTC 12-25: DDG (three queries, two returned), the Orthrus-Qwen3 write-up
(aitrove.ai, read in full), the Speculative Verification abstract (arXiv:2509.24328), the
llama.cpp list updated in-window (#24055, #33639, #35894 read in full; the rest tallied), the HF
daily-papers API (20), the arXiv RSS (flaked), the standing-source APIs (stew675, NInferno,
DSpine2 + file tree), `git fetch crimson` (unmoved at `26954af`), and `cargo check --workspace`
(green). Findings are in `docs/IDEAS.md` as the sixty-third pass (items 354–358).

## Result: no engine code changed; docs only, no patch line

- **Orthrus-Qwen3** (item 354) — a trainable diffusion module attached to frozen Qwen3 dense
  models claiming identical output distribution at 4.25–7.8×. The model-change family: declined on
  the guide p.1 fixed-model rule (no external/trainable drafter; MAD's is the in-file MTP block,
  M1). Blog-only claim, no paper or weights named. Recorded, no code.
- **Speculative Verification** (item 355) — companion-model adaptive verification length at batch
  4–80. The adaptive-depth family MAD closed by measurement (I1, S3; r635's PR #639 already priced
  it from the working direction at item 333); the companion model is itself an external drafter
  (guide p.1), and the batched regime is outside the single-stream goal. Third outside price on the
  closure; nothing reopened.
- **The llama.cpp batch and #24055** (items 356–357) — K-multiple validation (the registry family's
  next price; MAD's fixed-shape census has no general K to validate), CPU/backend/CUDA/server
  families MAD does not carry, and the server-side checkpoint-invalidation bug on hybrid models —
  an eleventh-plus price on the cached-state class line, on an axis absent by construction on
  MAD's side. Recorded, no code.
- **The nulls** (item 358) — every standing source unmoved; DSpine2's twentieth GGUF-less pass
  leaves item 158's blocker standing; the arXiv RSS flaked again; the HF band had no lever.

**Why no code shipped**: the window's new facts are two prices on closed/declined families and a
batch on families MAD does not carry — nothing lands on a MAD axis, and no records rule leaves a
shippable lever open without a card run. The plan stands unchanged (**R3 tree → S5(c)**, with the
item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The serving route
stayed up (VRAM at 94 %, route loaded) and the card was not touched — no `card-cycle.sh` run was
needed. The only build command run was `cargo check --workspace` (green), so the work is committed
and pushed. The pre-existing dirty worktree (the Glimmer MG session's) is untouched, and only this
session's files were committed.

# PROGRESS — 2026-12-25 session: sixty-second web pass — the arXiv RSS returns after forty flakes with a band entirely on families the records already priced or declined (PSA's host-KV key prefetch — offload premise; Weaver's trained drafter adapter — model change; KVSteer's mixed-precision KV — lossy, the KL gate's family; GLUQuant's 2-bit diffusion-MoE quant — n/a; Godwit's weight-burning — single-sequence n/a; NumericBridge's numerical-discrepancy framework — the parity-gate family from the tooling side); SpecFit (arXiv:2610.15417) and EVICT (EMNLP 2026 Findings) price the closed tree/adaptive-depth family from two new angles — subtree search on predicted throughput and lossless tree truncation on offline-profiled verification cost — landing as one status line on patches/draft-tree-r3.md; the llama.cpp in-window batch (#34485 V100 cmoe+MTP — offload declined with the MTP step's +30 % corroborating the built-in drafter, #35889 Muse parser fallback, #32302/#32286 OpenCL kernels, #35888 gguf reader validation) is families MAD does not carry; every standing source unmoved (stew675 r637, NInferno 12:41, DSpine2 16:24 — nineteenth GGUF-less pass, Crimson 26954af); the bearblog GDN note re-derives the MSInfer compact form already priced at patches/gdn-prescale-form.md — docs + one patch status line, no code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-second pass ran on the
window ≈17:00→17:35 UTC 12-25: DDG (three queries), the SpecFit and EVICT abstract pages, the
bearblog GDN-decoding note, the arXiv RSS (**the feeds return — cs.CL 437 KB, cs.LG 781 KB after
forty empty-feed flakes**; 573 titles scanned, six read in abstract), the llama.cpp list updated
in-window (#34485/#35889 read in full), the standing-source APIs, `git fetch crimson` (unmoved), a
re-check of the O2 host-half in `crates/engine/src/decode/experts.rs` (the per-window expert log,
`ExpertIds::distinct` and the `--expert-heat`/`--expert-windows` plumbing all stand as built), and
`cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-second pass
(items 349–353).

## Result: no engine code changed; docs + one patch status line

- **SpecFit and EVICT** (items 349–350) — both price the tree-cost side of the closed
  adaptive-depth/tree family: SpecFit's throughput-predicted subtree search rides the declined
  offload premise; EVICT's lossless truncation is distribution-preserving but its family is closed
  by I1/S3 measurement, and R3's tree is closed on its own A/B (default off since the 2026-12-22
  sweep). EVICT's offline-profiled per-candidate verification cost is recorded as the measurement a
  reopened tree would gate on — its input (per-window unique experts) is already built into the
  expert log. The status line lands on `patches/draft-tree-r3.md`.
- **The arXiv band** (item 351) — six papers, six closed/declined families; the 2KB Token's
  re-appearance is tallied (item 249).
- **The llama.cpp batch and the nulls** (items 352–353) — #34485's MTP step corroborates M1 from
  the weakest hardware in the band; the rest are families MAD does not carry; every standing source
  unmoved; DSpine2's nineteenth GGUF-less pass leaves item 158's blocker standing.

**Why no code shipped**: the window's new facts are two prices on the closed tree/adaptive family
(the closures stand, the patch status line records them) and six papers on declined or n/a
families — nothing lands on a MAD axis, and the records' rules give no shippable lever without a
card-measured gate. The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens
in the 7.79 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, with the item-18
occupancy knob and the I2 step-3 A/B on the card list behind them). The serving route stayed up
and the card was not touched; the only build command run was `cargo check --workspace` (green).
The pre-existing dirty worktree (the Glimmer MG session's) is untouched, and only this session's
files were committed.

# PROGRESS — 2026-12-25 session: sixty-first web pass — stew675 releases r637 in-window (16:47 UTC): issue #641's prefill MoE up+gate merge had staged both same-layer host tables in one split while the slab H2D transport unit was still sized from the largest single table, so the merged pipeline buffer blew the per-slot capacity, slot 1 was refused and every merged split fell back to serial upload (12–18 % prefill loss on 1× R9700 with host experts; pair-aware sizing restores +24.1 % prompt eval, gate 83) — the offload family declined on the VRAM-resident rule, prefill-side on a transport path MAD does not carry, with the sizing rule ("size a buffer from the largest set a path can stage, not from one member of it") as the transfer; llama.cpp #35740 re-reads as updated in-window — item 253's graph-reuse tally stands (the DFlash2 inject/draft arena collision and its +3.2–3.6 % CUDA fix price a family MAD's graphless Vulkan path does not carry); the in-window batch (#34105 rpc bounds validation, #32383 RDNA1 dp4a emulation, #35845 AVX2 Q4_0 GEMM, #35829 SYCL MoE-cache direct-I/O) is families and ISAs MAD does not carry; DSpine2 unmoved in-window — the eighteenth GGUF-less pass and the first of the day with no move at all; NInferno unmoved (12:41 UTC); arXiv RSS empty on both feeds (thirty-ninth/fortieth flakes); Crimson unmoved (26954af); DDG's band all below MAD's or on other hardware — docs only, no code, no patch line

The user asked for a fresh survey against the 600 tok/s goal. The sixty-first pass ran on the
window ≈16:30→17:00 UTC 12-25: the llama.cpp issue/PR list updated in-window (#34105, #32383,
#35845 and #35829 read in full; #35740/#31156/#29678/#29738/#35887/#35886 re-read as updated —
already tallied at items 253/335/338/339/340), the **stew675/llama-cpp-rdna-boosts release API (r637 in-window, published
16:47 UTC)** with its release note, issue #641 and the WORKLOG entries 261225.015–.016 read in
full, the Brontir/NInferno repo state (no update in-window — newest 12:41 UTC), the HF
daily-papers API (50 entries) and the DSpine2 model API (model + file tree), the arXiv RSS (both
feeds 0 bytes), DDG (one query, returned), plus local reads: `git fetch crimson` (head unmoved at
`26954af`) and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the
sixty-first pass (items 344–348).

## Result: no engine code changed; docs only

- **r637 — the offload family's next price, declined again** (item 344) — the transport-unit
  sizing fix for r619's prefill MoE up+gate merge: host experts, ROCm slab transport, CUDA
  backend, prefill-side — every axis absent on MAD's VRAM-resident single-GPU Vulkan path. The
  transfer recorded is the sizing rule itself (a buffer sized from one member of a set that can
  become a pair is sized wrong the day the pair path lands); MAD carries no H2D transport staging
  to mis-size, so there is nothing to apply it to and no sighting on any MAD rule.
- **#35740 re-read as updated — item 253's tally stands** (item 345) — the DFlash2
  inject/draft arena separation behind a lazy child scheduler (+3.2–3.6 % decode on CUDA,
  outputs unchanged) is the graph-reuse family's price, tallied at the forty-fourth pass; the
  in-window update adds no new claim. MAD's graphless Vulkan path carries no captured graphs
  and no scheduler-reuse axis — absent by construction, corroborating the records' rule that
  the graphless design declines this class rather than missing one.
- **The batch and the nulls** (items 346–347) — #34105 (rpc bounds validation — no RPC surface),
  #32383 (RDNA1 dp4a emulation — different ISA generation; gfx1100 has dp4a natively), #35845
  (AVX2 Q4_0 GEMM — no CPU path), #35829 (SYCL MoE-cache direct I/O — offload family, different
  backend); DSpine2's eighteenth GGUF-less pass with no in-window move at all; NInferno and
  Crimson unmoved; both arXiv feeds flaked; the HF papers' re-appearing titles all tallied; DDG's
  band all below MAD's 310–340 or on APU/NVFP4/8 GB hardware the goal does not count.

**Why no code shipped**: the window's genuinely new facts are the r637 sizing fix (offload family,
declined on the VRAM-resident rule, no MAD counterpart to apply the transfer to) and #35740's re-read (a
graph-family item on an axis MAD does not carry, item 253 standing) — neither lands on a MAD axis, and the records'
rules give no shippable lever without a card-measured gate, so not even a patch status line this
time. The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the
7.79 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob
and the I2 step-3 A/B on the card list behind them). The serving route stayed up and the card was
not touched; the only build command run was `cargo check --workspace` (green). The pre-existing
dirty worktree (the Glimmer MG session's) is untouched, and only this session's files were
committed.

# PROGRESS — 2026-12-25 session: sixtieth web pass — a quiet window: the four in-window llama.cpp items (#29738 session-keyed automatic slot save/restore, #35887 named tool_choice honored in every parser, #35886 a schema-to-grammar pattern class that can match `"` eats the string's closing quote, #35884 gguf-py validates safetensors tensor layout) are all host-side/server families MAD does not carry; NInferno unmoved in-window (newest 12:41 UTC); stew675 unmoved past r636 (newest commit 15:34 UTC); DSpine2's lastModified moves a third time in-window (15:49 → 16:24 UTC) with downloads unmoved at 7,904 and the file list still safetensors-only — the seventeenth GGUF-less pass; arXiv RSS empty on both cs.CL and cs.LG (thirty-seventh/thirty-eighth flakes); Crimson unmoved (26954af); DDG's band all tallied (DrBoria, Sikianri re-surfaces) or below MAD's — docs only, no code, no patch line

The user asked for a fresh survey against the 600 tok/s goal. The sixtieth pass ran on the
window ≈16:05→16:30 UTC 12-25: the llama.cpp issue/PR list updated in-window (#29738, #35887,
#35886, #35884 read in full; #31156 re-read as updated — already tallied), the Brontir/NInferno
repo state (no update in-window — newest 12:41 UTC), the stew675/rdna-boosts release API (r636
still newest) and commit line (no in-window commit) with the WORKLOG archive table re-read, the
HF daily-papers API (50 entries) and the DSpine2 model API (model + file tree), the arXiv RSS
(both feeds 0 items), DDG (one query, returned), plus local reads: `git fetch crimson` (head
unmoved at `26954af`) and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as
the sixtieth pass (items 338–343).

## Result: no engine code changed; docs only

- **Four in-window llama.cpp items, four families MAD does not carry** (items 338–340) —
  session-keyed slot save/restore (the multi-slot axis absent by construction: one engine worker,
  one queue, one stream), parser-side `tool_choice` grammar restriction (MAD's tool surface is the
  TR13/TR15 routing, a server-semantics axis), the schema→grammar pattern-class boundary bug (the
  host-side grammar family's next price; MAD carries no schema→grammar conversion — `native.rs`'s
  linear walk stands) and the converter-side safetensors layout validation (item 320's
  registry-validation shape from the converter side; MAD has no converter path).
- **The standing lead moved on metadata only, third time** (item 341) — DSpine2 15:49 → 16:24 UTC,
  downloads still 7,904, file list still safetensors-only: the seventeenth GGUF-less pass, item
  158's blocker and its 362–425 tok/s projection standing.
- **The batch and the nulls** (item 342) — NInferno and stew675 unmoved in-window (the
  fifty-ninth pass's r634–r636 reads stand), both arXiv feeds flaked, the HF papers' re-appearing
  titles all tallied, Crimson unmoved (item 277's merge queue stands), DDG's band all tallied or
  below MAD's 310–340.

**Why no code shipped**: the window's batch is four prices of families whose MAD axis is absent by
construction or already closed, the standing sources did not move, and no sighting landed on any MAD
axis — so not even a patch status line this time. The 600 goal's arithmetic stands as item 162
priced it (≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged (**R3 tree →
S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The
serving route stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is untouched, and
only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-ninth web pass — the standing 404 source returns: rdna-boosts is back with r634–r636 in-window after eight 404 passes, and its two substantive items are both cached-state-family prices (r636's Q8_1 activation-cache fix — the class's lifetime-side price: a cache entry that stores a stack-local view of a transient buffer faults at invalidation, and the fix stores the root identity resolved at insertion, never the pointer; r635's PR #639 — adaptive draft depth 3/7 from a per-sequence recent-acceptance score for probabilistic DFlash2, +30.7 % on code-reasoning-mixed under sampling vs fixed 7, the first outside price of MAD's closed I1/S3 adaptive family from the *working* direction, reopening nothing because MAD's drafter is the dense MTP block at depth 2 and S3 measured the signals cannot see the +6.4 % oracle headroom); llama.cpp #35879's `get_reuse` rejects the live state for prompts shorter than `n_swa` (`pos_min_thold` clamps to 0, `0 < 0` never true, reuse falls back to the newest pre-split checkpoint — cached_tokens 456 of 960) — the tenth boundary sighting, landing with the r636 lifetime price as a status line on patches/mtp-draft-kv-window.md; the in-window llama.cpp batch (#35882 MoE-cache fail-fast — offload, declined; #31156 graph arenas per topology — graphs MAD does not carry; #31793 Gemma4 contiguous embeddings — multi-device NPU) is families MAD does not carry; DSpine2's lastModified moves again (12:24 → 15:49 UTC) with downloads unmoved at 7,904 and the file list still safetensors-only — the sixteenth GGUF-less pass, item 158's blocker standing; arXiv RSS empty on cs.CL and cs.LG (thirty-fifth/thirty-sixth flakes); NInferno unmoved in-window; Crimson unmoved (26954af); DDG's band all tallied (Theblackcat98's re-surfacing carries a prefill-side headline) — docs + one patch status line, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-ninth pass ran on the
window ≈13:30→17:00 UTC 12-25: the llama.cpp issue/PR list updated in-window (#35879, #35882,
#31156, #31793 read in full; the OpenCL/Metal/webgpu/registry batch re-read as updated), the
Brontir/NInferno repo state (no update in-window — newest 12:41 UTC), the **stew675/llama-cpp-
rdna-boosts API (returned — the item-291 status delta reverses)** with releases r633–r636, the
commit line and the WORKLOG.md entries 261225.011–.014 read in full, the HF daily-papers API (50
entries) and the DSpine2 model API (model + file tree), the arXiv RSS (0 bytes on cs.CL and cs.LG),
DDG (one query, returned), plus local reads: `git fetch crimson` (head unmoved at `26954af`) and
`cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the fifty-ninth pass (items
332–337).

## Result: no engine code changed; one patch status line carrying two prices

- **The tenth boundary sighting** (item 332) — #35879's `get_reuse` clamp makes the live-state
  test `0 < 0` for prompts shorter than `n_swa`, so the live cached state is never accepted and
  reuse falls back to the newest pre-split checkpoint while the checkpoint filter already accepts
  `pos_min == 0`: two acceptance rules for the same boundary, disagreeing at the edge. MAD's
  multi-slot/prompt-cache axis is absent by construction; the sighting lands on
  `patches/mtp-draft-kv-window.md` as the rule's tenth outside price.
- **The cached-state family's lifetime-side price** (item 334) — rdna-boosts r636's block 0012:
  stack-local `MUL_MAT_ID` fallback views registered in the Q8_1 activation cache, invalidation
  walking a dead stack slot (SIGSEGV, gfx1201), fixed by storing root identity at insertion and
  never dereferencing a cached tensor pointer. MAD carries no activation cache (arena-owned
  buffers, kernel-declared lifetimes); the rule widens on the patch file: a cache that stores a
  view of someone else's buffer must store the identity resolved at insertion.
- **The closed adaptive-depth family priced from the working direction** (item 333) — r635's PR
  #639: recent-acceptance-score feedback choosing depth 3/7 before each sampled block pays +30.7 %
  on a wide depth spread, and the maintainer's own gates keep it off under graph-churning tensor
  splits. MAD's closure stands: dense MTP drafter at depth 2, margins 0.5/1, S3's measured
  unpredictability, and sudoingX's vanity-metric record as the opposite-side price. No lever.
- **The standing lead moved on metadata only, second time** (item 336) — DSpine2 12:24 → 15:49
  UTC, downloads still 7,904, file list still safetensors-only: the sixteenth GGUF-less pass,
  item 158's blocker and its 362–425 tok/s projection stand.
- **The batch and the nulls** (item 337) — offload/graphs/multi-device families (MAD carries none
  of the three), the arXiv flakes, NInferno/Crimson nulls, and DDG's tallied band with a
  prefill-side headline on Theblackcat98's re-surfacing.

**Why no code shipped**: the window's two headline prices are both on families whose MAD axis is
absent by construction (multi-slot prompt-cache reuse; activation caching), and the one family
that priced from outside MAD's records (adaptive depth) is closed by measurement with the
closure's own conditions unchanged. The 600 goal's arithmetic stands as item 162 priced it
(≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged (**R3 tree → S5(c)**,
with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The serving
route stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is untouched,
and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-eighth web pass — llama.cpp #35876 prices the boundary-sensitive cached-state class in crash form for the first time (lfm3's integrated-SWA cache dies with a deterministic `ret = -3` at a batch boundary when one prefill spans many ubatches — backend-independent, CPU and Vulkan alike) — the ninth sighting of the class, landing as a status line on patches/mtp-draft-kv-window.md; #35877's literal-star JSON-schema grammar fix is the host-side grammar family's third price (MAD carries no schema→grammar conversion); #35464 prices Qwen4's narrow shapes on Adreno OpenCL (260-row hyper-connection projections, 2–8-column GEMVs, width-4 ssm_conv tile — prefill-side, and MAD's own narrow shapes are hand-written fixed-shape kernels already); #35875 fixes a CPU SVE tail predicate on Mamba-1 ssm_scan (MAD's GDN state is 128 — no tail — and MAD has no CPU path); DSpine2's downloads move for the first time without a metadata move (7,457 → 7,904), file list still safetensors-only — the fifteenth GGUF-less pass, item 158's blocker standing; arXiv RSS empty on both cs.CL and cs.LG (thirty-third/thirty-fourth flakes); NInferno unmoved in-window; Crimson unmoved (26954af), stew675/rdna-boosts still 404s (eighth pass), b-tag line unmoved (b10673), r632 stands as newest, DDG's returned band all tallied or the shipped MTP family — docs + one patch status line, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-eighth pass ran on the
window ≈13:00→13:30 UTC 12-25: the llama.cpp issue/PR list updated in-window (#35877, #35876,
#35875 and #35464 read in full), the Brontir/NInferno issue list (no update in-window — newest
12:41 UTC, all read in earlier passes), the stew675 release API (empty list) and tag line (unmoved
at b10673) and the rdna-boosts API (still 404s — eighth pass), the HF daily-papers API (50 entries)
and the DSpine2 model API (model + file tree), the arXiv RSS (0 bytes on cs.CL and cs.LG), DDG
(three queries: two empty, one returned the general MTP/spec-decoding guide band), plus local
reads: `git fetch crimson` (head unmoved at `26954af`) and `cargo check --workspace` (green).
Findings are in `docs/IDEAS.md` as the fifty-eighth pass (items 326–331).

## Result: no engine code changed; one patch status line

- **The boundary-sensitive cached-state class, ninth sighting, first in crash form** (item 327) —
  #35876's lfm3 integrated-SWA cache answers `Compute error. ret = -3` once a single prefill spans
  many ubatches: deterministic at the batch boundary, identical on CPU and Vulkan (a Maxwell),
  threshold moving under `-b`/`-ub` but never removable, `--swa-full` failing at the first
  boundary. The eight earlier prices answered from cells the boundary did not know about; this one
  ends at the boundary itself. The architecture and backends are not MAD's, but the axis is: MAD's
  tiered K/V cache (T2) and window kernels police the answer side with the bit-gates, the crash
  side rests on the censuses and the parity suite. The status line lands on
  `patches/mtp-draft-kv-window.md`. No new gate.
- **The grammar family's third price** (item 326) — #35877's literal-`"*"` property fix is
  host-side; MAD's template path is a linear walk (`native.rs`), item 246's reading stands.
- **The Adreno narrow-shape census** (item 328) — #35464's gaining shapes are MAD's own (the
  260-row `hc_*_down_inject` projection, the 2–8-column verify GEMVs, the width-4 `ssm_conv`), but
  on a backend MAD does not share and prefill-side (+24.5 % pp512, +2.2 % tg128); MAD carries the
  narrow shapes as hand-written fixed-shape kernels already. The per-shape census rule stands,
  restated from the Adreno side.
- **The CPU SVE tail fix** (item 329) — #35875's whole-vector `ssm_scan` stores past `d_state` have
  no MAD counterpart: GDN state 128 is a multiple of any vector length (no tail), and MAD has no
  CPU path. The fixed-shape specialisations are why the class has no MAD surface.
- **The standing lead moved on downloads only** (item 330) — DSpine2 7,457 → 7,904 with
  lastModified unmoved and the file list still safetensors-only: the fifteenth GGUF-less pass, and
  the first download-only move. Item 158's blocker and its 362–425 tok/s projection stand.
- **The batch and the nulls** (item 331) — NInferno unmoved in-window; the HF papers' re-appearing
  titles all tallied (items 249/242/251 + DESA/Looped WSP); the arXiv RSS flaked twice more;
  stew675/Crimson null as standing; DDG's returned band is the shipped MTP family and the
  expert-parallel-communication family MAD does not carry. Nothing in the window reaches 600.

**Why no code shipped**: the window's headline is a crash-form sighting on an architecture MAD does
not carry (landing as a patch design requirement, not a change), and the rest is families MAD does
not carry or already carries; no safe decode-round lever appeared. The 600 goal's arithmetic stands
as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is
untouched, and only this session's files were committed.# PROGRESS — 2026-12-25 session: fifty-seventh web pass — NInferno #1789 takes Qwen4's 160M-row Engram table out of every file's bits-per-weight count and reads split GGUFs whole (the registry/planning family MAD does not carry — one local UD-IQ4_XS GGUF, no plan, no auto-start — and the host-resident table itself rides the declined offload family); #1788 cuts the prefix-cache digest 41 → 3 ns a token and a 211K-token turn's first token 43 → 28 ms (the host-side TTFT family of item 311's line — MAD's single stream has no queue for a digest to stall); #1786 extends Volta tensor-core tiles to all twenty block formats while stating its invariant outright ("a token's bytes stay the same at every width of a call") — an outside example of the shape-invariance invariant enforced by design, landing as a status line on patches/draft-tree-r3.md beside the three violation sightings; llama.cpp #35874's JSON-schema type-array grammar conversion duplicating nested schemas into 2^n branches (host-side grammar — MAD's native.rs path is linear, item 246's reading stands); DSpine2 unmoved since the fifty-sixth pass's read — fourteenth GGUF-less pass, file list still safetensors-only, item 158's blocker and its 362–425 tok/s projection stand; arXiv RSS empty (thirty-second flake); nulls: 2KB Token, ReSink, DESA, Polyphase re-appear (standing items), stew675/rdna-boosts still 404s (seventh pass), b-tag line unmoved (b10673), r632 stands as newest release, Crimson unmoved (26954af), DDG's band all below MAD's or already tallied (Theblackcat98 = item 41) — docs + one patch status line, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-seventh pass ran on the
window ≈12:30→13:00 UTC 12-25: the Brontir/NInferno issue list (#1786–#1789 updated in-window, with
#1789/#1788/#1786 read in full), the llama.cpp issue/PR list updated in-window (#35874 read in
full), the stew675 release API (empty list; the tag line is unmoved at b10673, so r632 stands as
newest) and the stew675/rdna-boosts API (still 404s — seventh pass), the HF daily-papers API (50
entries) and the DSpine2 model API (model + file tree), the arXiv RSS (892 bytes, zero items — the
thirty-second flake), DDG (one query, returned), plus local reads: `git fetch crimson` (head unmoved
at `26954af`), and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the
fifty-seventh pass (items 320–325).

## Result: no engine code changed; one patch status line

- **The registry/planning family priced from outside a third time** (item 320) — #1789 removes
  Qwen4's Engram table (160M rows, 10.7–20.3 GiB, host-resident) from every bits-per-weight count
  and reads split GGUFs whole; the automatic-start pricing jumps 55 → 142 tok/s on a 4090 at C4.
  MAD carries no plan, no registry and no auto-start, and the host-resident table is the declined
  offload family; the transfer is the measurement discipline (an estimate must count what the
  machine does) and the "a file that lists no layer is no model" validation shape.
- **The host-side TTFT family's second price** (item 321) — #1788's single-product digest lane
  (41 → 3 ns a token) takes a 211K-token turn's first token from 43 to 28 ms; the stall it removes
  is a queue MAD does not carry (one engine worker, one queue, one stream), and TTFT is not the 600
  decode goal. Its compare-before-reuse discipline corroborates the cached-state boundary rule.
- **The shape-invariance invariant's first enforcement example** (item 322) — #1786's Volta tiles
  read twenty block formats across four ≤8-column shapes and state "a token's bytes stay the same
  at every width of a call"; the status line lands on `patches/draft-tree-r3.md` beside #1772's and
  #35693's violation sightings. No new gate — the existing one is now also priced from the enforcing
  side. Their whole-file compile (10–30 registers a thread) is one more outside price of the
  register-pressure rule `patches/rdna3-few-waves-occupancy.md`'s census carries.
- **The grammar-conversion blowup** (item 323) — #35874's `type`-array duplication builds ~2^n
  branches past a depth-only guard; host-side, and MAD's template path is a linear walk
  (`native.rs`, item 246's reading stands). #32891 (registry), #35870 (tallied) and #35866 (SYCL)
  are batch.
- **The standing lead did not move** (item 324) — DSpine2 is unchanged from the fifty-sixth pass's
  read (lastModified 12-25 12:24 UTC, downloads 7,457, safetensors-only): the fourteenth GGUF-less
  pass with no in-window move at all. Item 158's blocker stands; its projection (362–425 tok/s at
  face value) still does not reach 600.
- **The batch and the nulls** (item 325) — stew675: rdna-boosts still 404s, tag line unmoved at
  b10673; Crimson unmoved (item 277's merge queue stands); DDG's band is Theblackcat98 (item 41's
  record, 144–194 tok/s), two low-band workspaces, and a 3090 MTP post corroborating the closed
  family. Nothing in the window reaches 600.

**Why no code shipped**: the window's batch is three pricings of families MAD does not carry and
one enforcement example of an invariant MAD already enforces; no safe decode-round lever appeared.
The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round)
and the plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2
step-3 A/B on the card list behind them). The serving route stayed up and the card was not touched;
the only build command run was `cargo check --workspace` (green). The pre-existing dirty worktree
(the Glimmer MG4 session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-sixth web pass — llama.cpp #35873 frees a taken-over slot before retrying a prompt restore (under --kv-unified a restore meets the previous occupant's cells and #30997's retry only clears idle slots — 41K-token chat 26.9 s → 1.4 s with the fix) — the eighth sighting of the boundary-sensitive cached-state class, landing as a status line on patches/mtp-draft-kv-window.md beside the seventh, with MAD's multi-slot axis absent by construction (one worker, one queue, one stream); NInferno #1781 prices a token by its layer visits in the plan's speed estimate (Inkling 2: 48 visits over 24 layers, planned 320.7 → 116.8 vs measured 115.1 on an RTX 4090 — the route-selecting-plan family MAD does not carry, planned-over-measured within 1.01–1.13 on eight of ten boards, corroborating the measurement discipline); NInferno #1782 reports a self-calling chat-template macro crashing their server (stack overflow, exit 139) and MAD's counterpart checked locally has no crash surface — crates/template runs GGUF templates through minijinja 2, which enforces its own recursion limits and answers with an error, and MAD's Effort contract already matches llama-server's (#1784); Trees from Marginals (arXiv:2607.06763v4) enters the R3 reading list as the drafter-architecture line; DSpine2's lastModified moves in-window (12-22 → 12-25 12:24 UTC) but downloads are unmoved at 7,457 and the file list is still safetensors-only — the thirteenth GGUF-less pass, a metadata-only move; nulls: 2KB Token, DESA, ReSink, Rivus, PlateauTree re-appear (standing items), PSA/Godwit decline on the VRAM-resident/model-change rules, NumericBridge corroborates the parity class from the NPU side, stew675/rdna-boosts still 404s (sixth pass), b-tag line unmoved (b10673), Crimson unmoved (26954af) — docs + one patch status line, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-sixth pass ran on the
window ≈12:00→12:30 UTC 12-25: the Brontir/NInferno issue list (#1781–#1785, with #1781/#1782
read in full), the llama.cpp issue/PR list updated in-window (#35873 read in full), the stew675
release API (nothing newer than r632) and rdna-boosts API (still 404s), the HF daily-papers API
(50) and the DSpine2 model API, the arXiv RSS (393 items — returned after the fifty-fifth pass's
zero-byte flake), DDG (two queries), plus local reads: `git fetch crimson` (head unmoved at
`26954af`), the llama.cpp b-tag line (unmoved at b10673), MAD's own template crate for the #1782/
#1784 questions, and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the
fifty-sixth pass (items 314–319); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch status line

- **The eighth sighting of the cached-state boundary class** (item 314) — #35873's restore meets
  the previous slot occupant's cells and must learn to clear a taken-over slot; the sighting
  lands as a design-requirement status line on `patches/mtp-draft-kv-window.md` beside the
  seventh, with the rule now eight outside prices. MAD's multi-slot axis is absent by construction.
- **The plan-estimator family priced from outside** (item 315) — #1781's revisit-share estimate
  has no MAD counterpart (no plan, no estimator), and its planned-over-measured table (1.01–1.13
  with thermal counters unmoved) is the round-referee discipline's latest outside price.
- **The template-crash class checked locally** (item 316) — minijinja refuses deep recursion with
  an error, so MAD has no exit-139 surface to cap; #1784's effort contract is already MAD's.
- **Trees from Marginals** (item 317) — recorded on the R3 re-cut reading list (acceptance at deep
  draft positions is the plateau patch's concern); no patch change.
- **The DSpine2 delta and the batch** (items 318/319) — the in-window lastModified move is
  metadata-only (thirteenth GGUF-less pass); every null keeps every standing item standing.

**Why no code shipped**: the window's headline is a class MAD gates from inside, the transfers
land as a patch status line and a reading-list entry, and the rest is no-counterpart batch or
nulls. The plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2
step-3 A/B on the card list behind them). The serving route stayed up and the card was not
touched; the only build command run was `cargo check --workspace` (green). The pre-existing dirty
worktree (the Glimmer MG4 session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-fifth web pass — stew675 releases twice in-window: r631 (PR #634) fixes the KV-window slot restore (a restore maps the whole restored extent into fresh VRAM instead of sliding the window, so at the VRAM limit it is refused and the restored sequence answers differently — the seventh sighting of the boundary-sensitive cached-state class, landing as a status line on patches/mtp-draft-kv-window.md beside the pending Crimson #25 read) and r632 (PR #637) caps the pipeline staging depth against live free-VRAM headroom (offload family, declined); NInferno #1779 closes #1764's fixed-reserve class on MAD's exact model prefill-side (chunked MTP stem, all six reserves gone — no MAD counterpart) and carries a format-awareness find (the MTP block's mixer borrowing the trunk's form at Q4_K-under-Q8_0) as a parity-check note for MAD's mtp-q4k block; NInferno #1561 (closed in-window) serves the oracle depth table on MAD's model — best depth falls with load, fixed-default regret ≤ 3.8 % and 0.1 % at C1, MAD's single-stream cell — corroborating the closed I1/S3 fixed-depth family; llama.cpp #35693 reports CPU flash attention answering differently at temp 0 by thread count (split-KV slices regroup with -t; fixed 256-row slices restore identity) — the third and fourth outside sighting of the shape-invariance class, landing as a status line on patches/draft-tree-r3.md; DrBoria's gist band-prices the same engine lineage (pre-rename, 36ccb52) at 376.7 t/s on fully predictable text / 330 default / 163 spec-0 on an XTX — 2.65 ms/token at 100 % acceptance, the round shape item 162 priced, the spread acceptance not kernel speed; nulls: 2KB Token and DESA re-appear, DSpine2 still GGUF-less (twelfth pass), arXiv empty (thirtieth flake), stew675/rdna-boosts still 404s (fifth pass), b-tag line unmoved (b10673), Crimson unmoved (26954af), the offload family keeps declining on the VRAM-resident rule — docs + two patch status lines, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-fifth pass ran on the
window ≈11:30→12:00 UTC 12-25: the stew675 APIs (r631/r632 read in full via the tag API and
WORKLOG.md), the Brontir/NInferno issue list (#1758–#1780, with #1779/#1561/#1780 read in full),
the llama.cpp issue/PR list updated in-window (#35693 read in full), the HF daily-papers API
(50) and the DSpine2 model API, the arXiv RSS (892 bytes, zero items — the thirtieth flake), DDG
(one query), plus local reads: `git fetch crimson` (head unmoved at `26954af`), the engine's
checkpoint/seat/tier and template surfaces for the two transfer questions, and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the fifty-fifth pass (items
308–313); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; two patch status lines

- **The seventh sighting of the cached-state boundary class** (item 308) — stew675's own
  restore path (r631/#634) needed the lesson #635 and tessera #4473 priced: a path that writes
  or restores into a windowed/cached state must define its own boundary arithmetic (slide,
  fence, reserve, or invalidate). MAD's ckpt park/ahead and seat fork have no windowed slot
  restore today, so the sighting lands as a design-requirement status line on
  `patches/mtp-draft-kv-window.md`, beside the pending Crimson #25 restore read.
- **The format-awareness find** (item 309) — #1779's MTP-block mixer borrowing the trunk head
  mixer's scratch at Q4_K-under-Q8_0 is a parity question on MAD's own mtp-q4k block, recorded
  as a check for the next parity session; any kernel arithmetic change is the parity gate's
  family, not a web-pass lever.
- **The closed family corroborated** (item 310) — #1561's oracle depth table puts MAD's
  single-stream fixed depth at 0.1 % regret at C1 (their C1 cell); the depth-vs-load rows are
  the auto-routing family MAD does not carry.
- **The invariance class, third and fourth sighting** (item 312) — #35693's thread-count-dependent
  CPU flash attention lands as a status line on `patches/draft-tree-r3.md` beside #1772's; MAD's
  fixed-shape kernels and bit-gates are unchanged.
- **The batch and the nulls** (items 311/313) — #1780's template interpreter is host-side TTFT
  (against the server/template surface if TTFT ever becomes the target); the gist band-prices the
  same engine lineage at the round shape item 162 priced; every null keeps every standing item
  standing.

**Why no code shipped**: the window's headline is a class MAD already gates from inside, the
transfers land as patch status lines, and the rest is no-counterpart batch or nulls. The plan
stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on
the card list behind them). The serving route stayed up and the card was not touched; the only
build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-fourth web pass — NInferno #1772 prices the column-invariance class a second time from outside (Inkling 2's attention derives its split count from the call's column count, so a token's bytes move with how many columns carry it — 1–2 of 8 and 10–17 of 70 differing bit-for-bit — breaking alone-vs-beside, prefix-frontier, and verify-round-vs-decode-step identity) and MAD's carry is unchanged (fixed `NUM_COLS`/`TUNE_DELTA` specialisations + the `window_vs_steps`/`mv_cols` bit-gates that catch exactly this class), so the sighting lands as a status line on patches/draft-tree-r3.md beside item 31's gate note; NInferno #1768/#1774 price the board-clock measurement discipline (idle-clock winners kept in 8 of 10 first starts; a tune must measure the rounds a server runs at the board's own clocks with heat re-runs) — the third and fourth outside sightings of the "tests hold no clock" / round-referee rule, recorded against the card list; llama.cpp #35870's six-spot CPU false-sharing audit has no counterpart (one engine worker, one queue, native Vulkan); PlateauTree re-surfaces on the returned arXiv RSS already tallied (item 248); nulls: 2KB Token and DESA re-appear, DSpine2 still GGUF-less (eleventh pass), stew675/rdna-boosts still 404s (fourth pass), Crimson unmoved (26954af), the offload-family keeps declining on the VRAM-resident rule — docs + one patch note, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-fourth pass ran on the
window ≈11:00→11:30 UTC 12-25: the NInferno issue list (#1767–#1776, with #1772/#1768/#1774
read in full), the llama.cpp issue/PR list updated in-window (#35867–#35871, #35870 read in
full), the HF daily-papers API (50) and the DSpine2 model API, the arXiv RSS (39 items —
returned after the fifty-third pass's empty flake), DDG (three queries), plus local reads:
`git fetch crimson` (unmoved), the stew675 APIs (rdna-boosts still 404s), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the fifty-fourth pass (items
303–307); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch status line

- **The column-invariance class, priced a second time** (item 303) — NInferno #1772: an
  attention op whose split count follows the call's columns changes a token's bytes with the
  call shape, and its own reading names the verify-round-vs-decode-step identity R3's
  `window_vs_steps` gate exists to hold. MAD's carry is unchanged — fixed column
  specialisations and the bit-gates — and the sighting lands as a status line on
  `patches/draft-tree-r3.md` beside item 31's gate note. No new gate; the existing one is
  priced from outside.
- **The board-clock measurement discipline** (item 304) — #1768 (wake the board before
  timing; a slower kernel kept in 8 of 10 first starts) and #1774 (a tune must measure the
  rounds a server runs, at the board's own clocks, re-running heat-slowed requests) are the
  third and fourth outside sightings of the "tests hold no clock" / round-referee rule. The
  transfers land on the card-session list: wake/warm the board before the per-shape censuses
  (K11/Z4, the item-18 occupancy census), and re-run thermally-slowed requests in the
  endpoint A/Bs. No protocol change ships without a card session to validate it.
- **The batch and the nulls** (items 305–307) — #35870's false-sharing audit: no counterpart
  on a one-worker, one-queue Vulkan path; PlateauTree/TreeWY re-surface as re-listings of
  tallied records; the in-window NInferno/llama.cpp batch carries nothing past the grammar,
  drafter-selection, off-arch and host-side families already recorded; the offload-family
  papers (SpecPrefetch, 2612.31103, FreeToken #677, Rivus) decline on the standing
  VRAM-resident rule; every null keeps every standing item standing.

The plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2
step-3 A/B on the card list behind them). The serving route stayed up and the card was not
touched; the only build command run was `cargo check --workspace` (green). The pre-existing
dirty worktree (the Glimmer MG4 session's) is untouched, and only this session's files were
committed.

# PROGRESS — 2026-12-25 session: fifty-third web pass — llama.cpp PR #34261 prices the idle-thread-group class on MAD's exact model shapes (spare thread groups in small-K K-quant mat-vec compute other rows; 34.4→17.9 µs on the Q6_K hc projection at K = 256, +4.6 % e2e on an RX 580 with partial offload) — and MAD's hand-written kernels already carry the class (the 256-lane hc-up workgroup walks 64 rows, 16 lanes per row; the expert path is IQ4_XS, the format the PR's own table shows unchanged), so the census rule stands and no code moved; Apple ML Research's expert-coactivation paper (arXiv:2609.22471, +21 % throughput from train-time router choices) is the first outside price of the mechanism behind O2/item 3 — fewer unique experts per verification window — and declines on the standing model-change rule; the llama.cpp v1.2.0 MoE-cache streaming batch and #34096's IQ1/IQ2 dot-MMA are offload-family/format families MAD does not carry; arXiv RSS empties again (twenty-ninth flake); DSpine2 still GGUF-less (tenth pass), stew675/rdna-boosts still 404s (third pass), Crimson unmoved — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fifty-third pass ran on the
window ≈12:00→12:30 UTC 12-25: DDG (three queries), llama.cpp PR #34261 (extracted in full),
the Apple ML Research post plus the arXiv abstract for 2609.22471, the HF daily-papers API (50)
and the DSpine2 model APIs, the arXiv RSS (empty), the stew675 APIs, plus local reads:
`git fetch crimson` (unmoved), a read of MAD's own `xp_hc_up_q6_k.comp` / `hc_up_q6_k.comp` /
`mvd_q8_0.comp` for the idle-group question, and `cargo check --workspace` (green). Findings
are in `docs/IDEAS.md` as the fifty-third pass (items 299–302); the full report is appended to
`docs/PROGRESS.md`.

## Result: no engine code changed; no patch note

- **The idle-thread-group class, priced on MAD's shapes and already carried** (item 299) —
  PR #34261 fixes llama.cpp's generic K-quant mat-vec leaving thread groups idle at K = 512
  (half) and K = 256 (three quarters), by letting spare groups compute other rows of the same
  workgroup. MAD's `xp_hc_up_q6_k.comp` already assigns 16 lanes per row inside a 256-lane
  workgroup that walks 64 rows — no idle groups — and the gaining formats (Q2_K–Q6_K) are not
  what MAD ships (experts are UD-IQ4_XS; the PR's own table shows IQ4_XS unchanged). The
  transfer is the guard: no new kernel ships a row-per-group form at small K without the
  K11/Z4-style per-shape census.
- **The coactivation mechanism, priced from the training side** (item 300) — Apple's routers
  trained for high expert coactivation cut distinct experts per verification window and win
  +21 % throughput at on-par accuracy. That is the mechanism behind item 3's open per-window
  question and O2's bar, but it is a train-time router change — the model-change family the KL
  gate owns; MAD serves released weights. Recorded as corroboration of the heat census
  (top-32/layer 47 %, neighbour Jaccard 0.016–0.123), declined like every model change.
- **The batch and the nulls** (items 301–302) — v1.2.0's expert-streaming/MoE-cache work and
  #34096's IQ1/IQ2 int-dot are offload-family and formats MAD does not carry; 2KB Token and
  DESA re-appear (standing declines); arXiv RSS empty (twenty-ninth flake); DSpine2 GGUF-less
  (tenth pass, downloads unmoved); stew675/rdna-boosts 404s (third pass); Crimson unmoved
  (`26954af`); the DDG band-pricing returned only below-band or offload cells, including a
  third sighting of Theblackcat98's bespoke workspace under a new owner; the wpnews Vulkan
  profiling gains are prefill-side, not the decode round.

**Why no code shipped**: the window's headline class is already carried by MAD's kernels, the
coactivation lever is a model change the KL gate owns, and everything else is offload-family or
a null. The plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the
I2 step-3 A/B on the card list behind them). The serving route stayed up and the card was not
touched; the only build command run was `cargo check --workspace` (green). The pre-existing
dirty worktree (the Glimmer MG4 session's) is untouched, and only this session's files were
committed.

# PROGRESS — 2026-12-25 session: fifty-second web pass — DSpine2's first third-party close-read (OrcaRouter post): the checkpoint is real (608.7 M params, Apache 2.0, 1.22 GB, uploaded 12-17) but still safetensors-only and GGUF-less (ninth pass), the 4.02-vs-2.50 acceptance claim is vendor-measured with no error bars and no independent reproduction, and the zero-draft-KV/CLSM design is recorded as the external shape of the draft-KV-window family, not a lever; NInferno #1764 prices the fixed-workspace-reserve demotion class on MAD's exact model shape — the MTP block's input projection loses its tile route from 410-token chunks, 1.7–2.3× on that call but under 1 % of prompt-read time, prefill-side on a route-selecting engine MAD does not carry; tessera #4473's staged-write fence fix is the sixth sighting of the boundary-sensitive cached-state class and lands as a status note on patches/mtp-draft-kv-window.md; the arXiv RSS returns after twenty-eight empty flakes with one training-side model-change paper (declined family); Crimson unmoved (26954af), stew675/rdna-boosts still 404 (second pass) — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fifty-second pass ran on the
window ≈10:00→10:30 UTC 12-25: the Brontir/NInferno issue list (#1763–#1764 read in full),
kindlingai/tessera (#4471–#4474), the llama.cpp issue/PR list updated in-window (#35864–#35866),
the stew675 release and tag APIs, the HF daily-papers API (50) and the DSpine2 model APIs, the
OrcaRouter DSpine2 post (extracted in full), the arXiv RSS (208 items — the flake streak ends at
twenty-eight) plus one arXiv API hit, DDG (three queries), the extra2byte/qwen4-fast README, plus
local reads: `git fetch crimson` (unmoved), a workspace-reserve census of MAD's budget/scratch path,
and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the fifty-second pass
(items 294–298); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch-note status line

- **DSpine2, read honestly from outside** (item 294) — the first third-party description of Tencent's
  `Qwen4-35B-A3B-DSpine2-b8`. The acceptance claim (4.02 vs the native MTP head's 2.50) is
  vendor-measured on a suite not yet shipped, with no error bars and no wall-clock; the GGUF
  blocker (item 158) stands for the ninth pass (nine files, one safetensors, SGLang-plugin recipe
  only). The zero-draft-KV/CLSM design is recorded as the external shape of the draft-KV-window
  family — a drafter borrowing the target's cache — not a MAD lever.
- **The fixed-reserve demotion class, on MAD's model shape** (item 295) — NInferno #1764: Qwen4's
  MTP block input projection keeps a fixed 8 MB of scratch and loses its tile route from 410-token
  chunks (1.7–2.3× on that call, under 1 % of prompt-read time). MAD carries no route-selecting
  plan to demote inside, and the win is prefill-side while the 600 goal is decode; the transfer is
  their "no warm-up call demoted for want of workspace" invariant as a design requirement.
- **The sixth sighting of the staged-state class** (item 297) — tessera #4473 fences async staged
  uploads and routes bounded-KV slot-bias uploads through the staged path. No MAD counterpart (one
  worker, one queue); the sighting lands as a status-delta note on `patches/mtp-draft-kv-window.md`
  beside the pending Crimson #25 restore read.
- **The batch and the nulls** (item 298) — arXiv returns (208 items) with `Look It Up`
  (arXiv:2612.39962 — training-side, model-change family, declined); llama.cpp's in-window three
  are SYCL/off-arch and a host-side parser skip; qwen4-fast (139 → 312 tok/s on vLLM/RTX 6000 Ada)
  is outside band-pricing built on a declined quant change; stew675/rdna-boosts still 404s;
  Crimson unmoved (`26954af`); 2KB Token and DESA re-appear (standing declines).

The plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3
A/B on the card list behind them). The serving route stayed up and the card was not touched; the
only build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-first web pass — NInferno's companion family grows seven issues inside the window (#1755–#1761) — every one rides a co-resident prefetch kernel and/or captured graphs, the two things MAD's graphless Vulkan path does not carry, with #1757's A3B-drafter cell +0.33 % *slower* as another sighting of the kernel-is-not-faster-until-it-matches rule; the one in-window item on MAD's model shape — #1759's DRAM-trip-free MoE routing at 1–2 % off a step with Qwen4-35B-A3B cells — prices routing latency from the NVIDIA SIMT side against MAD's own separate route kernels (`moe_route.comp`, `xp_route_grid.comp`), a measurement question below the round noise floor, not a shippable lever; stew675/rdna-boosts disappears as a standing source (repo API 404s this window; the b-tag line on stew675/llama.cpp is unmoved); the int8-coopmat news note declines on the bandwidth arithmetic (int8 reads more bytes per weight than IQ4_XS on a bandwidth-bound decode); DSpine2 still GGUF-less (eighth pass) with Apple-only and Blackwell-only derivatives; Crimson unmoved (26954af) — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fifty-first pass ran on the
window ≈09:30→10:00 UTC 12-25: the Brontir/NInferno issue list (#1755–#1761 all read — seven
issues opened inside the window), kindlingai/tessera (#4466–#4470), the llama.cpp issue/PR list
updated in-window (#35857 read, the rest tallied), the stew675 release and tag APIs, the HF
daily-papers API (50) and model APIs (DSpine2 and its two new derivatives), the arXiv RSS (empty —
twenty-eighth flake), DDG (three queries), one news article extracted, plus local reads:
`git fetch crimson` (head unmoved) and `cargo check --workspace` (green). Findings are in
`docs/IDEAS.md` as the fifty-first pass (items 289–293); the full report is appended to
`docs/PROGRESS.md`.

## Result: no engine code changed; no patch note

- **The companion family's busiest half-hour, on the two things MAD does not carry** (item 289) —
  #1756 (companion told the experts' read volume, trial on neighbouring rounds), #1757 (int8 ring
  tile fed past eight tokens; the A3B cell +0.33 % slower), #1760 (DFlash round graph cut at a
  seam so the companion rides both halves) — all ride a co-resident prefetch kernel and/or
  captured graphs; MAD has neither, so the class stays closed from the outside a third time.
  #1756's trial-stability detail corroborates MAD's round-referee method rule.
- **#1759 prices routing latency against MAD's own route kernels** (item 290) — 1–2 % off a step
  from DRAM-trip-free MoE routing, byte-identical answers, ≈0.2 % on their own A3B cells; MAD
  carries separate route kernels, so the class is a measurement question, not
  absent-by-construction — but the mechanism is NVIDIA SIMT code-fetch locality and launch
  merging, below MAD's round noise floor. Recorded; card-list question only, behind R3.
- **stew675/rdna-boosts leaves the standing-source list** (item 291) — the repo API 404s this
  window where two passes ago it read healthy with r630 newest; the b-tag lineage behind
  `patches/rdna3-few-waves-occupancy.md` is unaffected.
- **tessera and llama.cpp in-window** (item 292) — all CUDA/Blackwell/host-side; #4469's one-pass
  WY GDN prefill is prefill-only and off-arch against the Strata recipe patch's close; #35857's
  MoE slot timing side channel has no counterpart (one engine worker, one queue, no slot sharing).
- **The batch and the nulls** (item 293) — int8-coopmat declines on the bandwidth arithmetic;
  DSpine2 still GGUF-less (eighth pass), new derivatives Apple-only/Blackwell-only; The 2KB Token
  re-appears (item 249 stands); arXiv empty; DDG's hits are below-band/API/datacenter/offload;
  Crimson unmoved.

**Why no code shipped**: the window's seven fresh issues are the companion family MAD's path has
closed twice already, and the one item that prices MAD's model shape lands below the noise floor
with an off-arch mechanism. Nothing in the window is a safe-now lever; the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is
untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fiftieth web pass — NInferno #1754 re-measures the drafter registry on 32 real-traffic requests and puts a *measured* price on the "tuned on textbook functions" caveat (a block drafter's 9 tokens/round on textbook functions is 4 on ordinary code; the mis-priced choice flipped MTP→DFlash and drafted deeper than pays; +3.8 % mean at one request after the fix, four losing cells each with a named cause) — the auto-routing family MAD does not carry, but the transfer lands on MAD's own gate choices (real workloads, committed tokens in the round) and as a status-delta note on patches/draft-tree-plateau.md (round weighed with tree-beside-chain verification prefers trees); sudoingX/qwen38-mtp's community record prices the confidence-gate rule from the opposite direction ("acceptance is a vanity metric: gating raised it and lowered throughput" on fast cards) — corroborating the closed margins family; vLLM's grammar-forced draft rows have no MAD counterpart (no grammar surface in server/template/agent) — recorded against engine-core commit semantics if a schema-forced toolcall drafter ever grows; the in-window batch (tessera #4465 regression-restore, llama.cpp #35847/#35856/#35859) is plumbing/off-arch; nulls: stew675 r630 still newest, Crimson unmoved (26954af), DSpine2 still GGUF-less (7,457, seventh pass), arXiv empty (twenty-seventh flake), 42 HF papers with no lever — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fiftieth pass ran on the
window ≈09:00→09:30 UTC 12-25: the Brontir/NInferno issue list (#1754 read full — opened in-window;
#1746/#1747/#1749/#1750/#1752/#1753 tallied or re-read), the llama.cpp issue/PR list updated
in-window (#35847, #35296, #35859, #35856 read or tallied), kindlingai/tessera (#4465 read, the
rest tallied), sudoingX/qwen38-mtp (new to the records — README and its seven community rules read),
the vLLM spec-decode docs (the grammar-forced-draft note), the HF daily-papers API (42) and model
APIs (DSpine2), the arXiv API (empty — twenty-seventh flake), DDG (two queries), plus local reads:
`git fetch crimson` (head unmoved), the stew675 release API (r630 still newest) and
`cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the fiftieth pass
(items 284–288); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one `patches/` note

- **NInferno #1754, the registry re-measured on real traffic** (item 284) — the drafter-selection
  start of #1744 priced tokens from a "textbook functions" registry; re-measured on 32 requests of
  the kind people send now (plus tree-beside-chain round weighing and per-expert-row MoE pricing),
  it wins +3.8/+5.2/+1.6 % at one/two/four requests on mean over 40 held-out requests on ten
  boards, with four 4–6 % losers each carrying a named cause. Their Qwen4-35B cell (RTX 4090,
  UD-IQ3_XXS) reads 402 → 403 tok/s — a different card, in MAD's band. The family is auto-routing
  MAD does not carry; the transfer is that the textbook/real-traffic gap now has a measured price
  (9 vs 4 tokens a round flipped a choice) — the same lesson MAD's closures hold from inside (I2's
  per-class widths, S3's unpredictability, item 162's band-spread-is-acceptance reading) and the
  reason the standing gates are real workloads (B7's 5 seeds × 512 tokens) and committed tokens in
  the round (R3's bar). The tree-beside-chain weighting lands as a status-delta note on
  `patches/draft-tree-plateau.md` (gates 4 and 5 of the re-cut design now carry an outside
  corroboration).
- **sudoingX/qwen38-mtp** (item 285) — the community MTP-flag record (53 configs, 40 contributors):
  rule 2 prices the confidence gate from the opposite direction — it helps starved cards, hurts
  fast ones, and on three RTX 5090s the fastest run was ungated ("acceptance is a vanity metric
  there: gating raised it and lowered throughput"). The MTP family is built in MAD (item 1: depth 2,
  margins 0.5/1); the rule corroborates the closed margins/depth family (S3/I1/#1557) and item
  279(b)'s output-identity reading. Their q4_0-KV-for-window-fit is the tiered-cache family MAD
  ships for context fit (T2), not speed; the speed variant stays parked in X.
- **vLLM's grammar-forced draft rows** (item 286) — when a grammar uniquely forces the next token
  sequence, the scheduler plans the forced tokens directly into the draft row. MAD has no grammar
  surface (checked: server/template/agent carry no GBNF/regex path; the closest analogue is the
  toolcall/FWSP structure), and such a feature would target engine-core commit semantics — the
  class the stop-boundary (item 271) and rollback-granularity (item 279b) families own — so it is
  recorded as a family with no counterpart today, patch-design-if-ever.
- **The batch and the nulls** (items 287–288) — tessera #4465 (a perf PR restoring a gate-caught
  regression — the kernel-is-not-faster-until-it-matches rule held from outside), llama.cpp
  #35847 (Nanbeige hybrid-SWA KV export — converter family), #35856 (FreeRKNPU backend — new
  backend note), #35859 (Xe2 MV — off-arch); stew675 r630 still newest; Crimson unmoved (pending
  merge items stand, `wide.rs` first); DSpine2 still GGUF-less (seventh pass); arXiv empty; 42 HF
  papers with no MoE/spec/GDN/KV lever.

**The 600 goal's arithmetic stands as item 162 priced it** and the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list
behind them). No GPU touched, the serving route stayed up, the engine never ran with a model —
the only build command run was `cargo check --workspace` (green) and only this session's files
were committed; the pre-existing dirty worktree (the Glimmer MG4/MG5 session's: `glimmer.rs`,
`glimmer_step.rs`, the images and the run scripts) is untouched.

# PROGRESS — 2026-12-25 session: forty-fifth web pass — the fused-MoE spill class arrives from the opposite direction: llama.cpp #35715 measures a fused RDNA `MOE_GATE_UP` for Qwen4-35B-A3B at 2.5× *slower* than its own two unfused `MUL_MAT_ID_VEC` through register spilling — and MAD's own coopmat expert kernels census at 0 spills, with the fused family prefill-only, so the class closes without a patch; NInferno retracts its depth-4 claim (third closure of the per-request depth family, plus a method rule for I2's bar); Avalon #203 prices the mixed-draft recurrent-state copy at 17 % of decode — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-fifth pass ran on the
window ≈07:30→08:00 UTC 12-25: the llama.cpp issue/PR list in-window (five bodies read full —
#35715 with its bisect table and all 11 comments, #35719, #34718, #33248, #33869/#33843), the
stew675 release API (r630 still newest — no release in this window), the Brontir/NInferno issues
(#1557 with all four comments, #1561), kindlingai/tessera (#2020, #2005), freriadoc/Avalon (#203,
#200), the HF daily papers (50) and model APIs (DSpine2, `qwen4exp`), the arXiv RSS and API (both
empty — seventeenth and eighteenth flakes), the re-surfaced card-class repos (Theblackcat98/
rdna3-qwen4-opt + fork, nerdrx/rdna3-fusions, ROCm/hrx-system, DrBoria's XTX gist) and three DDG
sweeps. Findings are in `docs/IDEAS.md` as the forty-fifth pass (items 257–261); the full report is
appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one measurement requirement recorded beside `patches/`

- **#35715, the fused-MoE register-spill class — closed with a cardless census** (item 257) — on an
  RDNA3-class driver a fused `MOE_GATE_UP` for Qwen4-35B-A3B UD-IQ4_XS costs 40 × ≈6,500 µs where
  the two separate `MUL_MAT_ID_VEC iq4_xs` cost 80 × ≈226 µs: decode 2.5× slower, restored by
  `GGML_VK_DISABLE_FUSION=1`. The mechanism is named in the reporter's pipeline stats — 445 spills /
  936 fills, 718 live registers, 10,669 instructions — and it is register pressure, not subgroup
  geometry (slow at SG = 32/16/8); a split-K patch that removes the spills recovers 1.8×, still short
  of unfused. Instead of leaving this as "measure later", it was answered the same session with
  `tools/shaderstats.sh` (RADV's null winsys, which asserts `RADV_FORCE_FAMILY` is set precisely so
  it cannot open the card). At the shipped shapes, wave32, MAD's coopmat expert kernels:
  **`gemm_expgu_iq4_xs` 192 VGPRs / 8 waves / 0 spilled / 0 scratch / 5,539 instructions / 32,768 B
  LDS**, `gemm_exps_iq4_xs` 168 / 9 / 0 / 0 / 767 / 17,408, `gemm_exp_iq4_xs` 144 / 8 / 0 / 0 / 755 /
  32,768, `gemm_expi_q4_k` 168 / 9 / 0 / 0 / 1,068 / 19,456, `gemm_exp_q4_k` 96 / 8 / 0 / 0 / 759 /
  32,768 — no spills anywhere, against the reporter's 718 live registers and 445 spills. The census
  also corrected two assumptions in this pass's first draft, both in MAD's favour: the fused coopmat
  expert family is **prefill-only** here (the decode round's routed experts are per-row matvecs —
  `mv_q8_0` / `mvd_*`, 96 VGPRs, 0 spills at 1–4 columns — beside separate `swiglu` / `moe_combine`
  dispatches, i.e. the *unfused* side of #35715's comparison, the side that was faster on the
  reporter's device, so there is no decode-side exposure to close), and the one number worth keeping
  is that `gemm_expgu_iq4_xs` sits exactly at the 32 KB workgroup-shared-memory line the records
  price as a halving cliff — a kernel that wins anyway (F13: 86–90 → 62–65 ms per 2,048-token chunk,
  cold prefill 4,587 → 4,857–4,878 tok/s). No new box, no code: the census, the two corrections and
  the standing "a shape that spills is rejected" rule are written into `patches/README.md`, so the
  next fusion proposal (a decode-side gate+up coopmat kernel in stow675 r628/PR #629's shape, say)
  is screened cardlessly before it is ever timed.
- **NInferno #1557 retracted, #1561 priced** (item 258) — the reporter withdraws the "+15 % at depth
  4 on long text" claim: that cell was one 21K request whose output text moves with the verify width,
  so it was the text, not the depth. The real adaptive-depth A/B is −4.1 % on both cards against a
  mis-priced cost model (`kMoeRoutedShare` 0.30 vs a measured ≈0.5), and the served oracle's best
  depth falls with concurrency (3 at C2 → 1 at C8). Third independent closure of the per-request
  depth family (after S3's replay, S5's causal sweep) plus I1's card run; the transferable part is a
  **method rule for I2's `--depth-long` bar** — a single long request is no evidence for a depth, so
  many requests per class or text pinned across arms (B7's 5 seeds × 512 tokens is the shape that
  survives this test).
- **Avalon #203 / #200** (item 259) — a per-draft-token recurrent-state copy costs up to 17 % of
  decode on a mixed-draft round (163 → 136 t/s code, 180 → 153 maths before the `n + 1` states fix).
  MAD's ngram is a selection beside MTP rather than a per-step state copy, so the bug has no
  counterpart here — but the price is recorded against any future "share the rollback window across
  draft sources" idea (stew675 r624/PR #626, item 240) and against `patches/mtp-draft-kv-window.md`'s
  drafter-side arithmetic. #200's host-commit growth is the buffer-sizing class; MAD's host side is
  sized per seat from `budget.rs`, no counterpart found.
- **The bespoke-engines band and the batch** (items 260–261) — Theblackcat98/rdna3-qwen4-opt's
  Wave-2 engine reports 191.75 / 177.95 t/s at 64K on a 7900 XT with a 11.2–11.5 ms T=3 trunk: a
  *longer* round than MAD's 7.8 ms, so its committed-token win is drafter-side — the same reading
  item 162 gives DSpine2. nerdrx/rdna3-fusions' kernel-library-depth thesis ("a weaker RDNA4 card
  outruns an XTX on fusion depth, not silicon") is the RDNA4-fusion family the records decline
  (hipEngine's AGPL rule; item 6's Strata recipe is the one that survived triage and sits in
  `patches/`). ROCm/hrx-system now carries gfx1100 device tests — a status delta on the runtime
  (`research/02`'s "watch, do not depend"), not a kernel lever, and MAD is Vulkan on this card.
  DrBoria's independent 376.7 t/s peak on an XTX with this engine at 262144 is a third machine in
  MAD's band with the same acceptance spread (100 % counting / 84 % code / 54 % prose). In the
  batch: #35719 (the RDNA3 coopmat1 masked-`V` 1-ulp flip and its scalar fallback — a parity
  question MAD's window-vs-steps referee already owns, with a reproducer shape worth copying),
  #34718 (the GEMV family closed twice at K9/N3, plus the detail that a few-row budget must count
  experts-used or the fused path goes 0.60×), #33248 (the offload/host-tier family, declined — items
  191/192/204/211/226), #33869/#33843 (the LoRA-half merge: MAD's `lora::TARGETS` carries no
  `in_proj_qkv` / `in_proj_z` name, so such an adapter is refused loudly at `load_adapter` — the
  honest version of upstream's failure). Nulls: no MoE/spec/GDN/KV lever in 50 HF papers (ReSink
  re-appears, item 242 stands); **DSpine2 still GGUF-less** (7,457 downloads — item 158's blocker
  unchanged since the forty-first pass); the `qwen4exp` search identical to item 251's baseline;
  arXiv empty twice more; no stew675 release in-window; tessera #2020's own verdict ("a per-stream
  depth choice is not worth it at 2+ streams") matches S3/I1 at batch 1.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, with `patches/draft-tree-plateau.md` the
external referee). No GPU touched, the serving route stayed up, the engine never ran with a model —
the only command run was the cardless `tools/shaderstats.sh` census;
`cargo check --workspace --all-targets` is green
(RC 0) and only this session's files were committed — the pre-existing dirty worktree (the Glimmer
MG4 session's: `glimmer.rs`, `glimmer_step.rs`, the two reference Glimmer files and the run scripts)
is untouched. **Repo note for whoever picks it up**: `./check.sh` is red on master before this
session and stays red after it, for two reasons that are not this session's — the dirty
`crates/engine/src/glimmer.rs` (1,197 lines against the 400-line rule, and unformatted) and
`crates/model/src/config.rs` (560 lines, committed, and not in `tools/lint-lines.baseline`, so
`tools/lint-lines.sh` fails at HEAD on it too). Both need their own session: a split, or a baseline
entry.

# PROGRESS — 2026-12-25 session: forty-fourth web pass — stew675 r630 lands with a real fix: fork issue #635's stale KV-stage mirror on spilled-cell writes (a second long prompt answered from the first one's cache) puts a named invalidation requirement into `patches/mtp-draft-kv-window.md` and gives the submission-boundary cached-state class its fifth sighting; #35740 corroborates the Glimmer MG4 order from outside; #35798 prices the recurrent-state-growth hazard class — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-fourth pass ran on the
window ≈07:00→07:30 UTC 12-25: the stew675 release API (r630, published 06:17 UTC — in-window, with
the full r629→r630 compare and issues #633/#635 read), the llama.cpp issue/PR list updated
in-window (bodies read full — #35740, #35798, #35795), the arXiv RSS and API (both 0 bytes —
fifteenth and sixteenth flakes), the HF daily-papers API (50 entries) and the HF model APIs
(DSpine2 still GGUF-less; the `qwen4exp` search unchanged). DDG unblocked after the forty-third
pass's challenge. Findings are in `docs/IDEAS.md` as the forty-fourth pass (items 252–256); the
full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one status line + design requirement into `patches/`

- **stew675 r630 / #635** (item 252) — with `--kv-window` + the overlapped KV stage, a second long
  prompt could be answered from the first one's stale pinned mirror (the mirror is filled when the
  spill boundary advances and never moves back; 21/24 correct where whole-KV gets 24/24 — the wrong
  answers looked normal, and the window arithmetic tested clean while the mirror was wrong). r630's
  fix marks the mirror dirty on writes below the spill boundary. `patches/mtp-draft-kv-window.md`
  gains the status delta and design point 3: **invalidation on overwrite-without-slide is part of
  the design** — prompt switch, re-prefill, checkpoint rollback — with `window_vs_steps` as the
  gate that catches a stale mirror. The failure is the fifth independent sighting of the
  submission-boundary-sensitive cached-state class (after ac44195's radv wedge, #33871's CUDA race,
  r626's graph-capture bug, #35848's Gen9.5 watchdog).
- **#35740** (item 253) — DFlash2 inject/draft arena separation (+3.2–3.6 % on an RTX 3090, zero
  extra VRAM) tested on Muse-Glimmer + the dflash drafter: no MAD counterpart (no graph replay on
  this path), but it corroborates the Glimmer MG4 order — verify window first, then the DFlash-2
  draft — from the outside. Recorded; no code.
- **#35798** (item 254) — plamo2's `ssm_out` input grows with sequence (3e10 at 472 tokens) and
  NaNs under F16/quant weights; the recurrent-state-growth hazard class joins ReSink (item 242) as
  a referee for `patches/gdn-prescale-form.md`. Recorded; no code.
- **#35795** (item 255) — the Glimmer template's `response_format` schema line (0/24 → 24/24):
  schema visibility in the template is what makes field-description-only rules work — a quality-
  gate note for the Glimmer MG6 server guard. Recorded; no code.
- **The batch and the nulls** (item 256) — the in-window llama.cpp remainder touches nothing on the
  decode round; the HF papers carry no MoE/spec/GDN/KV lever; DSpine2 is still GGUF-less (7,457
  downloads, lastModified 12-22 — item 158's blocker stands); DDG re-surfaced only standing
  families; arXiv flaked twice more.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, with `patches/draft-tree-plateau.md`
the external referee). No GPU touched, the serving route stayed up, the engine never ran with a
model; `cargo check --workspace --all-targets` is green (RC 0) and only this session's files were
committed — the pre-existing dirty worktree (the Glimmer MG4 session's) is untouched.

# PROGRESS — 2026-12-25 session: forty-third web pass — PlateauTree (arXiv:2612.40521) prices MAD's R3 tree failure modes from the outside and lands as `patches/draft-tree-plateau.md`; the 2KB-token KV codec prices the trained-compression family against the batch-1 round; #35848 is the fourth sighting of the long-dispatch watchdog class — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-third pass ran on the
window ≈06:30→07:00 UTC 12-25: the stew675 release API (r629 still newest, already priced), the
llama.cpp issue/PR list since 12-24 12:00 (50 entries; five bodies read full — #35847, #35840,
#35827, #35820, #35848), the arXiv `cs.DC` RSS (30 titles; two abstracts read full), the HF
daily-papers API (40 entries) and the HF model APIs (DSpine2, `qwen4exp`). DDG was blocked this
window (202 challenge on both endpoints) — recorded as a null. Findings are in `docs/IDEAS.md` as
the forty-third pass (items 248–251); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one design note into `patches/`

- **PlateauTree** (item 248) — the first external design that answers all three of R3's measured
  failure modes at once (uniform-width acceptance loss, the write-then-repair conversion class,
  the per-branch GDN snapshot blocker), on exactly MAD's architecture family. Batched Ascend/Triton
  numbers, so it does not reopen `--spec-tree` (MAD's own regression, item 233, stands); it lands
  as `patches/draft-tree-plateau.md` with the gate order S5(c) premise → `window_vs_steps` without
  the repair path → the `nv > 512` parity repro → GDN no-snapshot bit-gates → plateau calibration
  → endpoint A/B, default off. Status line added to `patches/draft-tree-r3.md`; row added to
  `patches/README.md`.
- **The batch and the nulls** (items 249–251) — the 2KB Token (trained int4 KV codec) prices the
  compression family against the batch-1 round (batch capacity, not round time); #35848's Gen9.5
  Vulkan watchdog device-lost is the fourth sighting of the long-dispatch class; #35840 confirms
  the qwen4exp multi-stream HC reading; DSpine2 still GGUF-less; the `qwen4exp` HF search's top
  changed (urakozz out, `Lynxpda/micro-qwen4exp` in) — recorded for the next diff; no HF-paper
  lever; DDG blocked.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route
stayed up, the engine never ran with a model; `cargo check --workspace --all-targets` is green
(RC 0) and only this session's files were committed — the pre-existing dirty worktree (the Glimmer
MG4 session's) is untouched.

# PROGRESS — 2026-12-22 session: forty-first web pass — stew675/llama-cpp-rdna-boosts (625★, pushed in-window) joins the standing list: the most active RDNA patch series on exactly MAD's card class and model family, every block in a family MAD already ships or declines; the qwen4exp CUDA IMA thread (#33871) deepens into a drafter-triggered FA-kernel fault — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-first pass ran on the
window ≈02:25→03:25 UTC 12-22: the llama.cpp issue/PR list updated in-window (40 items incl.
#34298, #35484, #35474, #35384, #34165, #35483, #33871, #33780, #35481, #35270), the six new/updated
bodies (full or lead read, incl. all 11 comments of #33871), the standing commit APIs (all
unchanged), the `qwen4exp` search (still urakozz-topped), the HF `DSpine2` search (still
GGUF-less), the arXiv API (0 bytes — twelfth flake) with the direct `cs.DC` listing fallback
(worked, 50 titles), the HF daily papers (no relevant hit) and the DDG sweeps. Findings are in
`docs/IDEAS.md` as the forty-first pass (items 229–231); the full report is appended to
`docs/PROGRESS.md`.

## Result: no engine code changed; one repo joins the standing list

- **stew675/llama-cpp-rdna-boosts** (item 229) — 625 stars, pushed 12-22 01:26 UTC, a 21-block
  RDNA patch series (weekly re-cut onto a pinned llama.cpp base) for gfx1100/1150/1151/1200:
  RDNA-tuned FA, MMB quantized prefill GEMM, k-quant decode, chunked GDN prefill, MoE host tier,
  MTP draft depth, qwen4exp support, streamed KV, APU expert store / host-expert pool, under an
  explicit numerics-assurance mantra. Every family is already priced on MAD's side (single fused
  MTP round; WMMA-prefill family B1/F6/B3; the under-VRAM/offload trade MAD does not make —
  items 1/13/162/191/204/211/226). Its in-flight `wip/kv-window-parity` bug (graph capture
  declined → stage overlap lost) is a third independent sighting of the submission-boundary-
  sensitive long-GPU-work class — next to AR4's radv wedge (closed today, ac44195) and #33871's
  CUDA race.
- **#33871 deepened** (item 230) — the qwen4exp CUDA illegal-access thread: drafter triggers the
  fault, the faulting node is the target model's SWA `FLASH_ATTN_EXT` MMA f16 kernel (head 128,
  verify batch), a race keyed on ubatch size, present on Linux too; #35474's new comment pins the
  kpool crash root cause to `ggml_gallocr_needs_realloc` ignoring graph leafs (fix PR #33921) —
  both re-price the crash family MAD's no-ggml, verify-every-draft path is absent from by
  construction.
- **The batch and nulls** (item 231) — #35484/#35384/#34165/#35270/#34298 and the OpenCL/Adreno/
  convert/server tail touch nothing on the decode round; Spec-MK (arXiv 2612.30452) prices against
  MAD's single fused round and the forbidden persistent-kernel family; arXiv API 0 bytes ×12,
  direct cs.DC listing worked; DSpine2 GGUF-less; qwen4exp search unchanged; every standing repo
  unchanged; DDG re-surfaced only the standing band (Junie expert-caching 167 t/s on a 12 GB card,
  hon6 Strix Halo — both closed families).

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in `patches/draft-tree-r3.md`).
No GPU touched, the serving route stayed up, the engine never ran with a model.

## Addendum 2026-12-22 14:02+14:50 — drafter acceptance sweep: two card cycles, measured, no code changed

The user asked for drafter-acceptance experiments. Two sweeps on the XTX (clocks pinned high, one
card cycle each, `tools/acceptance-sweep.sh` and `tools/acceptance-sweep-tools.sh`, summarized by
`tools/acceptance-summary.py`), commit c171bd4, serve config `--spec 2 --margins 0.5,1`, drift
checks (serve run first and last) agree within 0.3 tok/s in both.

**Run 1 — prose/code (copy/long/reason, `bench/results/acceptance-20261222-140252`):**
`--spec-adaptive`, `CRIMSON_DRAFT_BRIDGE=1` and `--no-suffix` are byte-identical to serve —
adaptive capping only engages with tool region markers and the bridge extends *suffix* proposals,
neither has anything to act on in these workloads. `--mtp-q4k` is noise (−0.5 pp copy, +0.1 reason).
**`--spec-tree` is a regression here**: acceptance 53–58 % vs 74–82 %, med 266–280 vs 301–312 tok/s
(more drafts, 2 618–2 733/row, fewer accepted) — the R3 tree draft stays a draft until its plan
(`patches/draft-tree-r3.md`) lands; the current verify path does not pay for itself on prose.

**Run 2 — agentic tool-call replays (qwen-toolcall/patch/memory + multilingual canary,
`bench/results/acceptance-tools-20261222-145021`):** the flags finally fire.
**The serving config beats the automatic default where it matters**: qwen-toolcall med
381.5 tok/s at 90.9 % acceptance (`--spec 2 --margins 0.5,1`) vs 346.0 at 73.4 % (auto depth ≤3,
margins 0.5,1,2) — **+10 % on tool-call decode**. `--spec-adaptive` on top of serve changes nothing
(90.9 %, 381.5 — identical counts), and `--spec 3 --margins 0.5,1,2 --spec-adaptive` is a hair
below serve (89.1 %, 379.3). On patch/memory/multilingual all configs sit within noise.

**Recommendation:** agentic/tool serving should pass `--spec 2 --margins 0.5,1` explicitly (the
auto XTX selection's depth-3 default costs 17 pp acceptance inside tool regions); prose routes keep
the default; `--spec-tree` stays off. No engine code changed; both sweep scripts and their
metadata are tracked, their JSONL rows stay local per the repo's data-file rule.

## Addendum 2026-12-22 17:03 — code-and-docs speed review recorded; nothing else done

The user asked for a speed-improvement analysis of the engine code and
documentation, then confirmed: record the review in the ideas and progress
files, and do nothing else. Done, and only that: no engine code changed, no
GPU touched (no `tools/card-cycle.sh`), no build, no commit, no push. HEAD
remains `9f98fce`; the pre-existing dirty worktree is untouched.

The review (full text in `docs/IDEAS.md`, items 232–234, "Code-and-docs
review, 2026-12-22") establishes:

- **600 is a committed-tokens problem.** Round 7.79 ms carrying 2.48 committed
  tokens ⇒ 600 needs ≈4.7 committed tokens in the same round (item 162).
  `trunk_wait` is ≈90 % of the round; the host gap is ~0.11 ms/token, so host
  work is not the main lever.
- **The standing plan "R3 tree → S5(c)" is stale.** R3's P4 A/B is −3.6…−10.2 %
  with a long-parity bug at `nv > 512` (`patches/draft-tree-r3.md`, ship
  decision: default off, closed); the GDN fusion set is closed, measured flat
  (`patches/gdn-fusion-strata-0007.md`). Depth 3 on `long` (−6 %),
  `--spec-adaptive`, `--spec-tree`, expert caching/host offload and
  persistent mega-kernels are not re-proposed.
- **Proven lever is configuration, already measured**: `--spec 2 --margins
  0.5,1` gives +10 % on tool-call decode (381.5 vs 346.0 tok/s, acceptance
  90.9 % vs 73.4 %); prose keeps the default. `tools/draft-table.py
  --verify-cost` and the per-window expert log already exist for S5(c).
- **Ranked next work**: (1) S5(c) `trunk_wait` profile by kernel on short
  contexts before any kernel work; (2) DSpine2 via CPU-reference replay
  (`examples/dflash_taps` / `examples/dflash_replay`) before any GGUF or GPU
  work; (3) ReAnchor/Graft research; (4) premise-checked kernel micro-work
  (2-column HC mixer, Q5_K/Q4_K shared sums) against the current fused code;
  (5) QSA short-prefix bypass only if S5(c) shows ≳0.2 ms/round indexer share;
  quantization (Q3_K/GSQ-RCO) last, on user decision. Prefill is a
  TTFT/end-to-end lever only.

Awaiting the user's choice of the next step; until then, no code, GPU,
build or push.

## Addendum 2026-12-22 17:06 — Muse Glimmer support plan written; no code

The user asked for a plan for adding Muse Glimmer support to the
MAD-Engine and for it to go into the documentation. Written, and only
written: `todo/2026-12-22-muse-glimmer.md` (MG0–MG8), indexed from
`docs/TODO.md`'s read-first table and recorded as item 235 in
`docs/IDEAS.md`. No engine code changed, no GPU touched, no file pinned,
no commit, no push.

Key point of the plan: Glimmer 1.5-30B (`muse-glimmer`) is a dense,
all-attention 52-layer model (hidden 6656, SWA-2048/global pattern,
head_dim 128, gated attention, logit softcap), not a variant of the
Qwen4 hybrid — `Arch`/`Config::check` and `Weights::from_gguf` are
closed to it today. The plan therefore goes inventory → inspection-only
loader → CPU reference → plain step → verify window (DFlash-2 draft
after parity; SoloSpec a separate spike) → prefill → server guard,
with vision as a separate later milestone and performance work only
after a measured baseline. MG0 must confirm the exact norm and RoPE
metadata from a pinned GGUF header before any coding.

## Addendum 2026-12-22 17:11 — Muse Glimmer MG0 done (host only)

Inventory and pin completed against the local HF cache
(`models--meta-models--Muse-Glimmer-1.5-30B-GGUF`, revision
`916bf4e6737f6e99751310a7d4c569f21da516aa`): main file
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15,686,273,440 B, GGUF v3, 731
tensors, 418× Q4_K + 313× F32, 52 blocks, all shape/type-identical),
plus dflash (1.88 GB, 81 tensors) and mmproj (1.66 GB, 810 tensors)
pinned for MG4/MG7. Header facts recorded in
`todo/2026-12-22-muse-glimmer.md` ("MG0 result"): SWA pattern
39 local / 13 global (global at `(il+1) % 4 == 0`), full 128-dim RoPE
θ 500,000 on local layers only, pre-norms eps 1e-5 / post-norms
eps 1e-8, `attn_q_norm` constant 3.87 / `attn_k_norm` 1.0 (no
`qk_scale_factor` key), logit scale 0.19611613 + tanh softcap 20.0,
gpt2/inkling2 tokenizer, VRAM at 131072 ≈ 15.69 GB weights + 0.97 GB
KV (Q8_0). All four open questions resolved. No engine code, no GPU,
no Qwen4/AREX2 path touched.

## Addendum 2026-12-22 17:25 — Muse Glimmer MG1 done (host only)

Inspection-only loader landed: `Arch::MuseGlimmer` with a dedicated
`from_gguf_glimmer`/`check_glimmer` parser (qwen paths untouched),
`crates/model/src/glimmer.rs` views with Q4_K/F32 enforcement and
tensor-coverage exactness, and a Glimmer branch in CLI `print_config`.
`mad-engine info` now describes the pinned file (52 layers: 39 local
SWA / 13 global, heads 32/2 × 128, window 2048); `model::Weights` and
`quant-check` refuse it. `crates/model/tests/glimmer.rs`: 4 tests green
against the real 15.69 GB file (`MAD_ENGINE_GLIMMER`), clippy + model
tests clean. Tamper tests need a GGUF fixture writer (MG1 follow-up
before MG3). No GPU, no Qwen4/AREX2 path touched.

## Addendum 2026-12-22 17:30 — Muse Glimmer MG2 done (host only)

CPU reference landed: `crates/reference/src/glimmer.rs` (52 attention-only
layers, `Act::F32` oracle / `Act::LlamaCpu` Q8_K + f16-KV emulation),
`tests/glimmer_smoke.rs`, `tests/glimmer_parity.rs`,
`examples/glimmer_generate.rs` (free-running) and
`examples/glimmer_teacher.rs` (teacher-forced top-1/top-2). New
host-only oracle `tools/tensor-dump/tensor-dump-glimmer` built against
`~/ai-models/llama.cpp` (the tree with `inkling2`; the rdna3 build
panics on it), recorded in `build.sh`. Parity vs llama.cpp CPU:
hello KL 9.3e-4, capital 1.4e-3, code 3.1e-3, top-1 agrees, gate
KL < 2.5e-2. Free-running greedy first diverges at step 5, a near-tie
(llama margin 0.051, our argmax = llama's top-2); teacher-forced over
12 steps: 11 exact, 1 near-tie flip, 0 hard misses — the "identical
first 128 tokens" gate is replaced by teacher-forced distribution
parity. `window_start` unit tests pin the 2048 boundary; real-text
crossing is an MG3 snapshot gate (~23 s/token CPU makes a 2049-token
run infeasible). Clippy clean. No GPU, no Qwen4/AREX2 path touched.


## 2026-12-24 02:55 — Glimmer MG3 done (plain step on the card)

`crates/engine/src/glimmer.rs` `GlimmerStep`: one token through the full
52-layer `muse-glimmer` stack on the RX 7900 XTX — Q4_K matvecs,
`Plain` norms/residual adds at vpt 26, F32 K/V cache, new `glim_embed` /
`glim_qk` / `glim_vcache` / `glim_attn` / `glim_head` kernels. Gate
`glimmer_plain_step_matches_reference` (card-cycle 20261224-024909,
rc 0): free-running greedy on the card vs the MG2 CPU reference
teacher-forced on the same tokens — hello / capital / code, 8 generated
tokens each, argmax equal 9/9 everywhere, 0 wrong, worst KL 2.6e-12,
rel-L2 ≤ 1.3e-6, 25.6 ms/token. Layer bisection green for n = 0…52 at
3 reps (KL ~1e-13). Fixed on the way: `ones` heap, per-projection
matvec input length (page fault), the unwritten V cache, the missing
`acc` rescale, two shared-memory races, a Q4_K `mn` high-bit read in
`glim_embed`, missing pipeline barriers between dispatches, and
`glim_attn`'s double `ssum` division (exact at one cell, wrong from the
second). Diagnostics kept as ignored tests, incl. `glimmer_step_positions`
(same tokens both sides + per-layer K/V cache diff). Detached runner
`tools/run-glimmer-mg3-gate.sh` (`MG3_TEST` selects the test). Open:
the 2048-cell SWA boundary needs a ctx > 2048 run (MG4/MG5). Qwen4 and
AREX2 paths untouched.

## 2026-12-25 06:00 — forty-second web pass (wide window 12-22→12-25): stew675 r618–r628 priced block by block, one new drafter-side lead into `patches/`, #32771 merged upstream, ReSink recorded against the eviction family — no engine code changed, no GPU touched

The user asked for a fresh survey against the 600 tok/s goal for Qwen4-35B-A3B. The pass ran on
the wide window ≈03:25 UTC 12-22 → 06:00 UTC 12-25 (the Glimmer MG3–MG4 sessions occupied most of
it): the stew675/llama-cpp-rdna-boosts commit API (r618–r628, eleven releases on 12-24 alone, every
release message read), the llama.cpp issue/PR lists updated in-window (#32771's merge, plus the
#35848/#35845/#35844/#35846/#34851/#35794/#35800/#35847 batch), the HF daily papers (ReSink), the
arXiv API (0 bytes twice — thirteenth/fourteenth flakes; the direct id_list fetch of 2612.32186
worked, abstract read), and three DDG sweeps (the Qwen4-35B-A3B speed band, RDNA3+MTP, standing
repos). Findings are in `docs/IDEAS.md` as the forty-second pass (items 240–243).

## Result: no engine code changed; one design note, one status update, one recorded constraint

- **stew675 r618–r628** (item 240) — the 12-24 burst on exactly MAD's card class. The one lead MAD
  does not already ship or decline is **r626/PR #632, the qwen4exp sparse-MTP draft KV window**:
  bounding the drafter's KV view by a window. It changes what the drafter sees, so it is
  engine-core by MAD's own rules and lands as **`patches/mtp-draft-kv-window.md`** — design only,
  with a premise check first (`round_profile` drafter share at 80K/128K/240K; if the drafter's
  share is inside noise the box closes there), then the draft-distribution KL/top-1 report,
  `spec_equals_plain`, endpoint A/B, default off. The rest of the burst is closed families:
  r624's ngram rollback-window share (mixed-draft semantics, engine-core, same patch family),
  r625's gfx1100 Q8_0 verify-width rows (MAD's own `attn_topk_wide1/2`/`pf_attn_q8` family,
  card-gated kernel work under the standing open lever), r628's non-identity gate+up+GLU fusion
  with independent gate_ids (MAD ships fused gate+up; Qwen4-35B-A3B has no independent gate_ids),
  r627's arena/fit/offload balance (the under-VRAM trade MAD declines), r621's RDNA3.5 MXFP4
  (n/a on gfx1100), r623's MTP-vocab subset (a drafter-vocab decision, not a round-time lever),
  r622's graph-cache retention (no graph replay on MAD's path).
- **#32771 merged upstream** (item 241) — the stop-boundary class of item 223 is no longer an
  upstream PR in flight; MAD's `patches/mid-draft-stop-trim.md` design and gates are unchanged
  and still open. Its status line records the merge.
- **ReSink** (arXiv:2612.32186, item 242) — hybrid LLMs that evict KV under retained recurrent
  state fall into repetition loops; training-free boundary re-evaluation as the fix. Speed-side
  n/a (MAD does not evict); recorded as the **referee any future eviction/compaction idea must
  pass**, against the LW depth boxes, so eviction never re-appears as a "speed" lever.
- **The ecosystem band** (item 243) — n1n 114,662 t/s (batched aggregate, different metric),
  RTX 5090 710 t/s (hardware band, corroborates item 162's arithmetic), RTX 3060 expert-cache and
  Strata-laptop posts (closed families). The 600 goal's arithmetic and the plan (R3 tree → S5(c))
  stand unchanged.

**Why no code shipped**: the window's only new lead changes drafter semantics (patch note), the
merge changes nothing on MAD's side, and ReSink is a constraint, not a lever. The serving route
stayed up, the card was not touched, and the Glimmer MG4 work in the tree is untouched by this
pass. The engine build was checked before commit (docs-only change; `cargo check --workspace`).

## 2026-12-25 06:30 — forty-first web pass (half-hour window after the forty-second): stew675 r629 priced as a pure rebase, DSpine2 (item 158) status-delta'd (orcarouter deep read, SGLang #60854 + vLLM MRv2 draft PRs, still no GGUF), the Glimmer-template near-miss #35808 checked against MAD's own linear template code — no engine code changed, no GPU touched

The user asked for a fresh survey against the 600 tok/s goal for Qwen4-35B-A3B. The window is the
half-hour after the forty-second pass: the stew675 release API (r629, published 05:10 UTC 12-25,
plus the full r628→r629 compare — all 14 commit messages read), the llama.cpp issue/PR list updated
since 12-24 12:00 (50 entries), the orcarouter.ai DSpine2 deep read (full article), the HF repo API
and DSpine2 model search, the HF daily papers 12-24/12-25, the arXiv API (empty again) and two DDG
sweeps. Findings are in `docs/IDEAS.md` as the forty-first pass (items 244–247).

## Result: no engine code changed; three status lines, one checked near-miss

- **stew675 r629** (item 244) — published 50 minutes before the previous pass ended; a pure re-base
  onto fork point `9c6a37dab` carrying HOP-0…HOP-10, no new block content. Every named hop is a
  family MAD already priced: GDN tiling/fusions corroborate open lever 1, the host-resident MoE
  prefetch skip is the declined offload family, shared-expert overlap / GLU-in-place are the fusion
  family MAD ships. Corroboration only.
- **DSpine2** (item 245) — three deltas on item 158's standing lead: the orcarouter deep read
  (names arXiv:2609.36173 / ICLR 2027, gives the paper's measured drafter costs — injection
  ≤0.15 ms/round, head 0.36 ms/round — which refine the +1.6 ms draft-step assumption favourably),
  the draft SGLang PR #60854 and draft vLLM MRv2 PR (upstreaming, not capability), downloads
  4,957→7,457 — and **still no GGUF** (search returns only the original, NVFP4-Infernix and MLX).
  The projection (362–425 tok/s at face value, not 600) and the cheap-first-step order (GGUF
  conversion → CPU replay through `examples/dflash_taps` → only then GPU, with the DFlash2
  claimed-vs-measured precedent as the standing warning) are unchanged.
- **#35808 / the Glimmer template near-miss** (item 246) — upstream llama.cpp's Muse Glimmer 1.5
  chat template had an O(N²) tool_calls lookup; MAD's own path checked: `crates/template/src/
  native.rs` reorders tool calls in one pass (`HashMap` order index + `sort_by_cached_key`), linear,
  no counterpart. The rest of the in-window list (#35833 doc-level, #35844 CPU grammar path,
  #35807/#35805 graph replay MAD does not have) is closed or corroborating.
- **Nulls** (item 247) — HF daily papers 12-24/12-25 carry no MoE/spec/GDN/KV hit (ReSink
  re-appears, already item 242); the arXiv API flaked a fourth pass running; the DDG sweeps
  returned only the standing DSpine2 family.

**Why no code shipped**: the window holds no new lever — a rebase, a status delta on an existing
lead, and a near-miss with no counterpart. The plan stands (**R3 tree → S5(c)**, DSpine2 replay as
the standing drafter-side candidate). The serving route stayed up, the card was not touched, and
the Glimmer MG4 work in the tree is untouched by this pass. The engine build was checked before
commit (docs-only change; `cargo check --workspace`).

## 2026-12-25 08:30 — forty-sixth web pass (window ≈08:00→08:30 UTC 12-25): stew675 wip #636 prices the fewer-waves occupancy-cap family as a bit-identical +6…+11 % win on exactly MAD's card class; a cardless census of MAD's own window kernels shows seven shipped shapes over the 96-VGPR default line and no occupancy/cache surface in MAD's pipeline path — one `patches/` note, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal for Qwen4-35B-A3B. The window is the
half-hour after the forty-fifth pass: the stew675 fork's issue list (#636 read in full — the
fewer-waves compile, #637/#634 bodies, #633/#635 already tallied), the NInferno issue list (#1746
read full, #1742 body, three lifecycle titles), Avalon #157 (full read, all 13 per-change
measurements), llama.cpp #35858 (full read), the Strata v0.2.42 release notes, tessera #4459, the HF
daily-papers API, the HF model APIs (DSpine2, the `qwen4exp` search), the vLLM commit list, the
arXiv RSS/API (empty — nineteenth and twentieth flakes) and two DDG sweeps (202-blocked on both
endpoints — null). Findings are in `docs/IDEAS.md` as the forty-sixth pass (items 262–266).

## Result: no engine code changed; one patch design note, one census, two recorded method rules

- **stew675 wip #636** (item 262) — the first outside pricing of the occupancy-cap family as a
  *winning* lever on exactly MAD's card class: compiling two RDNA3 matmul kernels for fewer waves
  and more registers instead of the driver default (16 waves/SIMD, ≤96 VGPRs) is bit-identical and
  gives **+6…+11 % live decode** on a 7900 XTX with this model family's drafter (best at verify
  widths 9–16). Answered cardlessly against MAD's own kernels this session
  (`tools/shaderstats.sh` + `SHADERSTATS_ASM`, RADV's null winsys — the card was not opened): the
  class is live in MAD's shipped window kernels — `ple_mix_win`, `hc_down_q8_0` (3–4 col),
  `hc_up_q6_k` (4 col), `mvd_q5_k` (4 col), `mvd_q8_0` (4 col) at **192 VGPRs / 8 waves per SIMD**,
  three more at 120–168 / 9–12 — and `crates/gpu/src/exec.rs` creates every pipeline with a null
  cache and **no flags**, so no occupancy or cache surface is exercised at all. The design (a real
  pipeline cache; a flag-gated per-shape cap via `VK_EXT_alternateoccupancy` / the existing wave64
  path / kernel-local restructure; the full gate order ending at the round referee) lands as
  **`patches/rdna3-few-waves-occupancy.md`**, indexed in `patches/README.md`; it joins item 18's
  MI325X knob on the card list behind R3/S5(c) and the I2 step-3 A/B. No tree code — kernel retunes
  move the round and the card is the referee (the 2026-12-19 `256x2` lesson stands).
- **NInferno #1746** (item 263) — the kernel-duel L2-timer artifact (up to 54 µs of misattribution
  per call on large-L2 cards) has no counterpart in MAD's hand-chosen kernels, but it becomes the
  second standing method rule from outside: **the compared rows must differ only in the knob** —
  the gate rule for every offline per-kernel measurement MAD produces (tune/, s5_replay, the census
  above), beside item 258's "a single long request is no depth evidence".
- **Avalon #157** (item 264) — the 13-change rollup priced change by change: the fused-indexer-
  slower finding corroborates the #35715 spill direction from the HIP side; `MOE_F16_SINGLE` is the
  K9/N3-closed GEMV surface; the fill/allocator rows are host-side against MAD's measured 9–27 µs
  loop stall; and the **spec-replay stall fix's shape ("keep the first pass's choices on replay,
  bound the step to one restore") is recorded as a design requirement** for any R3 re-cut's
  commit semantics, beside PlateauTree's referee role.
- **#35858 / Strata 0.2.42 / tessera #4459 / the nulls** (items 265–266) — the BF16-indexer MMA PR
  is the NVIDIA side of MAD's own 4-head indexer path (unchanged there); Strata's deltas are
  other-model and under-VRAM families; tessera's fast_math default is the precision family MAD's
  Rules exclude; **DSpine2 still GGUF-less** (7,457 downloads, unchanged from three prior passes);
  the arXiv listing and DDG were both down again — every standing item stands.

**Why no code shipped**: the window's one new lever is a kernel-retune family whose referee is the
card, so it lands as a patch design with its census and gates; everything else is corroboration, a
method rule, or a null. The serving route stayed up, the card was not touched, and the Glimmer MG4
work in the tree is untouched by this pass. The only command run was `tools/shaderstats.sh` with
`SHADERSTATS_ASM` (cardless by construction). Docs-only change; the engine build was checked before
commit (`cargo check --workspace`).

## 2026-12-25 09:00 — forty-seventh web pass (window ≈08:00→08:30 UTC 12-25): a Crimson-lineage mirror on exactly MAD's card ships an MTP hnorm "full-width fix" — checked against the primary spec (`qwen4exp.cpp:642` per-stream, as `research/01:508` cites) and declined, MAD's kernel and reference already match it; StateTier prices checkpoint compression against MAD's own 66 MB arithmetic (the declined family, corroborated); the Mesa delta is moot on this 27.0.0-devel stack — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The window is the half-hour after the
forty-sixth pass: the two card-class repos the DDG band surfaced (luochenyi2025/AMD-Engine-7900XTX —
README and the full v2 hnorm patch diff read; coutinhomarco/llama.cpp-rdna3 — Waves 1–26 README),
the NInferno issue list (#1638/#1637/#1640/#1633/#1626 bodies read full), Avalon (#192/#150/#148
bodies read full), tessera #2812 (full), the llama.cpp issue/PR lists in-window, the stew675
release+issue pages (r630 still newest), the HF daily-papers and model APIs, the arXiv RSS/API (both
empty — twenty-first and twenty-second flakes), three DDG queries, and two local reads: `vulkaninfo`
(RADV **Mesa 27.0.0-devel** git-874418e5f7) and the spec lines the hnorm question turns on. Findings
are in `docs/IDEAS.md` as the forty-seventh pass (items 267–272); the full report is appended to
`docs/PROGRESS.md`.

## Result: no engine code changed; one near-miss guard recorded, one observation for the next pass

- **The MTP hnorm near-miss (item 267)** — the mirror's `kernels/mtp_in.comp` "fix" rewrites the h
  RMS from per-stream (2048) to full-width (8192) and replaces its reference with a full-width
  version, claiming prefill +16.5 % (with its earlier −23 % claim retracted in its own docs). The
  primary spec says per-stream: `research/01-model-spec.md:508` cites `qwen4exp.cpp:642` —
  `hn[:, s] = rms(h[:, s]) * hnorm[:, s]`, h viewed as `[D, HC]` — and `research/04:267` agrees.
  MAD's `mtp_in.comp` / `pf_mtp_in.comp` and `crates/reference/src/mtp.rs:47–58` already implement
  per-stream and are validated end-to-end. The patch would change draft arithmetic against the spec
  and break reference parity by construction; declined and recorded so it is not mistaken for an
  upstream fix to merge. Its Mesa 26.2.4→26.3.2 A/B (+5.3–8.1 % decode) is moot here — this machine
  runs Mesa 27.0.0-devel — and its `PF_GEMM_AHEAD=4` occupancy regression corroborates item 262 from
  the other direction.
- **StateTier (item 271)** — tessera #2812 (arXiv:2612.07603) prices value-axis INT8 resting
  checkpoints (60 → 15.47 MiB, active slots FP32, error contraction under `0 ≤ gamma < 1`, admission
  floor) against the same 60–66 MiB-a-landmark figure MAD measures (A1). MAD already declined this
  family (TODO.md: "checkpoints are 1.6 GB of 62 GiB — not pursued; reopen with T5 if restore time
  asks"); the outside pricing corroborates the decline, and the two design requirements join the T5
  reopen line. No code, no patch note.
- **The two bespoke forks (items 268–270)** — coutinhomarco's gfx1100 fork lands at 273–305 t/s /
  11.6–12.9 ms steps, below MAD's 310–340 / 7.8 ms on the same card class; its dispatch-reduction
  win is the graph-replay mechanism MAD does not have, its atomic-last-block pattern is not the
  forbidden spin barrier, and its Adaptive-K is the depth family closed a third time. NInferno
  #1638 (GDN fold-across-rounds) is gated "on from 4 streams" and its own 1-stream column is noise —
  MAD is batch-1; #1637/#1640 are NVIDIA-board, multi-stream pricing of families MAD's small-window
  per-row decode does not sit on. All recorded; nothing transfers.
- **Observation for the next pass** — `vulkaninfo` on this machine also shows the driver printing
  "The provided filesystem timestamp for the cache is bogus! Disabling On-disk cache." — RADV's
  on-disk shader cache is disabled here today. Beside item 262 (MAD's pipeline path passes no
  pipeline cache), nothing warms on this machine; steady-state decode is untouched, first-round-
  after-start is where it would show. Recorded, not acted on — it is system state and wants a
  session of its own.

**Why no code shipped**: the window's one headline is a near-miss against the primary spec, the
rest is corroboration of declined or closed families, and the two observations (Mesa moot, disk
cache off) are system state outside the repo's scope. The plan stands unchanged (**R3 tree →
S5(c)**). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is
untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: forty-eighth web pass — NInferno #1752 prices the cooperative-launch stall class against MAD's graphless Vulkan path (no counterpart; the no-second-workload rule is the same lesson held as policy); the forty-seventh pass's RADV cache observation resolves the other way — the on-disk shader cache is enabled and actively written here, leaving only the engine-side pipeline-cache gap (item 262); upstream Crimson moves three commits (#25–#29), priced for a merge session of its own with the `wide.rs` wide-solo-verification change first — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-eighth pass ran on the
window ≈08:00→08:30 UTC 12-25: the Brontir/NInferno issue list (#1752 and #1750 read full), the
kindlingai/tessera list (#4456 and #4461 read, #4463/#4462/#4460 titles), the llama.cpp
issue/PR list updated in-window (seven items — all tallied at prior passes or off-arch), stew675
(release API now reads empty; tags `b10612`/`b10650`/`b10673` — a delta for the next pass),
freriadoc/Avalon (nothing new in-window), the HF daily-papers API (50) and model APIs (DSpine2,
the `qwen4exp` search), the arXiv RSS and API (both empty — twenty-third and twenty-fourth
flakes), DDG (unblocked after two blocked windows — three queries), and local reads: the running
route's `/proc/<pid>/environ`, the Mesa cache-dir write history, `strings` on the installed RADV
library, Mesa main's cache sources at the installed build's commit, flatpak #6309, `git fetch
crimson`, and `cargo check --workspace`. Findings are in `docs/IDEAS.md` as the forty-eighth pass
(items 273–278); the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one standing observation resolved; one pending merge item recorded

- **NInferno #1752, the cooperative-launch stall class — priced, no counterpart** (item 273) — a
  Qwen4 decode graph stood still for 70 ms because `qwen4_ple_post` launched cooperatively (32
  blocks a token, up to every board place) while the `--weight-walk` companion held 9/16 of the
  SMs until the graph ended: the graph waited for the companion, the companion for the graph's end,
  and after the companion gave up at 70 ms the stall returned every other round (the 17th, 51st
  …). The fix refuses any cooperative grid wider than the places the companion leaves and adds a
  host test that forbids other cooperative launches. Every moving part is absent from MAD — no
  decode graph (no replay), no weight-walk companion (VRAM-resident model, per-row decode reads),
  no cooperative *launches* (MAD's "coopmat" kernels use cooperative *matrix* operations, and the
  kernel path has no grid-wide sync — item 13's spin-barrier constraint stands). Two things
  transfer and are recorded: the stall shape is why the no-second-workload rule is a hard rule and
  not a preference, and the test shape — "the tests hold no clock", structural grid assertions
  instead of timed ones — is the third standing test rule from outside, beside item 258's
  single-request rule and item 263's compared-rows rule.
- **NInferno #1750, the prefill wide-tile zero-fill class — ecosystem pricing** (item 274) — the
  wide tile asked for the last unit's whole activation while only the call's own tokens were
  written, so the unwritten columns came from DRAM instead of the just-written bytes' L2; zero-
  filling the unit whole costs ≤48 small CTAs and buys 4–13 % on 40–80-token calls and 2–8 % on
  100–600 across six RTX boards, byte-identical. MAD's prefill is chunked at exactly 2,048 tokens
  and the 600 goal is the decode round (item 162), so there is no lever here; the
  zero-fill-vs-L2-resident detail is one more price on the warm-data-locality family item 262's
  pipeline-cache question belongs to.
- **tessera #4456/#4461/#4463–#4460 — engine plumbing MAD does not carry** (item 275) — the
  work-lane/overlap-lane fence split (CUDA/ROCm; MAD is single-stream, one worker, one queue), the
  TP MoE-router replication (MAD is single-rank; the family closed at item 141's #35158) and the
  CUDA NVFP4/MXFP8/TMA batch. #4461's "replicate the small collective's source instead of
  synchronizing on it" shape is recorded against any future multi-seat idea, and there are none.
- **The RADV cache observation resolves the other way** (item 276) — the forty-seventh pass recorded
  "RADV's on-disk shader cache is disabled here ('bogus filesystem timestamp') … nothing warms on
  this machine". The message does exist in the installed library, but the cache is **enabled and
  actively written**: 530 files since local midnight, 15 since 08:00 local, the newest 09:01 local;
  the running route shares `XDG_CACHE_HOME=/home/sn/.cache` with no disable flag in its environ;
  Mesa's cache sources at the installed build's commit do not carry the string, and the one outside
  hit (flatpak #6309) shows the trigger is a cache dir whose timestamp reads as *future* inside the
  sandbox — a clock-skew shape, not this host's (the top cache dir's mtime is 2025-09-10, past).
  So the driver-side cache works, and the only warming gap left is the engine-side one item 262
  already named — `crates/gpu/src/exec.rs:54` passes no pipeline cache and no flags — which stays a
  card-session candidate under `patches/rdna3-few-waves-occupancy.md`. No system-state change was
  made or is wanted.
- **Upstream Crimson moves, priced for a merge session** (item 277) — `git fetch crimson` brings
  three commits (`ff54b5d..26954af`, all 12-22): the README harness-section removal (README stays
  ours — rule 5, nothing to take); #25's conversation persistence across unloads/restarts (opt-in,
  checkpoints bound to model/device/decoder — non-performance, but it touches **verify-window
  restore semantics**, the class `patches/mtp-draft-kv-window.md` and item 264's spec-replay fix
  own, so its "preserve the accepted verify window on restore" claim needs a read against MAD's
  checkpoint-cache rollback before a merge); and #27–29's Q8_0 host embeddings (the residency
  family MAD declines — VRAM-resident whole), **wide solo verification** on eligible text requests
  with two slots or a loaded projector (`decode/wide.rs` +158 lines — performance-affecting, rule
  2, and its gate includes MAD's running route: `--mmproj` is on the cmdline), and the zero-budget
  prompt finalization (server admission). The merge is its own gated session per CLAUDE.md's
  mechanics (scratch worktree, `cargo check --workspace` + `./check.sh` green before commit) — not
  this docs pass; `wide.rs` is recorded as the first piece a merge session reads.
- **The batch and the nulls** (item 278) — llama.cpp in-window: #35770/#35860/#33869/#32194/#35219/
  #33248 all tallied or off-arch, #35857 already priced; Avalon quiet in-window; stew675's release
  API now reads empty where r630 was newest (tags `b10612`/`b10650`/`b10673` — a delta for the next
  pass to verify); DSpine2 still GGUF-less at 7,457 downloads (item 158's blocker stands, fifth
  pass); `qwen4exp` search unchanged; 50 HF daily papers with no MoE/spec/GDN/KV lever (ReSink and
  Polyphase re-appear — items 242/272 stand); arXiv empty twice more; DDG unblocked — DrBoria's
  gist (recorded), llamaperf's XTX vanilla lines (214.8/112.6 — item 195's family),
  `phoenixhaxor/exllamav3-rocm` (EXL3 ROCm port, different quant family), Strata #5134 (MTP prefill
  aborts at 50–72k on RDNA3 with a restart loop — the wrapper-crash family whose MAD-side surfaces
  are the tiered K/V cache and the `mtp-draft-kv-window` patch), Strata #8136 (already item 62).

**Why no code shipped**: the window's one headline (#1752) is a stall class MAD's architecture
cannot carry, #1750 and the tessera batch are prefill/plumbing/TP families off the decode lever,
the cache observation closes as a clarification with no system change wanted, and the upstream move
is a merge-session item under the repo's own gated-merge mechanics. The plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is
untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: forty-ninth web pass — SelfRef/llama.cpp-rdna, a same-card-family Vulkan fork new to the records, prices two families MAD touches from outside: KV row padding against power-of-2 channel aliasing is null on gfx1100, and full-checkpoint MTP rollback is rejected at −23 % with a greedy-output change (acceptance up, round loses) — one `patches/` note; NInferno's step-price/drafter-selection law is auto-routing MAD does not carry; the stew675 release-API delta resolves as a wrong-repo reading; Crimson unmoved — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-ninth pass ran on the
window ≈08:30→09:00 UTC 12-25: the Brontir/NInferno issue list (#1753 and #1744 read full, the
rest re-read as updated), kindlingai/tessera (#4464 read full), the llama.cpp issue/PR list
updated in-window (#35861, #35059, #35863, #35862), **stew675** (both repos — releases and tags
read on each), freriadoc/Avalon (#34 read full), the HF daily-papers API (50) and model APIs
(DSpine2, the `qwen4exp` search), the arXiv RSS and API (both empty — twenty-fifth and
twenty-sixth flakes), DDG (two queries returned, one timed out — the SelfRef find arrived through
them), plus local reads: `git fetch crimson` (head unmoved at `26954af`) and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the forty-ninth pass (items 279–283);
the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch design note, two family closures priced from outside

- **SelfRef/llama.cpp-rdna — two closure prices** (item 279) — an RDNA3-only Vulkan fork (7900
  XTX / 7800 XT / Strix Halo, last push 12-06) that no prior pass had tallied. (a) Its opt-in KV
  cache row padding against power-of-2 channel aliasing (`LLAMA_KV_ROW_PAD`) is **measured null on
  gfx1100** and kept as a gfx1151 knob only — the first outside measurement of that family on
  exactly MAD's card generation, and it says there is nothing to win here; the question closes.
  (b) Its "Tried and parked" rejection of "full checkpoints for MTP rollback" is the **first
  outside pricing of the rollback-granularity family**: −23 % prose / −24 % json, the greedy
  output changes on a path supposed to be lossless, and draft acceptance *rises* (53 % vs 44 %)
  while throughput falls — the rollback pays on every accepted token. Beside Crimson #25's
  pending restore-semantics read (item 277), it becomes a design-requirement note on
  `patches/mtp-draft-kv-window.md`: a rollback-path change is a distribution change gated by
  output identity, not by acceptance. (c) The fork's measure-first lesson and its
  silent-CPU-fallback guards (a cut fence definition → `dlopen` failure → 2.7 t/s on CPU with
  correct output) corroborate rules MAD's bench protocol already holds (`--list-devices` before
  results count); MAD is one Rust binary with hard device acquisition, so the undefined-symbol
  half has no counterpart. The ROCmFPx quant family (+33–38 % decode at −4.3 % perplexity on
  Qwen3.8-27B) is the quant-change family MAD declines — a model change the KL gate owns.
- **NInferno #1744 + #1753 — the step-price law family, no counterpart** (item 280) — one
  four-constant law pricing a decode step (matrix + expert prices + launch and state terms over
  SMs × clock) replaces ~140 timing records and picks drafter and depth per request (Qwen3.8-27B
  on an RTX 3090 +18 % at one request; 846 plans reprice, 50 flip MTP→DFlash); #1753 corrects the
  DRAM row-open term (an RTX 4090 gives 144-byte runs 790 GB/s, 288 bytes 932) and the SM clock
  term. MAD is one model, one stream, one fixed depth-2 config hand-tuned on the round — no route
  analyzer, no per-request drafter choice; the family closes as absent. What transfers: their own
  loss row — "the registry promised 4.3 tokens a round … these requests yield 3.6. It had been
  tuned on textbook functions" — is the acceptance-registry caveat MAD's I2/S3 closures already
  hold, and R3's gate keeps counting tokens a round on real workloads; the row-open burst pricing
  joins the read-burst locality family.
- **tessera #4464 — Metal GDN fusion, off-arch** (item 281) — WY-scan parallelisation, fused
  transfer-matrix prep (one dense matmul per chunk in `rec` instead of four) and 4-simdgroup rec
  for Qwen4-35B-A3B + DFlash2 on an M5 Ultra, with MAD's own gate shape (KL vs sequential, greedy
  first-token match counts, zero spills). Metal-only; the GDN-fusion family stays open with
  Strata's recipe (`patches/gdn-fusion-strata-0007.md`) as MAD's one candidate, referee unchanged.
- **The stew675 delta resolves, Crimson unmoved** (item 282) — the b-tags (`b10612`/`b10650`/
  `b10673`) live on **stew675/llama.cpp** (zero releases); the rdna-boosts fork's release API is
  healthy and reads **r630 (12-25 06:17 UTC) as newest** — the same reading the forty-seventh
  pass had; nothing moved, and the forty-eighth pass was reading the wrong repo's tag list.
  `git fetch crimson` reads the same head (`26954af`); the pending merge items (item 277,
  `wide.rs` first) stand unchanged.
- **The batch and the nulls** (item 283) — llama.cpp in-window: #35861 (ggml 2D batch-copy
  overlap-row correctness fix — host-side copy path MAD does not carry), #35059 (Hy4-flash's
  f8_e4m3 PLE tensor fails to load without a scale — the PLE table is a converter-side load
  contract; MAD ships a fixed IQ4_NL PLE shard), #35863/#35862 (host-side/Intel). Avalon #34
  (Windows, 48 GB RAM, model larger than RAM — the declined offload family, Windows-specific);
  salvatoretrimarchi/llama.cpp_build_7900XTX (Qwen3.6-27B at 41.7 t/s on an XTX — below MAD's
  band, different model); IdioticRemi and Theblackcat98 re-surfaced through DDG, both already
  tallied. DSpine2 still GGUF-less (7,457 — sixth pass); arXiv empty twice more; 50 HF papers with
  only The 2KB Token re-appearing (item 249 stands); DDG one timeout.

**Why no code shipped**: the window's two genuinely new facts are closure prices, not levers —
the KV row-padding question closes as null on MAD's card generation, and the rollback-granularity
rejection is a design requirement for the patch notes and the pending Crimson merge read, not a
change to the tree. The step-price law and the Metal fusion are families MAD does not carry or
cannot reach from its single-stream Vulkan path. The plan stands unchanged (**R3 tree → S5(c)**,
with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The serving
route stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is untouched,
and only this session's files were committed.
