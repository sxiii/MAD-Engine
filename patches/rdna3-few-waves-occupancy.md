# rdna3-few-waves-occupancy — a per-shape occupancy cap for the decode window's mat-vec kernels

Status: **design only, not built**. Source: stew675/llama-cpp-rdna-boosts wip issue #636
(`wip/gfx1100-few-waves-r628`, read 2026-12-25, IDEAS.md item 262) plus a cardless census of MAD's
own kernels this session. Gates below; default unchanged; nothing here ships without the round
referee.

## The external evidence

#636 compiles two RDNA3 matmul kernels for **fewer waves per SIMD and more VGPRs** instead of the
compiler default (16 waves/SIMD → ≤96 VGPRs/wave). On a 7900 XTX (gfx1100, ROCm 10.3.0a) with Muse
Glimmer 30B Q4_K + a DFlash drafter: **+6…+11 % live decode**, step times −2…−16 % at widths 1–16
(best at 9–16 columns), bit-identical at every width (all logits, `test-backend-ops` green, same
accepted drafts). Two shape-dependent lessons the reporter states plainly:

1. the best cap depends on how ACO schedules that specific kernel — **the curve is not smooth**, so
   every shape is its own measurement;
2. small matrices are *faster with more waves* — a cap is a per-shape knob, never a global one.

This is the occupancy-cap family the records already carry as open (IDEAS item 18: the MI325X
"one k-unit in flight per wave" knob, +8 % of that engine's 9 %; and the 2026-12-19 `GDN_WIN`
geometry sweep where a kernel-local win lost at the endpoint). #636 is its first pricing on exactly
MAD's card class as a win.

## MAD's exposure, measured cardlessly (2026-12-25, `tools/shaderstats.sh`, RADV null winsys)

The shipped decode-window shapes at wave32, VGPRs / waves per SIMD / scratch:

| kernel (shape) | VGPRs | waves/SIMD | note |
| --- | ---: | ---: | --- |
| `ple_mix_win` | 192 | 8 | |
| `hc_down_q8_0` 1–4 col | 120–192 | 12–8 | 3/4-col at 192 |
| `hc_up_q6_k` 3–4 col | 120–192 | 12–8 | |
| `mvd_q5_k` 3–4 col | 168–192 | 9–8 | |
| `mvd_q8_0` 4 col | 192 | 8 | |
| `mvr_iq4_xs` / `mvr_q4_k` 1 col | 96 | 16 | at the cliff, not over |
| `mv_q8_0` / `mv_q6_k` / `mv_f32` / `mv_bf16` | 48–96 | 16 | |

All 0 spilled, 0 scratch (the forty-fifth pass's census stands). Seven shipped shapes sit **over**
the 96-VGPR default line and are forced to 8–9 waves/SIMD by the allocation; whether ACO's default
choice or a hand cap wins at those shapes is an open question in both directions — #636's curve is
not smooth, and MAD's own K11/Z4 history says a kernel-local retune must still pass the round.

A second, structural fact: `crates/gpu/src/exec.rs` (`Gpu::kernel`) creates every pipeline with
`vk::PipelineCache::null()` and **no create flags at all** — there is no cache (every
`kernel()` call recompiles), no `VK_PIPELINE_CACHE_CHECKSUM`, and no surface for
`VK_EXT_alternateoccupancy`-style caps or `VK_KHR_pipeline_binary` warm-up. The whole mechanism is
unexercised here, not declined.

## The design, if built

1. **A real pipeline cache** (a process-lifetime file or in-memory cache in `Gpu`): cheap,
   independently useful (start-up time, TT section), and a prerequisite for any binary/cap work.
   No behaviour change — the compiled code is the same.
2. **A per-kernel occupancy knob**, flag-gated (suggested env `MAD_ENGINE_OCCUPANCY`, off by
   default), mapping to one of:
   - `VK_EXT_alternateoccupancy` (`VkPhysicalDeviceVulkan11Properties`
     `subgroupSizeControlProperties` + `VkPipelineOccupancyHintEXT`) where RADV exposes it, or
   - shader-side: the existing `subgroup_size` path (`required_subgroup_size` /
     `subgroup_size_control`, already used for wave64 configs) — a wave64 compile of a 192-VGPR
     shape *is* a few-waves compile, and MAD already has the wave64 A/B harness (`window_ab.rs`
     `wave64`/`w64sh` sets), or
   - kernel-local: restructure the register-form walks (`inc/mvr_*_walk.glsl`, the `AHEAD` spec
     constant is the existing precedent — TODO K11) to trade live values for waves.
3. **Gates, in order** (the standing rule set):
   - bit-identity per kernel against the current build (`--activations exact` / the parity harness);
     a register-allocation attribute cannot move arithmetic, but #636 proved the shape, not assumed
     it;
   - the shaderstats census re-run (a capped shape that spills is rejected — the standing rule);
   - the **round referee**: `bench-b7.sh` / the endpoint A/B on the four bar workloads, 5 seeds ×
     512 tokens. The 2026-12-19 lesson governs: a −1.3 % kernel win whose delta cancelled at the
     endpoint ships nothing. The item-263 method rule applies — the compared rows differ only in
     the knob;
   - `spec_equals_plain` unchanged (the cap cannot move the tokens by construction; confirm on one
     workload as I1 did).
4. Bar: ≥ +1 % pooled on at least one workload class to move any default; otherwise the knob stays
   opt-in and the numbers go to TODO K's ledger.

## Why this is not tree code today

Every step past (1) changes what the compiler makes of a kernel the serving round runs, and the
card is the referee. Step (1) alone (the cache) is a safe host-side change but belongs with the
first card session that needs it, so the start-up win has a measurement too. The card list order is
unchanged: R3 tree / S5(c) first, I2 step-3 A/B, then this knob beside item 18's MI325X candidate.
## Status line, 2026-12-25 (sixty-sixth web pass, IDEAS item 369): a profiling instrument for the sweep

`apollosenvy/kernel-anvil` (71 stars, last push 11-22) is a profile-guided kernel optimizer for
AMD/RDNA3: it reads a GGUF, profiles every unique (quant, N, K) GEMV shape on the actual GPU via
a guided Triton sweep, and writes a JSON config llama.cpp loads at startup (2.25× decode claimed
on Qwen3.5-27B, 12 → 27 tok/s on a 7900 XTX — an underfit regime far below MAD's band). MAD does
not carry the runtime kernel-config family (hand-written fixed-shape Vulkan, the per-shape
census), so this is not a lever — but its **method** is the instrument step (2) lacks: #636's own
lesson is that the best cap depends on how ACO schedules that specific kernel and the curve is not
smooth, so every shape is its own measurement; a guided per-shape sweep is exactly how to make
that census affordable across the seven 192-VGPR shipped shapes instead of hand-picking caps. If
the card session opens this knob, the sweep runs under the same gates as any candidate — per-kernel
bit-identity, the shaderstats no-spill rule, then the round referee; the tool's output is a
candidate list, never a verdict. Nothing here changes the patch's design or its gates.

## Status line, 2026-12-25 (seventieth web pass, IDEAS item 384): the family ships upstream — r640, on gfx1100, bit-identical, under the same switch

stew675 **r640** (tag `v20-9c6a37dab-r640`, 21:59 UTC, PR #644 integrated) lands this patch's family
as release practice: `GGML_CUDA_MMQ_FEW_MULTI` (one wide few-row WMMA launch for neighbouring dense
MUL_MATs sharing src1 at 9..16 columns, +6.1…+6.7 % on pp7..pp12) and `GGML_CUDA_MMVQ_X2_HALF`
(repacked-activation Q4_K MMVQ at 7..8 columns), both gated by **`GGML_CUDA_RDNA_FEW_WAVES=0`** —
the same switch name this patch tracks from #636's wip — measured bit-identical on **gfx1100, MAD's
own card generation** (KLD −0.000001 / 100.000 %, greedy text identical, width-purity PASS), with a
gfx1201 trial of the multi launch explicitly **not** a win and the scope kept to RDNA3_0. The
release's gate shape is worth recording beside this patch's own: presence censuses plus exactness,
"not a timing gate" — the census rule MAD already runs (`tools/shaderstats.sh`, per-kernel
bit-identity). Read against this patch: the shipped win band (9..16 columns) is MAD's prefill/dense
side, MAD's decode-window mat-vec census runs 1–4 columns, and the launch-fusion mechanism is the
`pf_*` family MAD already carries; the patch's design, gates and card-list position are unchanged.
One more external price for the per-shape lesson the patch opens with: the best arm did not carry to
the next arch either. Nothing here changes the design.

## Status line, 2026-12-26 (seventy-fifth pass, IDEAS item 396): step (1) — the pipeline cache — is built, in the tree

`crates/gpu/src/cache.rs` now owns one `vkCreatePipelineCache` per `Gpu`, seeded from
`$XDG_CACHE_HOME/mad-engine/pipelines-<fnv1a(cache_identity)>.cache` (then `$HOME/.cache/…`),
written back on drop through a temp-file rename, keyed by the existing `cache_identity()` (device
UUID + driver UUID + pipeline-cache UUID + driver version, so a driver change starts cold).
`Gpu::kernel` passes that handle instead of `vk::PipelineCache::null()`; every failure path
(no cache dir, no identity, refused create, foreign/truncated/stale blob,
`MAD_ENGINE_NO_PIPELINE_CACHE=1`) falls back to the old null-cache behaviour — the loader validates
the blob and recompiles what it does not recognise, so the cache is a hint and cannot change what a
pipeline computes. Host-side unit tests cover the seed round-trip and the foreign-file rejection;
`cargo check --workspace`, clippy and fmt green; a `tools/card-cycle.sh` cycle restarted the serving
route on the rebuilt binary and it serves (:18090, no "pipeline cache unavailable" line), with the
blob to be written on the route's next shutdown. Step (2) — the per-shape occupancy knob — stays
design-only and unchanged: the cache is its prerequisite, not its verdict, and the gates above
(per-kernel bit-identity, the shaderstats no-spill rule, the round referee, `spec_equals_plain`)
still govern any cap.

## Status line, 2026-12-26 (seventy-sixth web pass, IDEAS item 398): a third outside price — and the compiler split inside the family

llama.cpp discussion #21043 (the RDNA4 experiments thread, read in full this pass) carries one more
price for this patch's family: `rm_kq=1` — the Vulkan reduction kernel's default rows-per-workitem 2→1,
"reduces VGPR pressure, improves RDNA4 occupancy" — is the thread's single most impactful code change,
**+0.8…+1.1 % on RADV** (MoE 147.8→149.5, dense 29.07→29.30) but **+2 % on AMDVLK MoE and +13 % on
AMDVLK dense** (28.97→32.73), PPL and VRAM identical across every configuration. That split is the
patch's opening lesson priced from the inside of one change: the same register-pressure reduction is
worth ~1 % through ACO and up to 13 % through AMDVLK's LLPC — the gain lives in how *that* compiler
schedules *that* kernel, which is exactly #636's "the curve is not smooth, every shape is its own
measurement" and item 369's guided-sweep rationale, now with a driver axis beside the shape axis. Read
against MAD: the card is gfx1201 (RDNA4), not MAD's gfx1100; MAD carries neither llama.cpp's reduction
kernel nor its runtime graph (hand-written fixed-shape Vulkan, the 1–4-column decode census at 0
spills); and the thread's own ceiling (149.5 RADV / 163.7 AMDVLK tok/s, "decode is 100 % memory
bandwidth bound") is below MAD's band. Nothing here changes the patch's design, gates or card-list
position — step (1) (the pipeline cache) is built, step (2) (the per-shape knob) stays design-only
under the same gates.
