# PROGRESS — 2026-12-25 session: sixty-seventh web pass — the standing drafter source publishes r639 (issue #650's PLE-transport fix) and it resolves into a rule MAD already satisfies by construction; the two MAD-axis Vulkan items of the in-window batch (#35586's wide dequant mat-vec loads, #35618's one-subgroup-reduction GDN) turn out, read against MAD's own kernel source, to be families MAD already carries in the same form — docs + two in-source notes + one patch status line, no behavioural engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-seventh pass ran on the
window ≈20:00→20:30 UTC 12-25: DDG (two queries, one returned), the llama.cpp issue/PR list updated
in-window plus a `vulkan perf` PR search since 12-20 (#35902, #35900, #35870, #35804, #35618 and
#35586 read in full), the stew675 release list (**returned** — r639 published 20:19 UTC, the first
published move since r637) with commit `cd38a184`, its `benchmarks/2026-12-25-issue650-ple-dio.md`
record and issue #650 read, `markldn/Qwen4-on-RDNA4`, the standing-source APIs (NInferno unmoved
12:41 UTC, DSpine2 unmoved 16:24 UTC and still safetensors-only — the twenty-fourth GGUF-less pass),
`git fetch crimson` (unmoved at `26954af`), the arXiv RSS (0 bytes on both feeds), the HF daily
papers (30, no lever), and — new for this pass — three reads of **MAD's own source** to price the
MAD-axis items against the code rather than against the record. Findings are in `docs/IDEAS.md` as
the sixty-seventh pass (items 373–377).

## What the window added

- **stew675 r639** (item 373) — the standing source's first published move since r637, answering
  issue #650: a gfx1101 reporter lost **−45 % prefill / −25 % decode** across r567 → r637 at
  `-ncmoe 0` because r581's unified PLE manager took `transport::direct` from the *load-mode* flag,
  so the default unbounded lazy pool turned the PLE row gathers into per-row `O_DIRECT` random reads
  (84k misses, 0 hits) and bypassed the page cache. The fix is one predicate (`budget > 0` besides
  the mode); the gfx1151 repro closes 1,629.79 → 855.34 → 1,621.32 pp1024 with one greedy output on
  both read paths. **Read against MAD's source, MAD is on the safe side by construction**: no
  `O_DIRECT` anywhere in `crates/`, the GGUF and the 11.5 GiB PLE shard come through `memmap2`'s
  page-cache mapping, and `crates/model/src/ple/gather.rs` slices rows out of that mapping. What
  transfers is the audit shape — where MAD gathers rows on the host, the gather *is* the hot thing,
  so any future host-resident pool must state its budget at the transport decision.
- **#35586 and #35618 read against MAD's kernels** (item 375) — the window's two MAD-axis items:
  - `kernels/inc/rows_q8_0.glsl` + `mvd_q8_0.comp` already ship the "fewer, wider loads" form
    #35586 buys upstream (+5…+9 % q4_K, +17…+28 % q5_K at `m ≥ 2560`, `k ≥ 2048`, on a Polaris
    RX 580): a lane owns one block, keeps its activations per column in registers as `vec4` (K2(b)),
    and reads its nine covering words through two 16-byte `W32V4` loads plus one scalar word — the
    ninth word is the next block's first two bytes, so a `vec4` pair would double the weight
    traffic. MAD's decode mat-vec runs at 1–4 columns with 0 spills / 0 scratch in the shaderstats
    census, so there is no narrow-load exposure of that kind.
  - `rows_walk()` reduces with a hand-written five-step `subgroupShuffleXor` tree into shared
    memory — the manual form of #35618's "one reduction per token"; MAD has no scalar-`subgroupAdd`
    chain for a compiler to split, and compiles through shaderc/SPIR-V into RADV/ACO, not the NV
    compiler. Lands as one status line on `patches/gdn-fusion-strata-0007.md` (family's next
    outside price; the file's closure verdict and referee unchanged).
- **#35900** (item 374) — an opt-in FP8 E4M3FN coopmat1 matmul dequantizing IQ4_XS/Q*_K weights:
  1.64–1.83× on `pp1024`, `tg64` **unchanged**, ΔPPL up to +0.0235 and 95–96 % same-top-1, on
  gfx1200 hardware. Prefill-side (not the 600 goal's bottleneck), a number-format change (the KL
  gate's family), and on a coopmat-FP8 path MAD's gfx1100 does not have.
- **markldn/Qwen4-on-RDNA4** (item 376) — Q8 Qwen4-35B-A3B at 75–90 tok/s with 1M context on one
  R9700, Strata fork + DFlash2 + 4×256K slots: below MAD's band, an external drafter (guide p.1
  declined) and the multi-slot serving axis MAD does not carry. One more engine-shape confirmation.
- **The batch and the nulls** (items 375, 377) — #35902 (a shared `std::function` assigned per call —
  MAD's dispatch state is thread-local `Cell`s behind one engine worker), #35870 (six CPU-backend /
  split-KV false-sharing sites — MAD carries neither), #35804 (an image-scale enum's UB) and the
  rest are backends MAD does not carry; NInferno, DSpine2 and Crimson unmoved; arXiv RSS flaked;
  the HF papers had no MoE/spec/GDN/KV lever.

## What shipped

No behavioural engine code — and that is the finding, not a shortfall. The two items that could have
been levers were checked in-source and both land on forms MAD already ships, so the honest output is
knowledge next to the code that carries it:

- `kernels/inc/rows_q8_0.glsl` — a note beside `RPG_MAX` recording that the block read is already
  the wide-load form and **why the ninth word must not become a second `vec4`** (it is the next
  block's first two bytes; a pair doubles the weight traffic). Comment only.
- `crates/model/src/ple/gather.rs` — a note above `window_into` recording the r639 rule and where
  MAD stands on it today (page-cache mapping, no `O_DIRECT` in the tree), so the audit is not
  re-derived from a fork's release notes. Comment only.
- `patches/gdn-fusion-strata-0007.md` — the sixty-seventh status delta (#35618), no new gate.
- `docs/IDEAS.md` — the pass, items 373–377.

## Gates and state

- `cargo check --workspace` **green**, and the `gpu` crate rebuilt with the edited shader through
  `crates/gpu/build.rs`'s `glslangValidator`, i.e. the comment-only kernel change compiles to SPIR-V.
- `cargo clippy -p model --all-targets` clean; `cargo fmt --all --check` clean.
- `tools/lint-lines.sh` reports two **pre-existing** violations that this session did not touch and
  did not fix (out of scope): `crates/engine/src/glimmer.rs` at 1,448 lines (the dirty Glimmer MG
  worktree) and `crates/model/src/config.rs` at 560 lines (unchanged at HEAD, so already over on
  master). Neither file is in `tools/lint-lines.baseline`.
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the
  untracked `bench/results/` dumps) is **untouched and uncommitted**; only this session's five files
  were committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the
600 tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree →
S5(c)** with the item-18 occupancy knob (now with a profiling instrument noted beside it) and the
I2 step-3 A/B on the card list behind them. Nothing in this window moves any of those numbers, and
the two items that came closest were already in the tree.