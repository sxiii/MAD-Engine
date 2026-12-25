# PROGRESS — 2026-12-26 session: seventy-second web pass — the standing drafter source moves a second time inside the hour after the last pass closed: stew675 r641 (22:47 UTC, contributor PR #647 — `--mmproj-host-weights`, an opt-in off-by-default exact host placement of the multimodal projector's large weights while the GPU encodes) — and it resolves at three layers, none of them a MAD lever; the in-window llama.cpp batch is eight updates and the one on MAD's own model (#34922, a `-np 2` slot's decode collapsing under the other slot's long prefill) is the multi-slot axis MAD does not carry; everything standing stands — docs only, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The seventy-second pass ran on the window
≈22:30 UTC 12-25 → 00:00 UTC 12-26: the llama.cpp issue/PR list updated since 22:29:59 UTC (**eight** —
#32516, #35910/#35909, #32160, #35562, #35908, #34922, #35752), the stew675 release API (**moved** — r641,
22:47:22 UTC, its WORKLOG entry 261225.023 read in full), Brontir/NInferno's repo events (unmoved — newest
push 12:41 UTC), the DSpine2 model API (unmoved, still safetensors-only), `git fetch crimson` (unmoved at
`26954af`), the arXiv RSS on cs.CL and cs.LG (both flaked back to 0 bytes), the HF daily-papers API (50)
and three DDG sweeps. Findings are in `docs/IDEAS.md` as the seventy-second pass (items 389–390).

## What the window added

- **stew675 r641** (item 389) — the source's second move in three hours and its second contributor release
  from @Radu0120 since r638: PR #647 keeps the multimodal projector's tensors ≥ 256 KiB in the device's
  pinned host buffer while the GPU encodes, with two scheduler controls applied only when host weights are
  active (the default path provably inert), off by default, exact relocation, no numeric register row,
  gate 86 green on gfx1201/gfx1100/gfx1151. Read against MAD it resolves at three layers: (a) **axis** —
  the mmproj/encode side, while MAD's target model is text-only with no mmproj on its serving path and the
  600 arithmetic rides the decode round; (b) **premise** — keeping weights off VRAM is the under-VRAM trade
  the VRAM-resident rule declines (MAD serves UD-IQ4_XS resident at 131072 with 657 MiB free); (c) **gate** —
  the release's own record claims no speed movement at all. r640's few-waves line (item 384) remains the
  newest decode-relevant release of this source.
- **The in-window batch** (item 390) — seven tallied families (#32516 the i915/Mesa 20-second
  submission-cancel fix, a backend MAD does not carry; #35910/#35909 the anthropic-streaming content-block
  index, server tooling; #32160 ternary+Hadamard, the KL gate's quant family; #35562 the CUDA FA
  half-precision accumulator, item 126's theme; #35908 lfm3 KKK-Attention, a different architecture; #35752
  the CUDA Windows VRAM report, tooling) and one on MAD's own model: **#34922** — with `-np 2` one slot's
  decode collapses to <1 t/s while the other prefills a long prompt, on Qwen4-35B-A3B IQ4_XS with the
  built-in MTP draft. MAD does not carry the multi-slot/batch axis (single-stream serving), so it tallies
  at item 371's shape; its one lesson for this box is the standing one — this route serves a single stream
  and must not grow a concurrent slot.
- **The nulls** (item 390) — the arXiv feeds flake straight back on both; NInferno unmoved; DSpine2
  unmoved and still safetensors-only (the **twenty-ninth GGUF-less pass**, item 158's blocker and its
  362–425 tok/s projection standing); Crimson unmoved; the HF band the re-appearances (The 2KB Token sixth
  time, ReSink, DESA, Polyphase Looped LMs — all tallied); the DDG band (three sweeps, one empty) all
  tallied, below the band, or on hardware/axes MAD does not carry.

## What shipped

No engine code and no patch line — the window's one standing-source move is an opt-in off-by-default
multimodal placement with no speed claim on an axis MAD's target path does not carry, and nothing else in
the window is a lever on the decode round, so the honest output is the ledger entry alone (the same shape
as the sixtieth-sixty-eighth and seventy-first passes):

- `docs/IDEAS.md` — the pass, items 389–390.
- `PROGRESS.md` — this report.

No safe behavioural change was found to write into the code, and nothing in the window is a candidate for
`patches/` either: r641 moves no number, and #34922's interference is a server-scheduling property of a
multi-slot graph MAD does not carry.

## Gates and state

- `cargo check --workspace` **green** (the only build command run; no source file was edited, so no shader
  rebuild was needed).
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the untracked
  `bench/results/` dumps) is **untouched and uncommitted**; only this session's files were committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the 600
tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree → S5(c)** with the
item-18 occupancy knob and the I2 step-3 A/B on the card list behind them. Nothing in this window moves any
of those numbers — r641 prices the mmproj host-placement family with no speed claim, and #34922 re-prices
the multi-slot interference family from MAD's own model on hardware MAD does not carry.