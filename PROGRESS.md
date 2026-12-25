# PROGRESS — 2026-12-25 session: seventy-first web pass — the first llama.cpp update on MAD's own backend-model-generation triple arrives inside the hour after the last pass closed: #35907, a Vulkan rows-per-lane MUL_MAT_ID for many-small-experts prefill measured on a Radeon 8060S with Qwen4-35B-A3B itself (+4…+17 % pp, tg unchanged) — and it resolves at three layers (prefill-side, not bit-identical, APU-gated with discrete RDNA3 unmeasured); everything standing stands — docs only, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The seventy-first pass ran on the window
≈22:00→22:30 UTC 12-25: the llama.cpp issue/PR list updated since 22:00 (**one** — #35907, read in full
including its reviewer-technical section), the stew675 release API (unmoved — r640 still newest), Brontir/NInferno's
repo events (unmoved), the DSpine2 model API (unmoved, still safetensors-only), `git fetch crimson` (unmoved at
`26954af`), the arXiv RSS on cs.CL and cs.LG (both flaked back to 0 items), the HF daily-papers API (50) and
three DDG sweeps. Findings are in `docs/IDEAS.md` as the seventy-first pass (items 387–388).

## What the window added

- **llama.cpp #35907** (item 387) — the window's one real move and its first hit on MAD's backend
  (Vulkan) × model (Qwen4-35B-A3B) × card generation (RDNA3) triple: a second `MUL_MAT_ID` path that gives
  each lane one weight row for the 256-experts × top-8 regime where llama.cpp's tiled matmuls are mostly
  padding, measured on a Radeon 8060S Strix Halo APU at pp2048 +17 % / +11 % (new/long chat), tg unchanged.
  Read against MAD it resolves at three layers, none of them a lever: (a) **axis** — prompt-processing, while
  the 600 arithmetic (item 162) rides the 7.79 ms decode round, and the PR's own measurement holds tg flat;
  (b) **gate** — not bit-identical by its own numbers (KLD 0.0035, same-top-1 97.6 %, q6_K term reordering),
  which is the parity/KL-gate family, below what MAD's shipped kernels carry; (c) **form** — the padded-tile
  waste it recovers is the regime MAD's prefill does not carry: MAD sorts expert rows per expert on-card
  (`pf_moe_sort`/`pf_moe_sort_batch`) and runs the grouped dense `gemm_exp` family over 2048-token chunks, so
  there is no fixed-tile padding to reclaim — an outside price of TODO lever 3's family, on a runtime graph
  MAD does not carry. The hardware caveat is the author's own: default gated to unified-memory RDNA3,
  discrete RDNA3 unmeasured, the forced-on NVIDIA trial null — MAD is a discrete gfx1100 XTX.
- **The nulls** (item 388) — the arXiv feeds flake straight back on both after the sixty-ninth pass's single
  return (its band stands as read); stew675 unmoved (r640, item 384's read stands); NInferno unmoved
  (item 258's closure stands); DSpine2 unmoved and still safetensors-only — the **twenty-eighth GGUF-less
  pass**, item 158's blocker and its 362–425 tok/s projection standing; Crimson unmoved (`26954af`), item
  277's merge queue stands; the HF band is the re-appearances (The 2KB Token fifth time, ReSink, DESA — all
  tallied; Polyphase Looped LMs joins the looped-LM family); the DDG band (three sweeps) is all tallied,
  below the band, or on hardware shapes MAD does not carry.

## What shipped

No engine code and no patch line — the window's one move is prefill-side, parity-gated, and a regime MAD
already carries in its own form, so the honest output is the ledger entry alone (the same shape as the
sixty-ninth pass's #35464 read):

- `docs/IDEAS.md` — the pass, items 387–388.
- `PROGRESS.md` — this report.

No safe behavioural change was found to write into the code: the one in-window item fails MAD's own
bit-identity rule as published, and nothing else in the window is a lever on the decode round.

## Gates and state

- `cargo check --workspace` **green** (the only build command run; no source file was edited, so no
  shader rebuild was needed).
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the untracked
  `bench/results/` dumps) is **untouched and uncommitted**; only this session's files were committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the 600
tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree → S5(c)** with the
item-18 occupancy knob and the I2 step-3 A/B on the card list behind them. Nothing in this window moves any
of those numbers — #35907 prices a prefill family from MAD's own backend and hardware generation, from the
runtime side, and confirms from outside that the padded-tile regime is already handled on MAD's side.