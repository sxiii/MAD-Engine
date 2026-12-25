# PROGRESS — 2026-12-25 session: sixty-ninth web pass — a quiet window again, but the arXiv feeds stop flaking: the returned band (SIEVE, LiveDraft, DualGate, Rivus, TorchSpec, 2DSD, Good-Readers) prices entirely against settled families, the one Qwen4-specific llama.cpp read (#35464's Adreno narrow-batch and 260-row hyper-connection matmuls) confirms the census-form decode from the other side, stew675 unmoved since r639, DSpine2's twenty-sixth GGUF-less pass — docs only, no code, no patch line

The user asked for a fresh survey against the 600 tok/s goal. The sixty-ninth pass ran on the
window ≈21:00→22:10 UTC 12-25: the llama.cpp issue/PR list updated since 21:00 UTC (6 entries —
#35464 and #35906 read in full, #35587 from its body, the rest from titles), the stew675 release
and commit APIs (unmoved since r639), Brontir/NInferno's issue list (zero in-window), the DSpine2
model API, `git fetch crimson` (unmoved at `26954af`), the arXiv RSS on cs.CL and cs.LG (**returned**
— 208 + 365 items, the ten relevant ones read by abstract), the HF daily-papers API (50) and two DDG
sweeps. Findings are in `docs/IDEAS.md` as the sixty-ninth pass (items 381–383).

## What the window added

- **#35464** (item 381) — the window's one MAD-model item, closed PR: Qwen4-35B-A3B matmul tuning on
  **Adreno OpenCL** (split-K narrow-output GEMMs, per-column q4_0/q5_0 GEMVs for the 2..8-column
  spec-verify band, a 4-row q4_K GEMV, the 260-row hyper-connection projections admitted to dp4a,
  a tiled concat and a local-memory width-4 `ssm_conv` prefill tile): pp512 +24.5 %, tg128 +2.2 %
  on an X2-90 at 30 tok/s tg128. It resolves at three layers — the runtime GEMM/GEMV routing family
  MAD does not carry (hand-written Vulkan, per-shape census), the forms it adds are the ones MAD
  already ships (the 2..8-column verify band is the routed mat-vec at 1–4 columns and 0 spills per
  the shaderstats census — item 375(a)'s reading of #35586 stands; the hc projections are the
  `hc_*` family), and prefill is not the 600 goal's bottleneck on MAD's side (item 162's
  arithmetic). A below-band re-price that confirms MAD's census form from the other side.
- **The arXiv return** (item 382) — the feeds returned for the first time in many passes, and the
  band is the records' band: **SIEVE** (query-induced clustering for sparse-attention indices —
  lossy retrieval change, parity-gate family, attention off MAD's critical path), **LiveDraft**
  (streaming-VL revision drafting — external-drafter family, guide p.1), **DualGate** (reasoning
  early stopping via KV probing — output-budget family, moves total tokens not tokens/round),
  **Rivus** (remote CPU KV at ~95–99 % of local speed — the offload family declined on the
  VRAM-resident rule), **TorchSpec** (draft-training infrastructure — training-side), **2DSD** and
  **Good Readers Can Be Poor Writers** (the looped-LM family — MAD has no loop axis), plus the
  re-appearances (Godwit, KVSteer, The 2KB Token — all tallied).
- **The batch and the nulls** (items 381, 383) — #35906 (TQ1_G ternary for Loyal Puli 1.5 — the
  quant-change family the KL gate owns + the Glimmer plan-only track), #35587 (chat-parser
  refactor — host-side template family, MAD's path is `crates/template`), #29823 (Ouro looped LM —
  looped family + model change), #35878/#31674 (OpenCL/Hexagon — backends MAD does not carry);
  stew675 unmoved since r639 (item 373's reading stands), NInferno dark, DSpine2 unmoved and still
  safetensors-only — the **twenty-sixth GGUF-less pass**, item 158's blocker and its 362–425 tok/s
  projection standing; Crimson unmoved (`26954af`), item 277's merge queue stands; the DDG band is
  the Qwen3.5 spec-decoding measurement page on NVIDIA hardware (vLLM/L40S) — different model
  generation, different backend, its MTP self-speculation the family MAD built (M1).

## What shipped

No engine code — and the window offered no candidate that was not already priced, so the honest
output is the ledger entry:

- `docs/IDEAS.md` — the pass, items 381–383.
- `PROGRESS.md` — this report.

No patch status line: unlike the sixty-eighth pass, nothing in this window widened a class rule.

## Gates and state

- `cargo check --workspace` **green** (the only build command run; no source file was edited, so no
  shader rebuild was needed).
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the
  untracked `bench/results/` dumps) is **untouched and uncommitted**; only this session's files
  were committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the
600 tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree →
S5(c)** with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them. Nothing
in this window moves any of those numbers.