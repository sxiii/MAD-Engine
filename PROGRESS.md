# PROGRESS — 2026-12-21 session: twenty-eighth web pass, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The twenty-eighth pass ran after the
twenty-seventh pass's sources (~10:25 UTC 12-21): the llama.cpp issue and PR lists updated
in-window, the Strata / stew675 / IdioticRemi / sinference commit APIs, the `qwen4exp` repo search,
the HF model searches (DSpine2 and Qwen4-35B-A3B), two arXiv queries (both empty), the HF
daily-papers API (no hit), four DDG sweeps and two full reads (the GB10 runtime note and the
in-window llama.cpp bodies). Findings are written to `docs/IDEAS.md` as the twenty-eighth pass
(items 164–169); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **PR #35400** (HIP kv_rows flash attention on RDNA3/4, the #33992 follow-up) — the sparse-row
  gather is MAD's own `attn_sparse.comp` / `xp_attn_topk` path and selection is the only path, not a
  rejected optimization; wrong backend, nothing transfers. Item 164.
- **PR #34869** (`MADV_POPULATE_READ` for the mmap load, Qwen4-35B-A3B load 10 → 3 min on a 24 GB
  system) — a memory-constrained load-path fix; MAD is VRAM-resident and load time is not the goal.
  Item 165.
- **The 11:04 UTC close batch** — #33885 (PLE history across M-RoPE ubatches) and #33886 (indexer
  Q/K rotation vs context-shifted quantized K) cross-checked against the tree this session: MAD's
  `pf_ple` advances the PLE conv history in place per chunk and packs from the real token sequence
  (no cache-reconstructed history path), the indexer rotation is contracted into the projections
  (TODO J2/J3), the indexer keys are F16 at every `--kv`, and MAD does not context-shift (it parks).
  Both bug classes are already absent. Item 166 — the session's code cross-check.
- **IS #31509** (all-NaN logits on a 680M, gone with the integer dot product disabled) — the IDP-NaN
  class on RADV joins the `nan_check.comp` triage notes; different GPU generation and model.
  Item 167.
- **The GB10 runtime note** (full read) — vLLM FP8 on GB10 at 52.5 tok/s single request; its
  DFlash2 row (+29/+42 % code/structured, −9 to −18 % structured-vs-one-token-MTP) is the **second
  independent confirmation** that DFlash2's gains are card-specific and MAD's replay verdict
  (`bench/DFLASH2-FINDINGS.md`) stands, and the **ninth** statement of the drafter-contention
  premise. Item 168.
- **Nulls** — every standing item stands (items 42, 94, 111, 137, 152, 158, 159's families);
  **DSpine2 still has no GGUF** (only the tencent original, an MLX and an NVFP4 conversion), so
  item 158's lead remains un-buildable until a conversion exists. Item 169.

Nothing in the window was safe to write into the engine: no new shippable lever, the plan stands
unchanged (**R3 tree → S5(c)**), and no risky idea needed a new `patches/` file. No GPU touched,
the serving route stayed up, the engine never ran with a model (the card cycles inside the window
belong to the concurrent AR2/AR3 session).

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are
the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked
`bench/results/card-cycle-*` dirs and `heat.json`. The one red gate is `cargo fmt --check` on the
concurrent session's untracked `crates/engine/tests/arex2_mtp.rs` (one diff at line 213) — left
untouched, it is that session's to format before its own commit. The push carries the pre-existing
local commit `1d5795c` (AR2 server integration, its own `./check.sh ALL OK` record) alongside.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; I2 parked pending its A/B; item 96's QSA short-prefix
  bypass ahead of R3 only if S5(c) shows the short-context indexer share.
- Item 158 (DSpine2) keeps its cheap first step: a CPU reference of `Qwen4DSpine2DraftModel`
  replayed through `examples/dflash_taps` / `examples/dflash_replay` — but no GGUF exists yet, so
  the GPU path stays conversion-first.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.