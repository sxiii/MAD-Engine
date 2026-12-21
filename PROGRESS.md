# PROGRESS — 2026-12-21 session: thirty-second web pass — the RDNA4 MMVQ batch cap and the RDNA-HIP moe-cache ops price the cross-arch and residency families from the gfx1201 side, the closed adaptive-MTP-depth PR corroborates MAD's depth-2 config, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-second pass ran after the
thirty-first pass's sources (~15:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35430, #35432, #35431, #35429, #35428, #35427, #35426, #35244, #35354, #33402, #35063, #35189,
#35331, #35424, #35423 and the rest of the in-window batch), four full reads (the bodies of #35430,
#35432, #35189 and #27210), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo
search, the HF `DSpine2` model search, the arXiv API (0 bytes — third consecutive flake), the HF
daily papers (50 entries) and five DDG sweeps (three empty, two with hits). Findings are written to
`docs/IDEAS.md` as the thirty-second pass (items 191–196); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **PR #35430** (open, in-window) — the RDNA4 **MMVQ dense batch cap** (columns 5..8 faster on MMQ
  than MMVQ at batch > 4 on gfx1201, +9.6 % on a 6-slot aggregate): MAD has **no MMVQ surface**
  (crate-wide grep this pass) and is gfx1100; the batch-crossover class is a knob MAD's host already
  picks per matrix by measurement (`matvec.rs`'s LPR/VLPR/COLZ, item 187's skeleton). Item 191.
- **PR #35432** (open, in-window) — **moe-cache in-graph ops on RDNA HIP** (gfx1201): the
  moe-cache family exists because a 16 GiB card pays misses; MAD is VRAM-resident by design — there
  is no victim/prefetch decision to make in-graph. Item 192.
- **PR #35189** (open, in-window) — **DFlash draft-context fitting**, naming this exact model's
  drafter-OOM on an RTX 4090: two closed families in one PR (DFlash2 — MAD's replay verdict stands,
  items 154/179/189; fit/residency — MAD has no partial-offload path to measure). MAD's drafter is
  the in-file MTP block and cannot OOM beside the trunk. Item 193.
- **PR #27210** (closed unmerged, in-window) — the **adaptive MTP draft-depth** state machine: the
  class MAD built and closed by measurement (`--spec-adaptive`, I1; S3 — oracle headroom is not
  predictable from decision-time signals), and its own "depth 2–3 is close to optimal" finding
  corroborates MAD's shipped depth-2 config from the upstream side. Item 194.
- **The pricing pair** — the llamaperf 7900 XT user benchmark of Qwen4-35B-A3B (6,187.78 prefill /
  125.83 decode) and the Unsloth card's cached XTX title (2.5k / 86–147, embedding table in DDR4;
  the live page says its benchmark table is "being finalized", flagged as a snippet) — vanilla
  llama.cpp on this card class from below, the same spread items 159/184 started; MAD's lead is the
  engine work the records already account for. Item 195.
- **Nulls**: the arXiv API returned 0 bytes a third time (the flakiness note stands), three of five
  DDG sweeps empty, every standing repo unchanged (137/94/42/111), **DSpine2 still has no GGUF**
  (item 158's conversion-first note stands), the HF papers' 50 entries carry no relevant hit, and
  the batch sweeps (#35431 CUDA, #35429 loader UX, #35244 CI, #35354 converter, the UI/chat/Metal/
  CANN/RPC/CPU clusters) transfer nothing. Item 196.

Nothing in the window was safe to write into the engine: the two RDNA-side PRs price families MAD
does not have (MMVQ, moe-cache), the DFlash-fit PR re-prices a family MAD's replay closed, the
adaptive-MTP PR corroborates a closure MAD already measured, and the pricing pair is ecosystem
evidence. No `patches/` file was needed — there is no design to draft for a mechanism MAD already
carries or a family it does not need. **The 600 goal's arithmetic stands as item 162 priced it**
(≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**).
No GPU touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent AR3
session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth and thirty-first passes
did). The commit is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's
uncommitted engine edits are the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do
the untracked `bench/results/*` dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the third 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's; its
  gates and commit are not part of this session.