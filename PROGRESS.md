# PROGRESS — 2026-12-21 session: thirty-first web pass — the hot/cold expert-precision request prices the conversion-side quant family, #34261's idle-group mat-vec fix names this exact model and cross-checks as MAD's own skeleton, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-first pass ran after the
thirtieth pass's sources (~14:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35424, #35423, #35422, #35421, #35406, #35384, #35383, #35371, #35358, #35284, #28777 and the
rest of the in-window batch), the full read of PR #34261 (merged 12-16, surfaced by the 12-17
beyondthe.news dossier), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo
search, the HF `DSpine2` model search, the arXiv API (0 bytes — flaky again), the HF daily papers
(50 entries) and three DDG sweeps (one empty). Findings are written to `docs/IDEAS.md` as the
thirty-first pass (items 186–190); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **IS #35422** (in-window 14:32) — a mixed-precision **hot/cold MoE expert quantization pool**:
  split `ffn_*_exps` into hot and cold parts, keep fired experts at higher precision, compress the
  rest, run both pools concurrently. Conversion-side against the **protected UD-IQ4_XS file**
  (QM01's protect rule is the only re-quant route), a KL-gate class like the X box's int4-KV line,
  and a size/quality lever rather than a decode-round lever — MAD is VRAM-resident, so there is no
  miss path that would reward compressing cold experts. Item 186.
- **PR #34261** (merged 12-16, full read) — the Vulkan idle-thread-group fix for small-K K-quant
  mat-vec, and it **names this exact model**: Qwen4-35B-A3B's expert down projection at K = 512 and
  its hyper-connection projections at K = 256. Cross-checked against the tree: MAD's matvec
  skeleton (`kernels/inc/matvec.glsl`) inverts the geometry — LPR lanes cooperate on one row and
  are chosen ≤ units per row, VLPR virtual lanes (K5) and the COLZ column grid cover the
  small-row/small-K shapes, and the host picks the parameters per matrix (`matvec.rs`). The
  idle-thread class is **addressed by construction** — the same verdict shape as item 161's
  #33992/#33993. Item 187.
- **The in-window batch** — #35371 (DFlash2 copies), #35383/#35384 (mapped/pinned K/V), #35406/
  #35421 (ggml-alloc reuse), the UI pair, #28777, #35284 and the CPU-quant cluster — four more
  pricings of families the ledger already closed (DFlash2, residency, ggml-hardening, CPU-quant).
  Item 188.
- **The DDG trio** — the item-184 pair re-priced with no new numbers, the edenai per-token-vs-task
  post as cloud-side pricing, and **Apex-Qwen4-35B-A3B** (a BF16 post-training with a re-aligned
  DFlash 2 drafter) as the second independent DFlash2 attempt after the GB10 note — MAD's replay
  verdict stands without a new run. Item 189.
- **Nulls**: every standing item stands (137/94/42/111/158); the arXiv API returned 0 bytes (the
  flakiness note of item 185 stands, the query stays on the list); **DSpine2 still has no GGUF**
  (item 158's conversion-first note stands). Item 190.

Nothing in the window was safe to write into the engine: the one idea with a quant shape (#35422)
is conversion-side against a protected file, the one idea with a kernel shape (#34261) is MAD's
own parameterized skeleton, and the rest is closed-family pricing. No `patches/` file was needed —
there is no design to draft for a mechanism MAD already carries. **The 600 goal's arithmetic stands
as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent
AR3 session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth pass did). The
commit is docs-only (`docs/IDEAS.md`,
`docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are the concurrent
AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked `bench/results/*` dirs and
`heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.