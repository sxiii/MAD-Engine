# PROGRESS — 2026-12-21 session: twenty-ninth web pass, the arXiv API reopens, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The twenty-ninth pass ran after the
twenty-eighth pass's sources (~12:25 UTC 12-21): the llama.cpp PR list (updated 13:22 UTC), the
standing commit/PR APIs (Niko1221/Strata, stew675, IdioticRemi, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search, the HF `DSpine2`
model search, the arXiv API, two DDG sweeps and two full reads (the Junie local post, the 8 GB
RTX 2060 post). Findings are written to `docs/IDEAS.md` as the twenty-ninth pass (items 170–178);
the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **LuckySpec** (arXiv 2612.19204) — window-aware expert pruning for spec decoding on sparse MoE.
  Cross-checked against the tree: its zero-marginal-cost reuse half is **already built in MAD**
  (`MVR_DEDUP` in `matvec/rows.rs`, distinct-experts booking in `decode/experts.rs`,
  `spec/stats.rs`), and its prune half (renormalized logits, relaxed acceptance) violates the
  exactness rule like item 14's MoE-Spec. Its L4 gains are PCIe-miss-driven; MAD is VRAM-resident.
  The **tenth** statement of the unique-experts-per-window premise and the first on this exact
  model — R3's gate must count unique experts per window, not just tokens/round. Item 170.
- **MappedAttention** (arXiv 2612.30315) — virtual-page router; the router scan is 32.3 % of a
  decode step at 1M tokens *at batch 32*, premises MAD does not share at BS=1/128K. Recorded as
  the candidate follow-up design for S5(c) if the 128K indexer share shows up. Item 171.
- **The H100 deployment analysis** (arXiv 2612.17856) — three independent confirmations of standing
  decisions: depth 2 over depth 3 ("three draft tokens not faster than two in any cell"), q8-class
  KV over finer KV quantisation, and the MTP-drafter value MAD banks. Item 172.
- **llama.cpp PR #35200** (ngram-tree/suffix/skipgram model-free drafters) — the PR's own
  measurements show no gain over `ngram-simple`; MAD's `--suffix auto` (Z6) is the stronger form
  beside the MTP drafter. Item 173. **PR #34174** (`--kv-offload-dir`) — the tiered-cache family
  MAD already ships (T2). Item 174. **PR #35403** (Vulkan TOP_K misalignment fallback) — a
  multi-backend-scheduler correctness class with no surface in MAD's single-backend design. Item 175.
- **The two DDG full reads** (Junie expert-cache post, 8 GB RTX 2060 post) — the under-VRAM
  residency family priced from the NVIDIA side; every trick buys expert residency MAD already has
  in full; the `--v turbo4` class is the X-parked int4-KV family. Items 176–177.
- **The arXiv API's three-pass empty run is broken** — `all:"Qwen4-35B-A3B"` returned five
  on-model entries this pass; item 148's miss-rate note is retired and the query goes back on the
  standing source list. Nulls on every standing repo (items 137/94/42/111/158 stand); DSpine2
  still has no GGUF. Item 178.

Nothing in the window was safe to write into the engine: the one idea with MAD-shaped halves
(LuckySpec) is half already built and half exactness-forbidden, so no `patches/` file was added
either. The plan stands unchanged (**R3 tree → S5(c)**), sharpened by items 170–171. No GPU
touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only (`docs/IDEAS.md`,
`docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are the concurrent
AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked `bench/results/card-cycle-*`
dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; R3's gate now explicitly counts unique experts per
  window (item 170); S5(c)'s follow-up candidate is MappedAttention-style virtual pages (item 171).
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.