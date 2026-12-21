# PROGRESS — 2026-12-21 session: twenty-second web pass, no engine code changed

A web survey for the 600 tok/s goal after the twenty-first pass's sources (~00:25 UTC 12-21):
the in-window llama.cpp issue and PR list, the stew675 release API and commit list (still r578,
last commit 12-20 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window
push), the sinference repo state (nothing past #62), two arXiv queries (both empty), four DDG
sweeps and one re-check of IdioticRemi/qwen-rdna3-exp. Findings are written to `docs/IDEAS.md`
as the twenty-second pass (items 132–136); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35346 (Vulkan graph-optimizer fix pinning ADD→RMS_NORM adjacency)** — the upstream fix for
  #35330, closing item 120's loop: the fusion-adjacency break was real enough to ship a fix for,
  and MAD's static command-buffer construction carries the same invariant by design. Item 132.
- **#35301 (MoE-cache warmup at load)** — the item-62 residency-triage family once more (fifth
  member); MAD is fully VRAM-resident, there is no expert cache to warm. Item 133.
- **#35344 (`-cts` recurrent-state quantization extended to Nemotron-H)** — state-cache
  quantization on another arch's ggml kernels; MAD's GDN state is hand-written and KL-gated.
  Item 134.
- **#35343 (CUDA `--moe-cache-fit` + `--mmproj` OOM) plus the in-window batch** (#35347 op guard,
  #35341 RISC-V, the 01:01–01:03 mass-update of ~20 old issues) — residency family, wrong ISAs,
  ggml/host layers; swept in one line. Item 135.
- **The pre-window sweep hits** (SpecMoE/SP-MoE offload-prefetch papers, the AGI Hunt batch-1
  HBM-bandwidth post, the ramgpt Gemma-4 fusion article) — ecosystem pricing of the residency
  rule, the bandwidth-bound ceiling and Vulkan fusion MAD already ships. Item 136.

The window's nulls: stew675 still r578, sinference nothing past #62, no `qwen4exp` repo push
in-window, arXiv empty for both queries, both RDNA3-targeted DDG sweeps returned nothing new, and
qwen-rdna3-exp's top commit is unchanged (docs-only, 12-20 14:45 UTC) — item 42 stands.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit. The tree's pre-existing uncommitted work (the WD1 web dashboard and the card-cycle
results) was left untouched and stays out of this commit, as does the uncommitted `heat.json`.