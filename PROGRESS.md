# PROGRESS — 2026-12-20 late-night session: twentieth web pass, no engine code changed

A web survey for the 600 tok/s goal after the nineteenth pass's sources (~2026-12-20 21:30 UTC):
the in-window llama.cpp issue and PR list, the stew675 release and commit APIs (still r578, last
commit 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push), the
sinference PR list (nothing past #62), two arXiv queries (both empty) and four DDG sweeps — the
last surfacing the Apple router-coactivation news, closed out here. Findings are written to
`docs/IDEAS.md` as the twentieth pass (items 120–125); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35330 (Vulkan graph optimizer breaks ADD→RMS_NORM fusion adjacency)** — MAD's graph is a
  fixed command-buffer set with no optimizer pass; the adjacency rule joins the bit-identity
  family. Item 120.
- **#35300 (coopmat1 FA small-GQA tile fold)** — the small-batch kernel-selection family of
  #27332/#35326; one-sequence hand-written decode has no folded GQA batch, and the author's own
  one-GPU caveat is item 31's shape-invariance line. Item 121.
- **#34174 (QSA KV mmap host tier)** — the item-62 residency family once more; MAD is
  VRAM-resident with no miss path. Noted beside item 96's QSA patch, which stays gated on S5(c).
  Item 122.
- **#33871 (CUDA `-fa` prefill crash on Qwen4-35B-A3B)** — external evidence on the model-class
  FA surface, CUDA-only, no MAD path. Item 123.
- **The in-window host/RPC/chat/CI batch plus CUDA/HIP PRs** — swept in one line, item 124.
- **Apple's router-coactivation news (+ 2610.34440 resurfacing)** — the sixth pricing of the
  R3/O2 unique-experts premise; training-side and out of reach on the protected file. Item 125.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit, the uncommitted `heat.json` stays out of the commit.
