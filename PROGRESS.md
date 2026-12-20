# PROGRESS — 2026-12-20 night session: eighteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the seventeenth pass's sources (~2026-12-20 19:20 UTC):
in-window llama.cpp issue and PR updates, the `qwen4exp` repo search by push date (one push,
urakozz's B60/B70 merge), the stew675 release and commit APIs (still r578, last commit pre-window),
sinference (nothing past #62), two arXiv queries (empty) and three DDG sweeps — the last of which
surfaced three older gfx1100 hits that were not in the records. Findings are written to
`docs/IDEAS.md` as the eighteenth pass (items 108–113); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, rule-confirmation or ecosystem pricing:

- **#35219 (Turnip 8-bit-storage capability check)** — pre-A7xx mobile class; MAD ships gfx1100
  and its hand-written kernels have no such device gate. Rule confirmation of the items 100/104
  class, item 108.
- **#35292 (SWA live-state reuse)** — llama.cpp server slot scheduling whose own text exempts
  recurrent/hybrid models; MAD is a one-sequence custom decoder. n/a, item 109.
- **The in-window PR batch** is OpenCL/Adreno mobile, POWER10 MMA and item 101's tensor-split
  family — swept in one line, item 110.
- **urakozz's 19:54 UTC push** is B60/B70 Intel support; items 93/94's n/a verdicts stand,
  item 111.
- The DDG sweeps closed three older gfx1100 hits new to the records (beellama.cpp #218, Avalon
  #150, qze1ov's notes): external-engine version/config pricing on MAD's own card class, none
  bisected to a transferable lever, item 112. The NeurIPS concavity/expert-saturation poster is
  the fourth statement of the R3/O2 unique-experts gate premise, item 113.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model,
`./check.sh` deliberately not run (zero code changes; `cargo fmt --all --check` clean), the
uncommitted `heat.json` stays out of the commit.
---

# PROGRESS — 2026-12-20 late-evening session: seventeenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the sixteenth pass's read (~2026-12-20 16:17 UTC):
the stew675 release list (no delta past r578), a `qwen4exp` repo search (one new repo,
radpaca.cpp), in-window llama.cpp issue updates, two arXiv queries (empty) and DDG sweeps.
Findings are written to `docs/IDEAS.md` as the seventeenth pass (items 103–107); the previous
session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

The window's one draft-side idea is already built stronger on MAD's side:

- **FlashHead (grouped-vocabulary draft scoring, +11 % over MTP on Strix Halo)** — MAD's draft
  step already reads only the shortlist rows of the head (0.140 GB/step vs the full 0.417 GB
  head; B8's byte table), and the hierarchical-head generalisation (E2) was declined on E1's
  measured geometry. External confirmation, item 103.
- **#35078 (Vulkan BK=32 indexer tile for 32 KB/no-fp16 devices)** — pre-RDNA2 class; MAD's
  XTX keeps its BK=64/hand-written path. n/a, item 104.
- **#35321 (hadamard op batch-size flip)** — a ggml-scheduler invariant; MAD has no ggml
  scheduler, and shape-invariance is item 31's gate-note class. Rule confirmation, item 105.
- **radpaca.cpp** — other models, RDNA4/ROCm; prefill- and expert-cache-family levers already
  triaged. Ecosystem context, item 106.

Every in-window item is confirmation, n/a or ecosystem; nothing was safe to write into the tree
today. The plan stands: R3 tree → S5(c), I2 parked, item 96's bypass gated on S5(c).
No GPU touched, the engine never ran with a model, `./check.sh` deliberately not run, the
uncommitted `heat.json` stays out of the commit.
