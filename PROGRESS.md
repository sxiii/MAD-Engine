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

---

# PROGRESS — 2026-12-20 evening session: sixteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the fifteenth pass's read (~2026-12-20 11:39 UTC):
stew675 releases (no delta past r578), the sinference PR list (nothing past #62), a `qwen4exp`
repo search by push date (no new push), a fresh `ggml-org/llama.cpp` issue sweep (#33673 and
#34753 updated in-window), the 2026-12-20 infrastructure digests, and two arXiv queries (empty).
Findings are written to `docs/IDEAS.md` as the sixteenth pass (items 99–102); the previous
session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

The quietest window of the series — no new shippable lever:

- **#33673 (CUDA MTP-replay IMA at depth ≥ 2, two slots)** is the recurrent-state replay class —
  R3's territory. Different backend and a trigger MAD's one-sequence decoder does not have, but
  it prices the R3 gates as load-bearing; appended as an evidence line to
  `patches/draft-tree-r3.md`'s risks. Recorded, item 99.
- **#34753 (unguarded `dequant_cache`, RDNA1 prefill −5…−9 %)** confirms the "a path over the
  limits is not a default" rule MAD already obeys; the mechanism has no MAD analog. Item 100.
- The digest round-up (ecosystem support, SGLang gfx1100 upstreaming, Windows expert-lock
  workaround, #34598 tensor-split) is external engines / non-gfx1100 backends — item 101.
- arXiv: no delta — item 102.

Every decode-path idea in the window is kernel work that needs the card and the parity gates;
nothing was safe to write into the tree today. The plan stands: R3 tree → S5(c), I2 parked.
No GPU touched, the engine never ran with a model, `./check.sh` deliberately not run, the
uncommitted `heat.json` stays out of the commit.
