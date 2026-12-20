# PROGRESS — 2026-12-20 night session: nineteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the eighteenth pass's sources (~2026-12-20 20:25 UTC):
the in-window llama.cpp issue and PR list, the stew675 release and commit APIs (still r578, last
commit 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push), the
sinference PR list (nothing past #62), two arXiv queries (both empty) and two DDG sweeps — the
latter surfacing #27332 and arXiv 2610.34440, closed out here. Findings are written to
`docs/IDEAS.md` as the nineteenth pass (items 114–119); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35306 (Tier-2 host-RAM expert block cache)** — the item-62 residency-triage family once more;
  MAD is fully VRAM-resident, there is no miss path to cache. Item 114.
- **#35267 (E8G2, a 2.0625 bpw CPU-only 8D vector-quant type)** — no MAD path (IQ4_XS is the
  protected file, read through hand-written Vulkan kernels); joins the parked quantization
  evidence beside item 94's IQ4_NL-KV line, weight-side this time. Item 115.
- **The in-window host/ggml/chat batch** (#35270 mask-fill, #35312, #35329, #34285, the vocab and
  parser PRs, #35268, #34991, #30183) — llama.cpp host-side graph fill, ggml guards, chat/server
  layers and the Adreno GDN-fusion family MAD closed with three measured negatives. Swept in one
  line, item 116.
- **#27332 (density gate for the MUL_MAT_ID MMV cutoff, +36 % at B=9 on RADV)** — a batched-decode
  kernel-selection cliff; MAD decodes one sequence at a time with its own routed kernels, the B=9..64
  shape has no analog. The density-gate *form* is noted against item 31's shape-invariance rule.
  Item 117.
- **arXiv 2610.34440 (deduplicating MoE spec verify)** — the fifth independent statement of the
  unique-experts-per-window premise R3 and O2 gate on; evidence line only. Item 118.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit, the uncommitted `heat.json` stays out of the commit.