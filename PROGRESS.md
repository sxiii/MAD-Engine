# PROGRESS — 2026-12-21 session: twenty-first web pass, no engine code changed

A web survey for the 600 tok/s goal after the twentieth pass's sources (~2026-12-20 22:30 UTC):
the in-window llama.cpp issue and PR list, the stew675 release API and commit list (still r578,
last commit 13:02 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push),
the sinference PR list (nothing past #62), two arXiv queries (both empty) and two DDG sweeps — the
second of which surfaced the pre-window items (#35145, #28777) and the ecosystem hits (Strata
#9006, tintero #37, rdna-boosts #440), closed out here. Findings are written to `docs/IDEAS.md`
as the twenty-first pass (items 126–131); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35145 (coopmat2 f32-acc large-tile VGPR spill → intermittent device-lost on NV drivers)** —
  the same failure class MAD's `tools/shaderstats.sh` static-ISA audit gates against
  (`VGPR_SPILLS = 0`); external pricing of a gate MAD already runs, on MAD's side of the
  device-class line (gfx1100/RADV, hand-written kernels). Item 126.
- **#33817 (Vulkan MoE cache above the device buffer-size limit)** — the item-62 residency-triage
  family once more; MAD is fully VRAM-resident (21,306 MiB load, 657 MiB spare) with a measured
  load-time buffer plan. Item 127.
- **#28777 (DFlash2 draft × `--split-mode tensor` assert)** — multi-GPU CUDA server speculation;
  MAD is one sequence on one card with its own in-process MTP draft. Item 128.
- **#35340 (Olmicro, GDN value heads 2× key heads)** — a second-arch generalisation; MAD ships
  exactly one model. Item 129.
- **Strata #9006 (stock-engine adapt settings +12–20 % decode at 125K–250K on XTX)** — Strata's
  PCIe expert-admission knobs, the residency family on the reference engine; MAD has no PCIe
  expert path at 131072, and the report's negatives echo MAD's K9/N3/B4 closures. Item 130.
- **The in-window batch plus the pre-window sweep hits** (tintero #37 grouped-verify pricing,
  rdna-boosts #440 slab interaction, #28843 generic-tile tuning) — swept in one line, item 131.

One re-check with no delta: IdioticRemi/qwen-rdna3-exp's 12-20 14:45 UTC push is docs-only
(Vulkan limits note); item 42 stands.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit. The tree's pre-existing uncommitted work (the WD1 web dashboard and the card-cycle
results) was left untouched and stays out of this commit, as does the uncommitted `heat.json`.