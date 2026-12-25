# patches/

Ideas that could break the engine if written wrong, kept here as designs and
drafts instead of in the tree. Nothing in this folder is built, tested, or
gated; a patch here becomes tree code only through the normal route: its own
box in `TODO.md`, a switch beside the plain path, the parity gates, and a
measured number. See `IDEAS.md` (2026-12-19, fourth pass) for why these and not others.

| File | What it is | Gate it must pass |
| --- | --- | --- |
| `gdn-fusion-strata-0007.md` | Design for the GDN window-kernel fusion set (the Strata-0007 shape, `research/12` §3c, open lever 1) | bit-identity of window vs steps (`window_vs_steps`), then `round_profile` A/B at 20K |
| `draft-tree-r3.md` | Notes for R3 tree verification (the +3.5 % O1 headroom) | `spec_equals_plain`, KL gate, then the endpoint |
| `gdn-prescale-form.md` | The MSInfer pre-scale output form (`out = qᵀ(gS) + δ(qᵀk)`, arXiv:2607.16831) — arithmetic change, not bit-exact | f64 ulp bound, then f64 oracle + KL (the window-vs-steps referee cannot judge a changed reference) |
| `qsa-shortprefix-bypass.md` | The QSA short-prefix indexer bypass (llama.cpp #33873, IDEAS item 96) — selection-exact path switch at short contexts | S5(c) premise first; then selection-exact A/B straddling the boundary, `window_vs_steps`, default off |
| `mid-draft-stop-trim.md` | The mid-draft stop-boundary trim (llama.cpp #32771's class, IDEAS item 223; #32771 merged upstream in-window, IDEAS item 241) — a stop-string/disconnect inside an accepted group still books the group's tail into the session; boundary-aware `OnTokens` + boundary checkpoint design | `spec_equals_plain`, stop-string parity with and without speculation, long-context quality suite, round-time A/B ≈ 0 |
| `mtp-draft-kv-window.md` | The MTP draft KV window (stew675 r626/PR #632's class, IDEAS item 240; r630/#635 added the named invalidation requirement, IDEAS item 252) — bound the drafter's KV view by a window on qwen4exp; drafter-side only, target arithmetic untouched by construction if proven | premise (`round_profile` drafter share at depth), draft-distribution KL/top-1 report, `spec_equals_plain`, endpoint A/B, default off |
| `draft-tree-plateau.md` | Draft-tree verification on hardware tile plateaus (PlateauTree, arXiv:2612.40521, IDEAS item 248) — the external design that addresses R3's measured failure modes (uniform-width acceptance loss, the write-then-repair conversion class, the per-branch GDN snapshot blocker); does not reopen R3's ship decision | S5(c) premise, `window_vs_steps` without the repair path, the `nv > 512` parity repro, GDN no-snapshot bit-gates, plateau calibration from the round log, endpoint A/B, default off |
## Not a patch: the standing measurement list this pass added

`docs/IDEAS.md` item 257 (llama.cpp #35715, 2026-12-25) records that a fused RDNA `MOE_GATE_UP` on
Qwen4-35B-A3B UD-IQ4_XS measured **2.5× slower** than its own two unfused `MUL_MAT_ID_VEC` on an
RDNA3 driver, with the mechanism named in the pipeline stats: 445 spills / 936 fills, 718 live
registers, 10,669 instructions — register pressure, not subgroup geometry (slow at every forced
subgroup size), and a split-K patch that removes the spills recovers only 1.8×, still short of
unfused. The device is an iGPU (INTEL_XE1, UMA, 32-wide subgroup), so it does not transfer as a
claim against gfx1100 — but it is a named counter-example to "the fusion is why", and MAD's own
fused decode family (`gemm_expgu_iq4_xs`, `gemm_exps`, `swiglu_pack`) has never had its spill counts
read. The reading belongs **inside S5(c)'s existing profile run** (the per-kernel `trunk_wait`
split, `docs/TODO.md`): spill counts beside the stage shares, no new box, no code. If a fused decode
kernel on this card is spill-bound, S5(c) will show it as a stage share that does not scale with
rows — and that is the one place a "unfuse it" experiment would come from.
