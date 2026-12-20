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