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
| `rdna3-few-waves-occupancy.md` | A per-shape occupancy cap for the decode window's mat-vec kernels (stew675 wip #636's class, IDEAS item 262; the records' own item-18 knob) — seven shipped shapes compile at 192 VGPRs / 8 waves per SIMD over the 96-VGPR default line, and `Gpu::kernel` passes no pipeline cache and no flags; the external pricing is +6…+11 % bit-identical on a 7900 XTX | per-kernel bit-identity, the shaderstats no-spill rule, the endpoint/round referee (the 2026-12-19 lesson: a kernel-local win can lose at the round), `spec_equals_plain`, default off |

## Closed here without a patch: the fused-MoE spill class (llama.cpp #35715, 2026-12-25)

`docs/IDEAS.md` item 257 records that on an RDNA3-class driver a fused `MOE_GATE_UP` for
Qwen4-35B-A3B UD-IQ4_XS measured **2.5× slower** than its own two unfused `MUL_MAT_ID_VEC`, with the
mechanism named in the reporter's pipeline stats: 445 spills / 936 fills, 718 live registers, 10,669
instructions — register pressure, not subgroup geometry (slow at every forced subgroup size), and a
split-K patch that removes the spills recovers only 1.8×, still short of unfused.

Answered against MAD's own kernels the same day, cardlessly (`tools/shaderstats.sh`, RADV's null
winsys — it asserts `RADV_FORCE_FAMILY` is set precisely so it cannot open the card), wave32 at the
shipped shapes:

| kernel | VGPRs | waves/SIMD | spilled | scratch | instructions | LDS (B) |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm_expgu_iq4_xs` (fused gate + up + SwiGLU) | 192 | 8 | **0** | **0** | 5,539 | 32,768 |
| `gemm_exps_iq4_xs` | 168 | 9 | **0** | **0** | 767 | 17,408 |
| `gemm_exp_iq4_xs` | 144 | 8 | **0** | **0** | 755 | 32,768 |
| `gemm_expi_q4_k` | 168 | 9 | **0** | **0** | 1,068 | 19,456 |
| `gemm_exp_q4_k` | 96 | 8 | **0** | **0** | 759 | 32,768 |

Two things follow, and neither is a patch:

1. **The class does not apply at MAD's shipped shapes.** Zero spilled VGPRs and zero scratch on all
   five coopmat expert kernels, against the reporter's 718 live registers and 445 spills. The
   standing rule already owns this: `tools/shaderstats.sh`'s contract is "a shape that spills is
   rejected", so any future fusion — a decode-side gate+up coopmat kernel in stow675 r628/PR #629's
   shape, say — is screened cardlessly before it is ever timed.
2. **The fused coopmat family is prefill-only here.** The decode round's routed experts run as
   per-row matvec kernels (`mv_q8_0` / `mvd_*`: 96 VGPRs, 0 spills at 1–4 columns in the window
   census) beside separate `swiglu` / `moe_combine` dispatches — so MAD's decode sits on the
   *unfused* side of #35715's comparison, which is the side that was faster on the reporter's
   device. There is no decode-side exposure to close, and no reason to reach for a fused decode
   MoE kernel on the strength of that issue.

The one number worth keeping is that `gemm_expgu_iq4_xs` sits exactly at the 32 KB
workgroup-shared-memory line the records price as a halving cliff (above 32 KB halves a kernel's
speed: 35.8 KB → 67 ms against 19.5 KB → 43 ms for the same work). That kernel wins anyway (F13:
86–90 → 62–65 ms per 2,048-token chunk; cold prefill 4,587 → 4,857–4,878 tok/s on `long`), so the
line is not binding at this shape today — but a fusion that pushes past 32 KB of LDS is a different
experiment from one that pushes VGPRs, and the census is where both are caught.