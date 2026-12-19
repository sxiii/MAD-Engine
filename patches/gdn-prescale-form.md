# Design: the GDN pre-scale output form (MSInfer) — NOT BUILT

Status: design only, 2026-12-19 (fourth web pass). Source: arXiv:2607.16831
(MSInfer, the MLSys 2026 FlashInfer Contest Gated DeltaNet report), §3.2.
No code here. This is an *arithmetic* change, not a launch-geometry one — it
is deliberately kept out of `gdn-fusion-strata-0007.md`, whose every piece is
bit-exact-first.

## Why

The contest report's one shared algebraic simplification: pre-scale the state
by the gate and compute the output as

    out = qᵀ(gS) + δ(qᵀk)        with  S' = gS + kδᵀ

instead of taking a second full dot product against the *updated* state. In
MAD's window kernel (`kernels/inc/gdn_delta_win.glsl`) the incumbent form per
column is

    s = s * decay;  kv = Σ s·k;  d = (v − kv)·β;  s = s + k·d;  o = (Σ s·q)/√128

so every new column pays two state-sized reductions (`Σ s·k`, then `Σ s·q`
after the update). The pre-scale form replaces the second one with `qᵀk` —
a k-space dot that shares its input reads with `kv` — plus one state-scaled
dot against the *decayed* state. MSInfer measured this as the decode-and-
prefill-shared win; for prefill it removed a second full output dot per token.

## Why it is not in the tree

The form is algebraically equal but **not bit-equal**: the sum `qᵀ(gS) + δ(qᵀk)`
associates the float additions differently from `(gS + kδᵀ)·q`, which is what
`gdn_delta_win.glsl`, the step kernel (`gdn_delta.comp` / `gdn_delta_win`'s
sibling) and the CPU reference all compute. The engine's hard rule is the
bit-identity of window against steps (`window_vs_steps`) and, for anything
that moves arithmetic, the KL gate. Shipping this form means changing the
reference arithmetic too — a quality decision, not a tuning one.

## What is honestly expected

Modest, and not yet measured. The window has ≤ 4 columns and one state read
per layer-round already (the lazy commit); the saving is one reduction per
column, not a bandwidth class. MSInfer's headline gains were structural
(chunk/WY prefill, V-split); the algebra was the shared piece. The report's
own lesson (§6.1) — decode was shape-dispatch, prefill was structural — points
at the fusion set first; this form is a candidate *after* it, or inside R3's
tree where per-branch state dots multiply.

## If it is ever built, the order

1. Host-side: compute both forms in f64 on the existing parity fixtures
   (`greedy_long_context` and friends) and bound the ulp distance; expect
   ≤ 1–2 ulp, any larger means a wrong form.
2. Change `gdn_delta_win.glsl` *and* the CPU reference together, behind the
   repo's usual switch pattern; `window_vs_steps` then compares two changed
   kernels — it stays green only if both moved identically, which is exactly
   the wrong referee. The referee becomes the f64 oracle + KL, per the
   number-format rule (CLAUDE.md: "for any number-format change, passes the
   KL gate").
3. Only then measure `round_profile` A/B at ≤ 20K and 262144.