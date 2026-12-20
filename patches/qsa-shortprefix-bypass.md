# Design: the QSA short-prefix indexer bypass — NOT BUILT

Status: design only, 2026-12-20 (fifteenth web pass, IDEAS item 96). Source:
llama.cpp issue #33873 (`qwen4exp : bypass QSA lightning indexer when all pools
fit in top_k`, open, lossless there: 64/64 greedy token parity). No code here.
Kernel/dispatch work — unverifiable without the card, so it waits in `patches/`
like every other unbuilt kernel idea.

## Why

On the 10 full-attention (QSA) layers the sparse indexer scores and top-k-selects
which KV cells attention reads. When the live context is short enough that
*n_pool ≤ indexer_top_k / kpool*, every causal cell fits inside the selection —
the indexer's whole subgraph (Q projection, RMS norm, RoPE, scoring, top-k, mask
scatter) is provably redundant work: the mask is "everything". #33873 replaces the
subgraph with a direct causal mask and keeps the raw/pooled indexer key writes
intact, so once the context grows past the boundary the selection resumes exactly
where it left off.

MAD's analog: the indexer feeds the `attn_topk*` → `attn_sparse` family
(`kernels/attn_topk*.comp`, `attn_sparse.comp`, window siblings). The records
already price the indexer *at depth* (379–393 → 138–139 µs at 20K after the
topk retune); what is unpriced is the indexer's share of the ~7.7 ms round at
*short* contexts (copy / toolcall workloads), where the round's fixed terms
dominate and every µs of prologue is a larger fraction.

## Why it is not in the tree

- It changes what runs per round as a function of context length — a dispatch
  path switch. That is exactly the class item 31's gate note (Kintsugi #43) and
  the shape-invariance discipline forbid shipping unverified: the bypassed path
  and the indexed path must produce bit-identical selection at the boundary.
- No card this session; the engine's rule is that a kernel is not "faster" until
  it matches the reference, and nothing kernel-shaped can be gated cardlessly.

## What it would take

1. Premise first, on paper then cardless: the short-context `trunk_wait` profile
   (S5(c), already the open measurement) must show the indexer share at ≤ 20K is
   worth a path at all. If it is under ~0.2 ms/round the idea dies here.
2. The bypass must be *selection-exact*: same key writes (raw + pooled), same
   tie-breaking as `attn_topk` at the boundary cell, so tokens cannot move. The
   gate is `window_vs_steps` plus an A/B of bypassed vs indexed decode across the
   boundary context lengths (the sweep must straddle `indexer_top_k / kpool`).
3. One switch beside the plain path, default off, per the patches/ contract.

## Honest expectation

Small in MAD's terms. #33873's +26 % is a CPU/UMA card where the indexer subgraph
is a large share; MAD's indexer at depth is already 138–139 µs, and the round is
bandwidth-bound on expert+dense mass. The win would be tens of µs at short
contexts at best — worth pricing in the S5(c) run, not worth a project of its own.