# PROGRESS — 2026-12-21 session: thirty-third web pass — the qwen4exp hc/delta-net fusion FR (#34187) prices the fusion family against MAD's own fused hc and GDN kernels from the RDNA3 side (+11–16 % tg128 externally), the LiteTree series (#35096) lands an external per-branch recurrent-state commit shape for the R3 plan, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-third pass ran after the
thirty-second pass's sources (~16:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#34187, #35096, #33745, #35442, #35443, #35434, the OpenCL view cluster, #35147, #35039, #34425,
#26291, #35440, #34309, #35433, #35438, #35428, #35283, #27428, #33871, #33743, #34862, #35389 and
the rest of the in-window batch), the full read of #34187 including all eight comments (the RX 580
reproduction, the sigmaSd power-profile note, the 780M KLD check, the one-token-per-step KLD table,
the 12-13 re-measure, the 12-20 `fast`-branch roll-up and the in-window Intel iGPU comment), the
#35096 and #33745 bodies, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search,
the HF `DSpine2` model search, the arXiv API (0 bytes — fourth consecutive flake), the HF daily
papers (50 entries) and two DDG sweeps (one with hits, one empty). Findings are written to
`docs/IDEAS.md` as the thirty-third pass (items 197–201); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **IS #34187** (updated in-window 17:01, full thread read) — fuse the qwen4exp hyper-connection
  mix and the delta-net prologue on Vulkan: the sigmaSd `fast` branch's five fusions measure
  **+11–16 % tg128 on this exact model** across three cards (RX 7600 XT, 780M iGPU, Intel Xe-LP
  iGPU), with the one-token-per-step KLD table settling that the logit-moving fusions sit at the
  same distance from a CPU reference as master's own existing fusions. Cross-checked against the
  tree: MAD **already ships the two fusions that matter** — `kernels/inc/hc_up.glsl` is the fused
  HC mixer part B (residual add + W_up GEMV + gated mix + inject in one dispatch) with the
  per-format fused `hc_up_*`/`hc_down_*` variants, and `kernels/gdn_delta.comp` runs state in place
  with the beta/softplus/decay prologue inside the scan. The external numbers are the strongest
  pricing yet of the fusion family on this card family and they raise the open GDN-fusion patch's
  (item 6, `patches/gdn-fusion-strata-0007.md`) expected value — without changing the plan. Item 197.
- **PR #35096** (LiteTree series 2/4, updated in-window) — CPU tree drafting/verification for
  Nemotron-H with explicit parent indices and **snapshot slots for per-branch recurrent-state
  commit**: an external reference for the per-branch GDN-commit mechanism MAD's open R3 tree plan
  is blocked on (different model, CPU step, one slot). It joins the R3 design's reference list;
  nothing reopens. Item 198.
- **PR #33745** (closed unmerged 12-19, updated in-window) — Vulkan fused MoE expert kernels
  (gate+up GLU, down+expert-sum), +5.6 % geomean on an RTX 5090: the fusion family again, carried
  by MAD already (`gemm_expgu`/`gemm_exps`, the fused quant GEMVs, `moe_combine`). Item 199.
- **The in-window batch** — SWA KV types (#35442, no SWA surface in MAD), the SYCL/Metal/OpenCL
  surfaces (#35443, #35433, #35439/#35441/#35437/#35435), the upstream Vulkan bug classes (#35434,
  #35147), the ggml-hardening/graph-reuse family (#35039, item 188), the CPU/RPC/loader clusters
  (#34425, #26291, #34862), the server-hardening and chat-parser surfaces (#35440, #34309, #35428,
  #35283), the multi-GPU and CUDA eval bugs (#27428, #33871), the Qwen4 template request (#33743 —
  MAD serves through its own route), the power note (#35438) and the residency re-pricing (#35389).
  Nothing touches the decode round or MAD's surface. Item 200.
- **Nulls**: every standing repo unchanged (137/94/42/111), the arXiv API returned 0 bytes a fourth
  time (the query stays on the source list), the HF papers' 50 entries carry one irrelevant hit,
  **DSpine2 still has no GGUF** (item 158's conversion-first note stands), and the DDG hits are all
  the under-VRAM/NVIDIA pricing band (5090/4070 SUPER/3060/Blackwell — no lever MAD lacks, the same
  spread items 159/184/195 priced). Item 201.

Nothing in the window was safe to write into the engine: the window's headline fusion FR prices a
family MAD already carries on the decode side, the LiteTree series is a design reference for the
open R3 plan rather than a lever, and the rest is closed-family pricing. No `patches/` file was
needed — there is no design to draft for a mechanism MAD already carries. **The 600 goal's
arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan
stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine
never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent AR3
session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth, thirtieth and
thirty-second passes did). The commit is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`, this
file); the working tree's uncommitted engine edits are the concurrent AR3 session's MTP-sidecar WIP
and stay out of it, as do the untracked `bench/results/*` dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; item 198's LiteTree snapshot-slot commit shape joins
  the R3 design's external-reference list.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the fourth 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's; its
  gates and commit are not part of this session.