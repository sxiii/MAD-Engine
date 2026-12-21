# PROGRESS — 2026-12-21 session: thirty-seventh web pass — the OpenCL qwen4exp pair prices the sparse-attention and narrow-batch families against MAD's own shipped designs, the RDNA3 Vulkan coopmat zero-sign bug cross-checks as absent by construction, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-seventh pass ran after the
thirty-sixth pass's sources (~20:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#28356, #35463, #35464 and the ~55 more), two full reads (#35463, #35464) plus the #34760 and
#28356 bodies, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3,
thiefyzheng/scoria), the `qwen4exp` repo search, the HF `DSpine2` search, the arXiv API (0 bytes —
eighth consecutive flake) with the direct `cs.DC/recent` listing read, two abstracts fetched direct
(2612.31103, 2611.25813), the HF daily papers (50 entries) and three DDG sweeps. Findings are
written to `docs/IDEAS.md` as the thirty-seventh pass (items 215–219).

## Result: no crate code changed, by design

- **The OpenCL qwen4exp pair** (#35463, #35464, both new in-window, both for the same architecture
  MAD serves) — prices closed families against MAD's own designs: #35463's sparse-FA `n_kv_max`
  hint fix (2.67× prefill / 2.30× decode at 32K on Adreno X2-90) is a backend-that-never-implemented-
  sparsity bug class next to MAD's indexer-driven sparse attention as the shipped design, and its
  "gather the visible cells under half the cache" shape is MAD's own indexer gather; #35464's
  narrow-batch GEMM/GEMV routing (the 260-row hyper-connection projections, the 2–8-column verify
  GEMVs, +3.7 % decode from a 4-row q4_K GEMV on a 4-layer test model) re-prices the LPR/VLPR/
  COLZ skeleton and C5's measured 2–4-row verify shape on Adreno's dp4a/coopmat surface, which does
  not transfer to RADV Vulkan wave32. Item 215; no code.
- **The RDNA3 Vulkan coopmat1 zero-sign bug** (#34760) — 1 fp16 ulp output changes on RDNA3/3.5
  when a −inf-masked cell holds a negative V (0 × negative V = −0 in the fp16 P·V accumulator).
  Cross-checked against the tree this pass: MAD's attention never forms a masked P×V product
  (`pf_attn_q8.comp`'s `c0c != NONE ? … : 0.0` guards), its accumulators are f32 (hi/lo split)
  behind MAD_VERIFY's same-bits parity gates — the class is absent by construction and gate-covered.
  It joins the nan_check triage notes. Item 216; no code.
- **The two papers** (2612.31103 joint runtime expert-count/precision on Jetson/Pixel; 2611.25813
  G-MTP for Gemma) — both architecture/training-side: the first is the under-VRAM/offloading family
  plus the S3-closed decision-time controller class on a device class MAD is not (MAD is
  VRAM-resident), the second's "bypass the drafter prefill" premise is the separate-drafter shape
  Spec-MK priced against MAD's single fused round (item 212). Item 217; no code.
- **The in-window batch, nulls and standing items**: the ~55-item batch (#28356 reasoning-budget
  FORCING — server/template surface on a different model, MAD's template crate just re-validated at
  `a9870cc`; #35456 keep-alive; #35362/#34494 fusion pairs; #34291 GCN MMVQ; the CUDA/Metal/SYCL/
  Adreno clusters; the hardening tail) transfers nothing. Nulls: arXiv 0 bytes ×8 (the direct
  listing worked again), DSpine2 still GGUF-less (item 158), `qwen4exp` still urakozz-topped at
  12-21 06:16 (item 111), every standing repo unchanged (Strata `7c98495` 12-21 16:24, scoria
  12-15, the rest as carried), the DDG band the usual pricing (the dual-XTX 127.5/176 multi-card
  case below MAD's single-card band). Items 218/219.

No `patches/` file was needed — nothing in the window proposes a mechanism MAD does not already
carry or close, and the one cross-check (#34760) confirms the tree is immune by construction.
**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route
stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file), so no crate lint applies to it. The commit stays
docs-only; the working tree's uncommitted edits (`heat.json`, `tools/run-qwen4-online-300k.sh`)
and the untracked `bench/results/*` / tool dirs stay out of it.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The #34760 zero-sign class stays in the nan_check triage notes (item 216) — if a future RDNA3
  driver change moves MAD's own attention numbers, check signed-zero handling first.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the eighth 0-byte answer; the direct
  `cs.DC/recent` listing is the known fallback (it yielded item 217's papers).
- The OpenCL qwen4exp pair (item 215) is worth re-checking only if llama.cpp ever lands a Vulkan
  sparse-FA equivalent — MAD's sparse path is already the design, not a hint fix.