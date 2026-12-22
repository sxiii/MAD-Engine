# PROGRESS — 2026-12-22 session: thirty-eighth web pass — the qwen4exp draft-mtp kpool crash pair (#35474 + #30860) prices the ggml-alloc leaf-input bug class against MAD's own no-ggml MTP path as absent by construction, the in-window batch and the standing sources transfer nothing, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-eighth pass ran after the
thirty-seventh pass's sources (~22:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35475, #35474, #35473, #35472, #35471, #35470, #35469, #35468, #35467, #35466, #35465, #35463,
#35445, #35431, #35332, #35229, #35196, #35189, #35088, #34869, #34823, #34742, #34721, #34534,
#34494, #34450, #34298, #34291, #34187, #33992, #33640, #32764, #31484, #30860, #30185, #28356),
the #35474 full body and the #30860 comment thread (all 8 comments, the last landing in-window),
the #34187 comment tail, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-
rdna3, thiefyzheng/scoria), the `qwen4exp` repo search, the HF `DSpine2` search, the arXiv API
(0 bytes — ninth consecutive flake), the HF daily papers (50 entries) and the DDG sweeps. Findings
are written to `docs/IDEAS.md` as the thirty-eighth pass (items 220–222).

## Result: no crate code changed, by design

- **The qwen4exp draft-mtp kpool crash pair** (#35474 new, #30860 updated in-window) — a new
  root-caused report on the standing startup abort, both in llama.cpp's ggml meta-backend for the
  architecture family MAD serves: `pool_mask` is a leaf-only graph input that grows with the
  pooled-block count while `ggml_gallocr_needs_realloc()` never checks graph leaves, so the stale
  region overruns the adjacent `tokens` input and `get_rows` reads F16 mask data as a token id.
  Cross-checked against the tree this pass: MAD has no ggml at all (the `quant` crate only
  replicates dequantisation bit-exact), its MTP draft is its own single fused round
  (`crates/engine/src/decode/mtp.rs`'s explicit `record`/`record_append` into append-only cache
  cells), and the verify-every-draft exactness rule plus the same-bits parity gates would catch
  any corrupted draft input anyway — the class is absent by construction. It joins the
  ggml-hardening family (items 188/200). Item 220; no code.
- **The in-window batch** — #35475/#35473 (server surfaces), #35472 (SYCL tidy), #35471/#35470/
  #33640/#31484/#30185 (OpenCL Adreno), #35469/#35468/#35467/#34534 (CUDA/HIP), #34823 (ggml-hrx),
  #34742 (the SSD Mamba-2 prefill offload family), #34721/#34291 (the GCN Vulkan surface, priced
  like #34261 at item 191), #34298/#32764 (webgpu), the quantize/config/tool band (#35196/#34450/
  #35229/#35088/#35466/#35465), plus the in-window updates of the already-priced #35463/#35431/
  #35189/#34494/#34869/#34187/#28356 (items 215/213/218/205/197) — transfers nothing. Item 221.
- **The nulls and standing items**: arXiv 0 bytes ×9 (the direct `cs.DC/recent` listing stays the
  known fallback), the HF daily papers' 50 entries carry no relevant hit, DSpine2 still GGUF-less
  (item 158), `qwen4exp` still urakozz-topped at 12-21 06:16 (item 111), every standing repo
  unchanged (Strata `7c98495` 12-21 16:24, stew675 12-20 21:53, sinference #62 of 12-19,
  rdna3-qwen4-opt 12-07, cennac 12-20, Sikianri 12-06, scoria 12-15), the DDG sweeps returned
  nothing new. Item 222.

No `patches/` file was needed — the window's only design-content item (#35474) is a bug class MAD
is immune to by construction, and nothing else proposes a mechanism MAD does not already carry or
close. **The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the
7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in
`patches/draft-tree-r3.md`). No GPU touched, the serving route stayed up, the engine never ran
with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file), so no crate lint applies to it. The commit stays
docs-only; the working tree's uncommitted edits (`crates/engine/src/decode/prefill/attn35d.rs`,
`run35d.rs`, `crates/gpu/src/record.rs`, `record/trace.rs`, `heat.json`,
`tools/run-qwen4-online-300k.sh` — the concurrent AR4 long-prompt hang debug session's PF_ATTN_STAGE
/ MAD_SYNC_K instrumentation) and the untracked `bench/results/*` / tool dirs stay out of it.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The #35474/#30860 pair stays as the ggml-hardening family's qwen4exp draft-mtp instance (item
  220) — if MAD ever grows a shared-input surface, the leaf-growth class is the shape to re-check.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the ninth 0-byte answer; the direct
  `cs.DC/recent` listing is the known fallback.
