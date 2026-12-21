# PROGRESS — 2026-12-21 session: thirty-sixth web pass — scoria, a second from-scratch engine for exactly this model on exactly this card, prices below MAD's band (MTP 190-290 vs 310-340) with every mechanism in a closed family (prefill-side WMMA built, decode WMMA measured row-waste, T2 tiered cache, depth-2 MTP, protected UD-IQ4_XS), the two Dec-18 spec-decode papers price the separate-draft and fixed-shape families against MAD's single fused round and batch-1 design, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-sixth pass ran after the
thirty-fifth pass's sources (~19:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35455, #35421, #35454, #35453, #35431, #35020, #35451, #35450, #32758, #35452, #28777, #35430,
#33375, #35031, #33646, #31968, #35449, #35432, #33475, #35448, #34961, #31509 and the
just-pre-window tail), four full reads plus the #32758/#35452 bodies and the #31509 comment tail,
**the scoria.wzh.ng site (full read) and the thiefyzheng/scoria repo API**, the standing
commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3), the `qwen4exp`
repo search (after one rate-limit retry), the HF `DSpine2` search, the arXiv API (0 bytes —
seventh consecutive flake) with the direct `cs.DC/recent` listing read and the two speculative-
decoding abstracts fetched direct, the HF daily papers (50 entries) and two DDG sweeps. Findings
are written to `docs/IDEAS.md` as the thirty-sixth pass (items 211–214).

## Result: no crate code changed, by design

- **scoria** (`thiefyzheng/scoria`, v0.2.2, MIT, created 12-09, last push 12-15 23:17 UTC) — a
  from-scratch C++/HIP engine "built specifically for RDNA 3's `v_wmma_f32_16x16x16_f16` and 96
  MiB Infinity Cache" for exactly this model on exactly MAD's card: plain decode ~163/174, MTP
  `--mtp 3` ~209 bench (190–290), prefill 5,760 @ 8K / 3,782 @ 250K, 1M-context decode 74.8
  tok/s bit-exact via host-RAM QSA KV streaming with a direct-mapped hot-group cache, and a 5.31
  bpw IQ5_KS/IQ5_K default pack (code KLD −13 % vs UD-Q4_K_XL). The decode prices **below MAD's
  measured 310–340**, and every mechanism is a closed family: MAD's WMMA surface is built on the
  prefill side (B1/F6/B3) with the decode side measured against it ("WMMA wastes 12 of 16 rows at
  ≤ 4 columns", C5), the conversion packs hit the protected UD-IQ4_XS file (item 186), the KV
  streaming is the T2 tiered cache MAD ships (item 11), the MTP-expert VRAM borrow during prefill
  is the drafter-contention premise the DFlash2 replay verdicts priced, and `--mtp 3` is the
  depth class S3 closed (item 10). Item 211 — recorded as a new standing competitor; no code.
- **The two Dec-18 spec-decoding papers** (Spec-MK, arXiv 2612.30452; Padding-Aware Adaptive,
  arXiv 2612.31105, abstracts direct after the API's seventh 0-byte answer): Spec-MK fuses draft
  + verify + acceptance + KV correction into one persistent MegaKernel on a B200 with a
  separate EAGLE3 draft model (1.24–1.33×) — MAD's drafter is the in-file MTP block inside the
  single fused round, so there is no separate draft work to overlap; its prearranged fallback
  chain joins the R3 external-reference list next to LiteTree (item 198) and the quivent
  notebook (item 209). Padding-Aware reuses fixed-shape padding positions for verification on an
  H200 batch server — MAD is batch-1 (item 153) and the acceptance-predictive depth control is
  the S3-closed decision-time class. Item 212; no code.
- **The in-window batch**: the ggml-alloc broadcast pair (#35455/#35421, item 188's family), the
  CUDA dp4a/copy fixes (#35431/#35454), the quantize/convert tooling (#35449/#35450), TiDAR for
  Zaya 1.5 (#35031 — different model, speculation family closed at M1/R3), the HIP DPP warp-reduce
  (#33375 — the author's own "gains are small or even none", CDNA wave64 purpose, HIP surface),
  the Vulkan epilogue view fix (#35448 — upstream meta-backend bug class; MAD's kernels are
  parity-gated), the Muse Glimmer DFlash2 crash pair (#35452/#28777 — different model, closed
  DFlash2 family), the THP cache-state option (#32758 — server surface) and the 680M NaN now
  traced to a Mesa ACO `s_waitcnt_depctr` patch on GFX10_3 (#31509 — driver-side, different chip,
  joins the nan_check triage notes). Nothing touches the decode round or MAD's Vulkan surface.
  Item 213; swept.
- **Nulls and standing items**: every standing repo unchanged (Strata top `7c98495` 12-21 16:24 —
  item 202's re-base stands), DSpine2 still GGUF-less (item 158), `qwen4exp` still urakozz-topped
  at 12-21 06:16 (item 111), the arXiv API 0 bytes a seventh time (the direct listing worked and
  yielded item 212), the HF papers' 50 entries irrelevant, and the DDG band the usual consumer /
  under-VRAM pricing plus Basalt (NVIDIA Blackwell, already carried at item 201). Item 214.

No `patches/` file was needed — there is no design to draft for a mechanism MAD already carries,
and nothing in the window proposes a new one. **The 600 goal's arithmetic stands as item 162
priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree
→ S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit (the concurrent AR3
session's MTP-sidecar WIP included); the diff is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`,
this file), so no crate lint applies to it. The commit stays docs-only; the working tree's
uncommitted engine edits are the concurrent AR3 session's and stay out of it, as do the untracked
`.pi/` dir and `bench/results/*` dirs and the modified `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The standing competitor list gains **scoria v0.2.2** (item 211): track it as pricing, not as a
  lever; its site/repo were quiet since 12-15 23:17 UTC.
- Spec-MK's prearranged fallback chain joins the R3 design's external-reference list (items 198,
  209, 212).
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the seventh 0-byte answer; the direct
  `cs.DC/recent` listing is now a known fallback.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.
