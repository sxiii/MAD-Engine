# PROGRESS — 2026-12-21 session: thirty-fourth web pass — Strata 0.2.37 ships as the Qwen4-35B-A3B engine (the release tag lands in-window, published 18:16 UTC) and retires the standing "Strata cannot load it" note, its R9700 QSA H16 LDS-overflow fix cross-checks against MAD's wide top-k as absent by construction, its XTX in-place Q8_0 packing prices the under-VRAM family on MAD's own card, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-fourth pass ran after the
thirty-third pass's sources (~17:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35440, #34482, #30715, #35403, #35247, #33394, #35445, #12557, #34423, #31388, #21452, #35421,
#34342, #35231 and the just-pre-window tail), the Niko1221/Strata commit API — five commits the
standing records did not carry (the 0.2.37 release commit, the cuda12 dp4a guard, the 0.2.37 fixes
with the BF16 `blk.40` MTP quantization, the R9700 QSA fix and the control/qwen4 vision default) —
the full v0.2.37 release body (34 KB), the `qsa_select.cu` diff (full read), the `QWEN4_35B.md` and
`AMD_HIP.md` patches, the DrBoria gist (full read), the standing commit/PR APIs, the `qwen4exp`
repo search, the HF `DSpine2` search, the arXiv API (0 bytes — fifth consecutive flake), the HF
daily papers (50 entries) and two DDG sweeps. Findings are written to `docs/IDEAS.md` as the
thirty-fourth pass (items 202–206); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **Strata 0.2.37** (release commit `642d27b` 11:26 UTC + four follow-ups, tag `v0.2.37` published
  in-window 18:16 UTC) — Strata ships **Qwen4-35B-A3B engine 0.1.89**: 340 community PRs, multi-arch
  CUDA/HIP/SYCL/Metal, DFlash2 + `LOOK` suffix drafting, all four GSQ-RCO sizes, universal spill,
  and a ready-made `hip-rx7900` package. This retires `research/00`'s "Strata cannot load it" note
  (true when written, 2026-12-04) and item 137's baseline; the standing Strata note is re-based on
  `7c98495` (12-21 16:24). Every Qwen4-side lever lands in a family the records already closed or
  does not need: DFlash2 (MAD's replay verdict, items 154/179/189), `LOOK` suffix drafting (MAD's
  `--suffix auto` is the stronger form, item 184), GSQ-RCO conversion (MAD protects the UD-IQ4_XS
  file, item 186), universal spill (under-VRAM family — the release's own text says the pools are
  "100 % dormant when VRAM holds the full model", which is MAD's configuration), BF16 `blk.40` MTP
  quantization (MAD ships `mtp-q4k`). The RDNA3 table (RX 7900 XT PP +41–52 %, DF2 205.5/173.7 tok/s)
  prices the competitor from the card family side. Item 202.
- **Strata QSA H16 LDS-overflow fix** (`841d729`, R9700/gfx1201, full diff read) — the packed-word
  top-k histogram over-ran its LDS bins at block index ≥ 996 and the score kernels missed a
  `row < reach` bound; the fix masks and clamps. Cross-checked against MAD's tree this session:
  `kernels/attn_topk_wide.comp` is a three-pass masked radix select over the raw score bits with a
  2048-entry histogram whose bin index is always masked and key ranges bounded by `nv` — both bug
  classes **absent by construction**. The commit's FP16-score QSA band comment ("halves HBM traffic
  at 128K") re-prices the indexer-score family MAD already covers with F16 pooled keys (item 166).
  Item 203.
- **Strata's XTX measurement** (`STRATA_Q8_INPLACE=1`, measured on the RX 7900 XTX — MAD's own
  card): in-place Q8_0 dense packing reclaims 1,275 MiB for expert slots when the experts do not
  fit (121.2→128.3 tok/s with MTP on a 29.6 GiB Q6_K file). The under-VRAM/expert-slots family
  priced on MAD's card — MAD keeps all 17.4 GB of routed experts resident and carries no second
  packed copy to reclaim; no surface. Item 204.
- **The in-window batch and the DDG band** — imatrix tooling (#34482), CPU quant types (#30715),
  the CUDA/Metal/SYCL/Intel surfaces (#35247, #21452, #31388, #34423), the conversion-side rounding
  PR (#12557), the ggml-hardening family (#35421) and the rest: nothing touches the decode round or
  MAD's Vulkan surface. The DDG headline is the DrBoria gist — **376.7 t/s on the XTX with
  `Maggus407/AMD-XTX-Qwen4-Engine` commit `36ccb52`, MAD's own upstream lineage** — whose own A/B
  table (spec off 163.0; prose 258.9 / code 334.8 / predictable text 375.6) is the acceptance-
  dependent spread the records already carry (items 159/184/195). Item 205.
- **Nulls**: the arXiv API returned 0 bytes a fifth time (the flakiness note stands), the HF papers'
  50 entries carry no relevant hit, **DSpine2 still has no GGUF** (item 158's conversion-first note
  stands), the `qwen4exp` search top is still urakozz (item 111), and every other standing repo is
  unchanged (94/42/111). Item 206.

Nothing in the window was safe to write into the engine: the window's headline is a competitor
release whose every Qwen4-side mechanism is a closed family for MAD, the QSA fix cross-checks as
absent by construction in MAD's own wide-top-k shape, and the rest is pricing. No `patches/` file
was needed — there is no design to draft for a mechanism MAD already carries. **The 600 goal's
arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan
stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine
never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent AR3
session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth, thirtieth,
thirty-second and thirty-third passes did). The commit is docs-only (`docs/IDEAS.md`,
`docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are the concurrent AR3
session's MTP-sidecar WIP and stay out of it, as do the untracked `bench/results/*` dirs, the
untracked AR3 kernels/sources and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The standing Strata note is re-based on 0.2.37 (item 202): next passes track the Qwen4 engine
  0.1.89 line (`hip-rx7900` package included) as competitor pricing, not as a lever.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the fifth 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's; its
  gates and commit are not part of this session.