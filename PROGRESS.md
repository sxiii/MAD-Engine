# PROGRESS — 2026-12-22 session: fortieth web pass — two new standing sources land on MAD's own card class (the strata-gfx1100 fork: prefill-only, decode in spread below MAD's band; the Avalon llama.cpp fork: RAM-experts at 151 t/s on a 7900 XT), both price closed families; the in-window llama.cpp batch is the OpenCL/SYCL/Metal/CUDA bands — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fortieth pass ran on the window
≈01:25→02:25 UTC 12-22: the llama.cpp issue/PR list updated in-window (36 items incl. #35480,
#35479, #35478, #35392, #35355, #35175, #35030, #34949, #30646, #28446 and the in-window
updates/closures of the #35441/#35439/#35437/#35435 OpenCL view pair), the six new/updated bodies
(full or lead read), the standing commit APIs (all unchanged), the `qwen4exp` search (still
urakozz-topped), two DDG re-surfaced repos checked direct, the HF `DSpine2` search (still
GGUF-less), the arXiv API (0 bytes — eleventh flake) with the direct `cs.DC` listing fallback
(worked, ~50 titles, all scheduler/distributed/MoE-systems), the HF daily papers (no relevant hit)
and the DDG sweeps. Findings are in `docs/IDEAS.md` as the fortieth pass (items 226–228); the
full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; two repos join the standing list

- **carrotciallo/strata-gfx1100** — Strata fork tuned for MAD's card class (7900 XT, gfx1100,
  HIP, Qwen4-35B-A3B): PP890 fused-MoE + #8433 GEMM prefill kernels, prefill +30–114 % (PP890
  +48 % at 4K), **decode unchanged** (147–313 tok/s across runs, below MAD's 310–340 band).
  Prefill is not the 600 bottleneck; the family is MAD's own shipped WMMA prefill (item 162).
- **freriadoc/Avalon** — active llama.cpp fork (665 stars) with experts in host RAM:
  Qwen4-35B-A3B 151 tok/s on a 7900 XT. The under-VRAM/offload trade MAD deliberately does not
  make (VRAM-resident experts, items 191/192/204/211).
- **The batch** — #35030 (OpenCL KV-shift CPY), #35355 (SYCL FA mask wrap), #35480 (Metal row
  guard), #35479 (CUDA VRAM leak), #30646 (Adreno narrow-q4_0 pp band), #35392 (scripts),
  #35175/#34949 (CUDA Pascal): nothing on the decode round or MAD's Vulkan surface.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in `patches/draft-tree-r3.md`).
No GPU touched, the serving route stayed up, the engine never ran with a model.