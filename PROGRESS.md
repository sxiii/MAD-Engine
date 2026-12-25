# PROGRESS — 2026-12-26 session: seventy-third web pass — an empty window on every axis: the llama.cpp list is quiet at/after 00:00 UTC and its un-tallied 22:53–23:29 tail is thirteen updates in families the records already price (four CPU/ARM, three Intel/Adreno GPU, the offload family twice, the graph family twice — including the closed #35719 coopmat1 zero-sign fix the thirtieth pass already cross-checked as absent in MAD's NONE-guarded f32 attention — the reader family and a conversion); #33673's in-window comment deepens the qwen4exp MTP crash thread into a HIP graph-exec-update segfault on gfx1201, an axis MAD's graphless Vulkan / no-ggml MTP / single-stream path does not carry; stew675's only move is an untagged whitespace-cleanup commit; DSpine2's thirtieth GGUF-less pass; both arXiv feeds flaked; DDG blocked on both endpoints — docs only, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The seventy-third pass ran on the window
≈00:00 UTC 12-26 → 00:30 UTC 12-26, plus the un-tallied 22:53–23:29 tail of the prior window's read: the
llama.cpp issue/PR list (**zero** updates at/after 00:00 UTC; **thirteen** un-tallied updates in the prior
span — #35915, #35914, #33907, #35912, #33673, #35878, #32946, #33327, #35913, #34219, #27861, #35039,
#35719), the stew675 release API (**unmoved** — r641 still newest) and commit list (**one untagged move**
— `3821034ce`, whitespace/newline-warning cleanup, no kernel semantics), Brontir/NInferno's issue list
(unmoved — newest 12:41 UTC), the DSpine2 model API (unmoved, still safetensors-only), `git fetch crimson`
(unmoved at `26954af`), the arXiv RSS on cs.CL and cs.LG (both flaked to 0 bytes — forty-first/forty-second
consecutive), the HF daily-papers API (50) and three DDG sweeps (**blocked** — both html and lite endpoints
returned ~15 KB shells with zero result anchors, a new failure mode, recorded as a tooling null). Findings
are in `docs/IDEAS.md` as the seventy-third pass (items 391–392).

## What the window added

- **The un-tallied llama.cpp tail** (item 391) — thirteen updates, every one a family the records already
  price: #35915/#33907/#32946/#34219 the CPU/ARM backends MAD does not carry; #35914/#35878/#35913 the
  Intel Xe1 / Adreno OpenCL backends; #33327/#27861 the host-expert-cache/offload family the VRAM-resident
  rule declines; #35039 the graph family absent by construction (item 253's shape); **#35719** (closed) the
  RDNA3 coopmat1 masked-V zero-sign fix for #34760 — the same bug the thirtieth pass cross-checked as
  absent by construction in MAD's NONE-guarded f32 attention, its closure changing nothing on MAD's side;
  #35912 the reader family's next price; #35911 a Voxtral conversion bug, n/a.
- **#33673's in-window comment** (item 391) — the standing qwen4exp MTP IMA thread gains a Linux/`server-rocm`
  repro on a Radeon AI PRO R9700 (gfx1201): the host segfault lands in `hipGraphLaunch` after
  `hipGraphExecUpdate` has returned; `GGML_CUDA_DISABLE_GRAPHS=1` silences it. Two axes MAD does not carry
  (HIP graph-exec-update machinery, `-np 2` multi-slot); the transfer is only the standing cached-state
  rule — a reused execution object must be re-validated against every invalidating input.
- **The nulls** (item 392) — stew675's untagged r642 commit moves no number (r640's few-waves line, item
  384, remains the newest decode-relevant move); NInferno unmoved; DSpine2 unmoved and still
  safetensors-only (the **thirtieth GGUF-less pass**, item 158's blocker and its 362–425 tok/s projection
  standing); Crimson unmoved; both arXiv feeds flaked; the HF band the re-appearances (The 2KB Token
  seventh time, ReSink, DESA, Polyphase Looped LMs, Looped WSP — all tallied); DDG blocked on both
  endpoints across all three sweeps.

## What shipped

No engine code and no patch line — the window is empty on every axis, the un-tallied tail is closed
families or axes MAD does not carry, and nothing in it is a candidate for `patches/` either (#33673's
crash rides HIP graph machinery MAD's graphless path does not have). The honest output is the ledger entry
alone (the same shape as the sixtieth and seventy-second passes):

- `docs/IDEAS.md` — the pass, items 391–392.
- `PROGRESS.md` — this report.

The 600 goal's arithmetic stands as item 162 priced it and the plan stands unchanged (**R3 tree → S5(c)**,
with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). `cargo check
--workspace` green; the serving route stayed up and the card was not touched (no GPU work was needed or
authorized this session); the pre-existing Glimmer dirty worktree is untouched, and only this session's
files were committed.