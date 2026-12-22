# PROGRESS — 2026-12-22 session: forty-first web pass — stew675/llama-cpp-rdna-boosts (625★, pushed in-window) joins the standing list: the most active RDNA patch series on exactly MAD's card class and model family, every block in a family MAD already ships or declines; the qwen4exp CUDA IMA thread (#33871) deepens into a drafter-triggered FA-kernel fault — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The forty-first pass ran on the
window ≈02:25→03:25 UTC 12-22: the llama.cpp issue/PR list updated in-window (40 items incl.
#34298, #35484, #35474, #35384, #34165, #35483, #33871, #33780, #35481, #35270), the six new/updated
bodies (full or lead read, incl. all 11 comments of #33871), the standing commit APIs (all
unchanged), the `qwen4exp` search (still urakozz-topped), the HF `DSpine2` search (still
GGUF-less), the arXiv API (0 bytes — twelfth flake) with the direct `cs.DC` listing fallback
(worked, 50 titles), the HF daily papers (no relevant hit) and the DDG sweeps. Findings are in
`docs/IDEAS.md` as the forty-first pass (items 229–231); the full report is appended to
`docs/PROGRESS.md`.

## Result: no engine code changed; one repo joins the standing list

- **stew675/llama-cpp-rdna-boosts** (item 229) — 625 stars, pushed 12-22 01:26 UTC, a 21-block
  RDNA patch series (weekly re-cut onto a pinned llama.cpp base) for gfx1100/1150/1151/1200:
  RDNA-tuned FA, MMB quantized prefill GEMM, k-quant decode, chunked GDN prefill, MoE host tier,
  MTP draft depth, qwen4exp support, streamed KV, APU expert store / host-expert pool, under an
  explicit numerics-assurance mantra. Every family is already priced on MAD's side (single fused
  MTP round; WMMA-prefill family B1/F6/B3; the under-VRAM/offload trade MAD does not make —
  items 1/13/162/191/204/211/226). Its in-flight `wip/kv-window-parity` bug (graph capture
  declined → stage overlap lost) is a third independent sighting of the submission-boundary-
  sensitive long-GPU-work class — next to AR4's radv wedge (closed today, ac44195) and #33871's
  CUDA race.
- **#33871 deepened** (item 230) — the qwen4exp CUDA illegal-access thread: drafter triggers the
  fault, the faulting node is the target model's SWA `FLASH_ATTN_EXT` MMA f16 kernel (head 128,
  verify batch), a race keyed on ubatch size, present on Linux too; #35474's new comment pins the
  kpool crash root cause to `ggml_gallocr_needs_realloc` ignoring graph leafs (fix PR #33921) —
  both re-price the crash family MAD's no-ggml, verify-every-draft path is absent from by
  construction.
- **The batch and nulls** (item 231) — #35484/#35384/#34165/#35270/#34298 and the OpenCL/Adreno/
  convert/server tail touch nothing on the decode round; Spec-MK (arXiv 2612.30452) prices against
  MAD's single fused round and the forbidden persistent-kernel family; arXiv API 0 bytes ×12,
  direct cs.DC listing worked; DSpine2 GGUF-less; qwen4exp search unchanged; every standing repo
  unchanged; DDG re-surfaced only the standing band (Junie expert-caching 167 t/s on a 12 GB card,
  hon6 Strix Halo — both closed families).

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in `patches/draft-tree-r3.md`).
No GPU touched, the serving route stayed up, the engine never ran with a model.

## Addendum 2026-12-22 14:02+14:50 — drafter acceptance sweep: two card cycles, measured, no code changed

The user asked for drafter-acceptance experiments. Two sweeps on the XTX (clocks pinned high, one
card cycle each, `tools/acceptance-sweep.sh` and `tools/acceptance-sweep-tools.sh`, summarized by
`tools/acceptance-summary.py`), commit c171bd4, serve config `--spec 2 --margins 0.5,1`, drift
checks (serve run first and last) agree within 0.3 tok/s in both.

**Run 1 — prose/code (copy/long/reason, `bench/results/acceptance-20261222-140252`):**
`--spec-adaptive`, `CRIMSON_DRAFT_BRIDGE=1` and `--no-suffix` are byte-identical to serve —
adaptive capping only engages with tool region markers and the bridge extends *suffix* proposals,
neither has anything to act on in these workloads. `--mtp-q4k` is noise (−0.5 pp copy, +0.1 reason).
**`--spec-tree` is a regression here**: acceptance 53–58 % vs 74–82 %, med 266–280 vs 301–312 tok/s
(more drafts, 2 618–2 733/row, fewer accepted) — the R3 tree draft stays a draft until its plan
(`patches/draft-tree-r3.md`) lands; the current verify path does not pay for itself on prose.

**Run 2 — agentic tool-call replays (qwen-toolcall/patch/memory + multilingual canary,
`bench/results/acceptance-tools-20261222-145021`):** the flags finally fire.
**The serving config beats the automatic default where it matters**: qwen-toolcall med
381.5 tok/s at 90.9 % acceptance (`--spec 2 --margins 0.5,1`) vs 346.0 at 73.4 % (auto depth ≤3,
margins 0.5,1,2) — **+10 % on tool-call decode**. `--spec-adaptive` on top of serve changes nothing
(90.9 %, 381.5 — identical counts), and `--spec 3 --margins 0.5,1,2 --spec-adaptive` is a hair
below serve (89.1 %, 379.3). On patch/memory/multilingual all configs sit within noise.

**Recommendation:** agentic/tool serving should pass `--spec 2 --margins 0.5,1` explicitly (the
auto XTX selection's depth-3 default costs 17 pp acceptance inside tool regions); prose routes keep
the default; `--spec-tree` stays off. No engine code changed; both sweep scripts and their
metadata are tracked, their JSONL rows stay local per the repo's data-file rule.
