# PROGRESS — 2026-12-26 session: seventy-fourth web pass — another empty window: the llama.cpp list is quiet at/after 00:30 UTC and its un-tallied 23:35–23:59 tail is nine updates in families the records already price or on backends/axes MAD does not carry (two Vulkan matmul reads: #34352 the dedicated IQ4_NL mat-vec shader whose own RDNA3 numbers are a small consistent tg drop with the gain on Xe2 and on a quant MAD does not ship, #35916 the Xe2 int8 coopmat path; the closed GDN prefill snapshot-guard #33749 — a CUDA multi-slot `keep_rs` axis absent by construction on MAD's single-stream path; the CPU false-sharing audit #35870; the host-side vocab scan #35917; the server session-cache pair #35898/#29738; two SYCL updates); both arXiv feeds flaked to 0 bytes (forty-third/forty-fourth consecutive); the HF band (50) all re-appearances (The 2KB Token eighth time, ReSink, DESA, the looped-LM family — tallied); the web band entirely already-tallied families; Crimson unmoved (26954af) — docs only, no engine code, no patch line

The user asked for a fresh survey against the 600 tok/s goal. The seventy-fourth pass ran on the window
≈00:30 UTC 12-26 → 01:00 UTC 12-26, plus the un-tallied 23:35–23:59 tail of the prior window's read: the
llama.cpp issue/PR list (**zero** updates at/after 00:30 UTC; **nine** un-tallied updates in the prior
span — #35917, #35253, #32750, #35870, #35898, #29738, #33749, #35916, #34352), the arXiv RSS on cs.CL
and cs.LG (both flaked to 0 bytes — the forty-third/forty-fourth consecutive), the HF daily-papers API
(50 entries), three web searches (the seventy-third pass's DDG block stands; the returning band is
tallied), and `git fetch crimson` (unmoved at `26954af`). The other standing sources of the pass ledger
(the drafter-release source, NInferno, the DSpine2 model API) are not re-resolvable from this session's
tooling and their standing items stand as written (r640's few-waves line, item 258's closure, item 158's
GGUF-less blocker with its 362–425 tok/s projection). Findings are in `docs/IDEAS.md` as the
seventy-fourth pass (items 393–394).

## What the window added

- **The un-tallied llama.cpp tail** (item 393) — nine updates, every one a family the records already
  price: #34352 the dedicated Vulkan IQ4_NL mat-vec (tg128 +9 % on Xe2, −0.5…−1.2 % on its own RDNA3
  iGPU rows — the dedicated-mat-vec family MAD carries in its own hand-written fixed-shape form, on a
  quant MAD does not ship), #35916 the Xe2 int8 coopmat MUL_MAT_ID (the Intel family MAD does not
  carry), #33749 (closed) the CUDA GDN MMA prefill `keep_rs` snapshot guard (a multi-slot axis absent
  by construction, a correctness fix not a lever), #35870 the CPU false-sharing audit (CPU backend),
  #35917 the one-pass special-marker vocab scan (host-side, outside the decode round — MAD's host stall
  is 9–27 µs), #35898/#29738 the server session/prompt-cache pair (server tooling), #35253/#32750 the
  SYCL pair.
- **The nulls** (item 394) — both arXiv feeds flaked straight back; the HF band is the standing
  re-appearances (The 2KB Token eighth time, ReSink, DESA, Polyphase Looped LMs, Looped WSP — all
  tallied); the web band is entirely already-tallied families (the Strix Halo APU field report, the
  gfx1151 lab and its two-XTX pipelined write-up on the multi-GPU axis MAD does not carry, the HIP
  drafter-sidecar and DFlash-on-ROCm repos on the external-drafter family guide p.1 declined, the
  single-XTX Strata recipe below MAD's own band, the pre-fork upstream on the gfx1100 topic page);
  Crimson unmoved.

## What shipped

No engine code and no patch line — the window is empty on every axis, the un-tallied tail is closed
families or axes MAD does not carry, and nothing in it is a candidate for `patches/` (#33749's snapshot
guard rides CUDA multi-slot machinery MAD's single-stream path does not have, and its class is already
covered by the cached-state rule). The honest output is the ledger entry alone (the same shape as the
sixtieth, seventy-second and seventy-third passes):

- `docs/IDEAS.md` — the pass, items 393–394.
- `PROGRESS.md` — this report.

The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round) and
the plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on
the card list behind them). `cargo check --workspace` green; the serving route stayed up and the card was
not touched (no GPU work was needed or authorized this session); the pre-existing Glimmer dirty worktree
is untouched, and only this session's files were committed.