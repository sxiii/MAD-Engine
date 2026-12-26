# PROGRESS — 2026-12-26 session: seventy-sixth web pass — a quiet window on every axis (the llama.cpp batch at/after the seventy-fifth pass's read is tallied families or backends MAD does not carry; both arXiv feeds flake to 0 bytes, the API null being the first since the seventy-fifth pass's own return; the HF band all re-appearances, The 2KB Token tenth time; Crimson unmoved at 26954af), and the one new read of the window — llama.cpp discussion #21043, the RDNA4 experiments thread — prices the register-pressure family from a card generation MAD does not carry, landing as one status line on the occupancy patch

The user asked for a fresh survey against the 600 tok/s goal and for safe ideas to be written into
the code. The seventy-sixth pass ran on the window ≈00:40→01:00 UTC 12-26: the llama.cpp
issue/PR list (the un-tallied batch read below, every item a family the records already price or a
backend/axis MAD does not carry), the arXiv RSS on cs.CL and the arXiv API on the MoE/speculative
band (**both 0 bytes** — the forty-sixth consecutive RSS flake and the first API null since the
seventy-fifth pass's 25-entry return; the sixty-ninth pass's band stands as read), the HF
daily-papers API (50 entries, all re-appearances or outside every MAD family), two DDG sweeps (the
standing leaderboards/tuning band — Qwen3-30B-A3B decode topping at 344.7 tok/s on an RTX 5090,
the bswen guide and the `--moe-cache-fit` post tallied, the MoE-offload band declined),
`git fetch crimson` (unmoved at `26954af`), and one in-full page read: llama.cpp discussion #21043.
The other standing sources of the pass ledger (the drafter-release source, NInferno, the DSpine2
model API) are not re-resolvable from this session's tooling; their standing items stand as written.
Findings are in `docs/IDEAS.md` as the seventy-sixth pass (items 397–398).

## What the window added

- **The survey band** (item 397) — nothing shippable: #33487/#31033 (SYCL), #27922/#31947/#31985
  (model-change), #28111 (CUDA batch-invariance), #30649 (Adreno), #31010/#35412 (quant
  correctness), #32002 (the host-template family — MAD's path is linear, its host stall 9–27 µs of
  a 7.79 ms round), #33056 (the external-drafter plugin request — guide p.1 declined), #28346 (the
  mmproj/draft swap — the VRAM-trade family declined), #32821 (the reader family), the server-tooling
  and backend remainder. Every null keeps every standing item standing.
- **llama.cpp discussion #21043** (item 398) — the RDNA4 experiments thread on an AI PRO R9700
  (gfx1201) with Qwen3.5-35B-A3B: `rm_kq=1` (the Vulkan reduction kernel's VGPR-pressure reduction)
  is its biggest move at **+0.8…+1.1 % on RADV but +2 % AMDVLK MoE / +13 % AMDVLK dense** — the
  register-pressure/occupancy family's third outside price, and its compiler split (ACO ~1 % vs LLPC
  13 %) is one more price of the patch's per-shape-per-driver lesson; `-ub 2048` is the prefill axis
  (MAD's prefill ships at 4,537–4,878 tok/s); PCIe ASPM performance mode (+10–11 % decode) rides the
  offload/PCIe-latency premise the VRAM-resident rule declines; the thread's ceiling (149.5–163.7
  tok/s, "decode is 100 % memory-bandwidth bound") is below MAD's 270–456 band, and its 7900 XTX
  comparison (~81 tok/s with MTP on stock llama.cpp) is the same below-band price on MAD's own card.

## What shipped (and why not more code)

- **Docs only this session, by the records' own verdict**: every item in the window lands on a family
  the records closed (offload/VRAM-resident, external drafter, model change, quant change, host
  tooling), a backend MAD does not carry (SYCL, Adreno, CUDA, Hexagon, RISC-V, Xe), or a band below
  MAD's. The one open MAD patch family the window touches — the occupancy cap — is kernel work whose
  every step past the (now-built) pipeline cache needs the card as referee; shipping a cap blind
  would break the bit-identity and no-spill gates the patch itself sets. So the session's changes are:
  - `docs/IDEAS.md`: the seventy-sixth pass, items 397–398.
  - `patches/rdna3-few-waves-occupancy.md`: one status line — #21043's `rm_kq=1` as the family's
    third outside price, with the ACO-vs-LLPC split beside the shape axis as a driver axis; the
    patch's design, gates and card-list position unchanged.
  - No engine code: nothing in the window is a safe decode-round change on MAD's path.

## Gates

`cargo check --workspace` green (the only build command run — docs-only changes, the engine was
never re-run with a model; the card was not touched at all, the serving route stayed up).

## Not done / next

- The 600 plan is unchanged: R3 tree gates → S5(c); the item-18 occupancy knob (step 1 built, step 2
  design-only behind the same gates) and the I2 step-3 A/B on the card list behind them.
- The arXiv API null (item 397) re-opens the paper band next pass beside the RSS feeds.
- QM5 devcoredump capture still needs the user's sudo saver on the next hang.
- Untracked local artifacts left as they were: the `bench/results/card-cycle-*` and
  `glimmer-mg3-gate-*` directories, `configs/tool-routing/test-results.json`,
  `tools/run-arex2-online.sh` — not part of this session's work. The pre-existing dirty worktree
  (the Glimmer MG session's: `crates/engine/src/glimmer.rs` and its tests, `crates/reference` and
  its parity test, the two docs images, the three run-qwen4 scripts) is untouched, and only this
  session's files were committed.