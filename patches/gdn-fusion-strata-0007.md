# Design: the GDN window-kernel fusion set (Strata-0007 shape) — NOT BUILT

Status: design only, 2026-12-19, from `research/2026-12-11-kernel-tuning.md`
§3c and `research/2026-12-12-*` (open lever 1 of the 2026-12-14 session note).
No code here. This becomes tree code only kernel-by-kernel, each behind its
own switch, each bit-identical to the incumbent before it is measured.

## Why

At ≤ 20K the GDN family is the largest share of `trunk_wait` (38–42 %;
1,335 µs at 15K), and MAD records the conv, the delta rule, the gated norm and
the store copy as separate dispatches per GDN layer per window
(`crates/engine/src/gdn/record.rs`, `record_window` / `record_window_seqs`;
kernels `gdn_conv*`, `gdn_delta*`, `gdn_gnorm`). Strata's patch 0007 validated
the same fusion shape on RDNA3 in HIP: 100 % bit-exact, 279 tok/s peak. The
mechanisms transfer as shape, not code (HIP vs Vulkan GLSL).

## The four pieces, in the order to build them

1. **2D-grid beta/alpha product** (Strata: `grid(2*h_v, T) × 32`, 512
   workgroups over 96 CUs, no VGPR spill, 4.5× on the 30-layer a/b, 0.608 →
   0.135 ms). In MAD the a/b product is the `gdn_ba` matvec (labelled since
   `d16a813`). Sketch: map the 64-row product over a 2D grid so each workgroup
   owns one (head, row-block) pair instead of a flat sweep; same arithmetic
   order per row, so the bits cannot move. Q35's 128-float `ba` slot
   (`2c54b17`) keeps its stride.
2. **conv + a/b fusion into one launch** (Strata: −30 graph nodes, 0 bit
   diffs). In MAD: `gdn_conv_win` (61 lines) followed by the `gdn_ba` matvec;
   fusing removes one barrier and one round trip of the conv output through
   device memory. The conv output layout (`st_qkv` / `qkv` buffers, 8192 floats
   per column) is the contract — do not change it, only who writes it.
3. **Split rec kernel** (separate `red_kv` / `red_o`, −2 barriers per token)
   applied to `gdn_delta_win` (`kernels/inc/gdn_delta_win.glsl`, grid (4, 32),
   128 threads, rows in registers). The lazy-commit structure (one state read +
   write per layer and round, `n = min(step.v[2], 4)`) is invariant — the split
   only re-shapes the reductions inside a window.
4. **128-thread out-norm** (`gdn_gnorm`, Strata: −384 idle threads per
   workgroup, 4× occupancy). MAD's `norm` runs at `[32, 1, 1]`; the shape
   change is threads-per-row, the arithmetic per row is untouched.

## Rules this design is bound by

- **Bit-identity first.** Every piece keeps the same arithmetic order per row;
  `window_vs_steps` (F16 and Q8_0) and `mv_cols` must stay bit-identical. This
  is what separates the project from the WMMA attention variant that needed the
  KL gate and still did not ship.
- One piece per commit, each with the `MVR_Q4B`-style env switch, default off,
  plain path kept (`TODO.md`, Rules).
- No grid-wide spin barrier (guide p.7).
- Measurement after each piece: `round_profile --depths 19000 --prompt long`
  (the ≤20K regime, the target of this set) and once more at the serving depth
  (`--depths 262144 --prompt long250k`) to prove no regression at 240K, where
  GDN falls to ≈ 6 % of the window and the fusion could only lose.
- Expected payoff, from the records: up to ≈ 2.5 ms of a ≈ 7.8 ms round at
  20K — which is the difference between ≈ 300 and ≈ 450+ tok/s on the prose
  workloads at today's acceptance, i.e. one of the two legs of the 600 goal
  (`IDEAS.md`).

## What is deliberately not in this design

- The chunked/WY parallel scan (C1, section E): changes arithmetic, parked.
- Anything touching the state format or the commit rule (R1/R2 closed: state
  traffic is ≈ 4 % of a round).
- Q35 paths beyond keeping `2c54b17`'s strides intact.