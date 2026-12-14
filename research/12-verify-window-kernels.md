# 12 — Verify-window kernels: the trunk_wait lever

Written 2026-12-14 from reading source and from measurements cited below; **nothing was built or
run** for this document. Citations at the current master unless marked `rad:` (radiance, codeberg
`StillDeadcode/radiance`, clone of 2026-12-14) or `hip:` (hipfire, github `warpfront/hipfire`,
clone of 2026-12-14) or "derived". The stage-0 numbers that motivate this are in
[11-on-card-acceptance.md](11-on-card-acceptance.md) §5.

## 0. Why this document exists

Stage 0 of the on-card-acceptance design measured the loop on the XTX: of a ~7.5 ms round,
`trunk_wait` is 6.7–7.1 ms (≈ 90%), `draft_wait` 0.71 ms, and all host work together ≈ 20 µs.
The host is not the bottleneck; the verify window's trunk forward is. This document is the design
for attacking `trunk_wait` itself, kernel by kernel.

A serving-length session on the XTX (HUD, 2026-12-14): prompt 267,910 tokens at `--ctx 1048576`,
456 tok/s, 64.2% acceptance, K/V history 11.97 GiB in host memory (tiered cache, TODO T2), device
K/V 1.26 GiB, GDN states 62.8 MiB resident. At that length the verify window's cost is not one
kernel but the interaction of three: QSA sparse attention gathering its top-k blocks from host
K/V, the GDN state updates, and the MoE products over 2–4 rows.

## 1. What the window runs (source)

`Decoder::record_window` (`crates/engine/src/decode/window.rs:13`) records the whole window: PLE
embed, then per layer the mixer (GDN on 30 layers, QSA attention on the 10 `i % 4 == 3` layers),
the hyper-connection combine, the MoE (routed + shared) and finally the head/sampler. On a tiered
cache the attention runs in its ring forms over a device ring of `hot` cells plus the host history
(`crates/engine/src/attn/sparse.rs:1-30`); the sparse path scores blocks (`attn_score*`), selects
top-k (`attn_topk*`) and gathers the selected (`attn_sparse*`) — the gather reads host K/V over
PCIe at serving length (derived: 11.97 GiB cannot sit in 24 GiB device memory beside the weights).

The window has 1–4 columns (MAX_COLS = 4, `crates/engine/src/decode/layout.rs:18`): few query rows
over many key cells — the same shape radiance's and hipfire's verify kernels are built for.

## 2. Stage 0 — what is inside trunk_wait (measurement, existing tooling)

No new code needed. `Decoder::set_skip` (`crates/engine/src/decode/debug.rs:70`, env `DECODE_SKIP`)
drops a kernel family from the recordings for timing ablation; the families seen in the recorder are
`attn`, `gdn`, `mixers`, `moe`, `routed`, `shared`, `q5_k`, `q8_0`, `head`, `ple`, `sampler`.
Run the server once per family at the serving length (267K prompt, `bench-endpoint`, seeds 1–5) and
diff `trunk_wait` against the full run. Two caveats: the ablated runs produce garbage answers (the
skipped families' buffers keep stale values) — timing only, never quality; and a skipped family
also removes its dependencies' work, so read the deltas as shares, not isolated costs.

Gate: the two families that together hold ≥ 60% of `trunk_wait` get a kernel project (§3); the rest
is left alone. If attention's gather is at the PCIe ceiling (derived check: top-k blocks × bytes ÷
Δt vs ~64 GB/s PCIe 4.0 x16), no kernel helps and the lever is the tier policy, not the kernel —
stage 0 says which world we are in.

### 2.1 Stage-0 result (2026-12-14, XTX, 20K-context bench)

Baseline `trunk_wait` per round: 6773 µs (copy) / 7103 (long) / 6786 (reason). Deltas with one
family skipped:

| Family | Δ trunk_wait (µs, copy/long/reason) | share |
| --- | --- | --- |
| `gdn` | 2576 / 2575 / 2861 | **38 / 36 / 42 %** |
| `attn` | 2073 / 1985 / 2464 | **31 / 28 / 36 %** |
| rest | ≈ 2125 | ≈ 31 % |

`attn` also cut `draft_wait` by ≈ 345 µs (the MTP attention over context is in the same family):
an attention win pays twice. The two families together hold 66–78% — the gate is met.

Two corrections fall out:

- **§3c was wrong about GDN**: it is the largest family, not a small one (derived: ~86 µs per
  layer per window across the 30 GDN layers). It is the first target.
- `DECODE_SKIP=moe` and `=routed` **kill the engine thread** (stale buffers drive the router and
  sampler to garbage; the request fails with "the engine thread is gone"). The moe/shared shares
  stay unmeasured by this tool; a safe ablation would need the families' outputs zeroed instead of
  skipped — a tooling fix, noted, not done.

The 267K-serving regime (host K/V, the PCIe question above) is **not** measured yet: these runs are
20K-context, where the K/V fits the device. The kernel targets below are chosen from the 20K
numbers; the serving-length check stays open (§6).

### 2.2 The serving regime (2026-12-14, `round_profile` at depth 240000, ctx 262144, tiered)

The two regimes split. Family ablation (window GPU span, 24 positions), 15K vs 240K, 2 columns:

| family | 15K | 240K |
| --- | --- | --- |
| attn | 1115 µs (16.5%) | **2178 µs (27.9%)** |
| routed | 1532 (22.6%) | 771 (9.9%) |
| gdn | 1335 (19.7%) | 477 (6.1%) |
| mixers | 861 (12.7%) | −457 (artifact) |
| head | 416 (6.1%) | 647 (8.3%) |

- **At serving length the target is the attn family**: its share grows with the context
  (`attn_score_win` 648 µs over 10 dispatches at 240K, absent from the 15K top-16) — the
  score/gather path over the host K/V is the growth, directionally confirming the PCIe-gather
  hypothesis. The bandwidth-vs-compute verdict (§2 gate) is still open and decides between the
  split-K kernel (§3a) and the tier policy.
- **GDN is a short-regime target**: 1335 µs at 15K, 477 µs at 240K (its work is context-free; the
  window just grows around it). The §3c fusion set stays the plan for ≤20K workloads — the bench
  regime — not for the 267K serving one.
- The negative deltas at 240K (mixers −5.8%, shared −9.7%) are ablation artifacts: removing compute
  changes how the remaining memory stalls overlap. They are not "remove the family" wins.
- Both runs printed `power level auto`; the 2026-12-12 audits measured up to −40% on small kernels
  at auto. Part of the 240K spread is clock noise — re-run with
  `amdgpu-perf-high.service` before drawing finer conclusions.
- The per-dispatch top-16 overstates small kernels (the example's own header); the ablation rows
  are the citable numbers.

### 2.3 The bandwidth-vs-compute verdict (depth sweep 15K → 240K)

The attn family delta over four depths (2 columns, window span): 1115 µs at 15K, 1242 at 64K,
1836 at 131K, 2178 at 240K. A line through the last three has a slope of ≈ 5.3 µs per 1K context
tokens and an intercept of ≈ 900 µs (derived): the family is **mixed-bound** — a constant compute
part (score, top-k, sparse over the on-card ring) plus a part that grows with the context, which is
the gather of the host K/V. The magnitude is consistent with the gather: at 240K the default ring
(`attn/room.rs:11-23`, ≈ 115K cells at ctx 262144) leaves ≈ 125K tokens in host memory; the
indexer's K at ~128 B per token over 10 QSA layers is ≈ 160 MB per round, ≈ 2.5 ms at the PCIe 4.0
x16 rate (derived).

Both levers follow, in cost order:

1. **Tier policy, zero code**: a larger ring moves the gather onto the card. `KV_HOT=n` (the test
   env, `attn/room.rs:12`) re-runs the profile with a bigger ring at the same depth; the attn delta
   should fall by ≈ 5.3 µs × (the cells moved). If it does, the default ring at 262144+ is simply
   too small for the serving length and the fix is a policy change, not a kernel.
2. **Split-K gather/score kernel (§3a)** for the constant ≈ 900 µs and for whatever gather remains
   after the policy change — radiance's prefetch-into-idle-window idea and the LDS-staged paged
   blocks are the shapes to copy.

### 2.4 The ring A/B (2026-12-14, `KV_HOT=199680`, depth 240000, high clocks)

The larger ring moved ≈ 85K cells from host to device; the attn family delta fell from 2178 µs
(auto clocks) to 2008 µs — ≈ 170 µs against the ≈ 450 µs the gather estimate predicted, and the
two runs mix clock levels, so the signal is weak. The structural reason is `shallow_limit`
(`crates/engine/src/attn/sparse.rs:7-11`): the single-pass top-k covers at most 131072 cells
regardless of the ring, so beyond that the ring forms run and a bigger ring does not remove the
depth-growing part. Within one high-clock run the family order is stable: attn 26.2%, routed 18.6%,
gdn 16.4%, mixers 8.4%.

Verdict: the tier policy is a minor lever; **the split-K score/gather kernel is the target** — it
attacks both the constant compute part and the ring-form gather that the policy cannot reach.

### 2.5 Correction: the split-K plan is invalidated by reading the kernels (2026-12-14)

The §3a plan was written from radiance's shape before reading this engine's kernels. Both are
already what the plan proposed:

- `attn_sparse` **is** flash-decoding split over cell chunks: a workgroup owns a 64-cell chunk ×
  (2·column + kv head), partial `(m, l, acc)` per chunk, `attn_combine` merges; the Q8 path has the
  AHEAD multi-cell load prefetch and a wave-pair tune form (`kernels/inc/attn_sparse.glsl:1-11`).
  The header even records the failed first version (one wave per q head, instruction-bound) — the
  kernel is the product of earlier tuning, not a naive one.
- `attn_score_win` reads every pooled key **once for all columns**, queries in registers, the same
  expressions as the per-column form (`kernels/attn_score_win.comp:1-9`).

What grows with depth is structural, not a missing split: the score is a dense scan of all `nv`
blocks per round (∝ depth — the indexer has no cross-round cache because the queries move), and
the sparse gather reads the selected cells wherever they live (`cell_at` → host planes below the
ring). The slot cache (T3) is already on by default (4096 blocks above 131072, `KV_SLOTS`,
`attn/slots.rs:30-38`), and the ring A/B (§2.4) showed residency moves little.

So a blind split-K variant of a tuned, already-split kernel is the wrong move — the read-before-write
rule cancels it. The remaining attention levers are research-grade (hierarchical or incremental
indexer scoring, selection stability across rounds), not a prototype. **The concrete kernel project
that survives is the GDN fusion set (§3c)** for the ≤20K regime: 1335 µs at 15K, a validated
bit-exact recipe (Strata 0007), and no existing implementation to compete with.

A cheap user-side experiment remains: `KV_SLOTS=16384` (power of two, valid) at the serving length —
if the attn delta moves, promotion frequency, not residency, is the gather's shape.

## 3. The candidates (primary sources)

### 3a. QSA sparse attention: split-K gather + score, scalar first

radiance's verify attention is **scalar**, not WMMA — its header is explicit: "Scalar, for decode
and verify: a workgroup owns one (sequence, KV head, slice of BQ query positions, split of the key
range); each wave owns RW of the tile's R = BQ*gqa query rows. K/V go through LDS one or two paged
blocks at a time, prefetched into registers while the previous tile is consumed. Dot products are
scalar FMAs with a butterfly reduce-scatter that leaves key j's score in lane j; online softmax in
the log2 domain. Memory-bound at decode." (`rad: libr3d/r3dh_attn_window.hip:12-20`). WMMA appears
there only for prefill-shaped launches. The transferable parts to MAD's `attn_sparse*` at 1–4 rows:
the key-range split (split-K across waves instead of one wave walking all top-k blocks), the
LDS staging of paged blocks with register prefetch of the next, and the log2-domain online softmax.
A bit-exact scalar variant is achievable: same FMA order as the incumbent kernel's, only the
reduction tree changes — and MAD's gate culture (`research/00`, the `vs_ggml` tests) prefers that
over numerics drift.

hipfire's `attention_verify_wmma.gfx1100.hip` is the aggressive variant: exact-gfx1100 WMMA
split-K, Q8_0 KV, 24q/4kv/head_dim 256, 1–8 rows, "Q/K/V/P are f16 WMMA operands with f32
accumulation (the FA2 numerics class), so the output is **not byte-identical** to the incumbent
routes" (`hip: kernels/src/attention_verify_wmma.gfx1100.hip:6-11`). It is a quality-gated project,
not a bit-exact one: MAD would need the KL gate from `research/03`'s methodology (KL ≤ 0.005 class)
before it ships. Try the scalar split-K first; the WMMA variant only if stage 0 shows the gather is
compute- not bandwidth-bound.

### 3b. MoE verify products: int8-activation GEMV over the routed experts

hipfire's `Q8X` verify GEMV (`hip: kernels/src/gemv_mq4g256v2_q8x.hip`,
`crates/rdna-compute/src/gemv_q8x.rs`): for 2–5 verify rows, quantize the FWHT-rotated activations
to int8 once (per-32 scale), then dot 4-bit weight codes against int8 with `v_dot4_i32_iu8` —
exact integer sums, one weight read per row set, 1.14–1.23× decode. MAD's routed-expert rows
kernels (`mvr_q4_k`, `mvr_iq4_xs`, `crates/engine/src/matvec/rows.rs`) already walk rows with
activations in registers; the 2–4 row verify shape is where a shared int8 activation quantization
pays (the trunk's prefill path already has an int2/int8 experiment path, `PF_INT2_OFF`-gated).
Stage 0's `routed`/`shared` deltas say whether this is worth it at the serving length.

### 3c. GDN window kernels: the fusion set (first target — §2.1)

The largest family (38–42% of `trunk_wait`). MAD records the conv, the delta rule, the gnorm and
the store copy as separate dispatches per GDN layer per window
(`crates/engine/src/gdn/record.rs:168-200`, kernels `gdn_conv*`, `gdn_delta*`, `gdn_gnorm`). The
Strata recipe's patch 0007 is the validated fusion set for exactly this shape on RDNA3
(`patches/hip/0007`, read 2026-12-14):

- a 2D-grid a/b kernel (`grid(2*h_v, T) × 32` threads, 512 workgroups over 96 CUs, no VGPR spill,
  **100% bit-exact**): the 30-layer a/b 0.608 → 0.135 ms, 4.50×;
- conv + L2 + a/b fused into one 128-thread launch (−30 graph nodes, 0 bit diffs);
- a split rec kernel (separate `red_kv`/`red_o`, −2 barriers per token) and a 128-thread out-norm
  (−384 idle threads per workgroup, 4× occupancy);
- runtime toggles, verified bit-exact on short and 18K runs at 279 tok/s peak.

The mechanisms transfer as shape, not code (HIP vs Vulkan GLSL, their graph nodes vs MAD's
recorded commands): the 2D grid mapping, the fusion of conv with the a/b projections, and the
barrier cuts are the ideas; MAD's `gdn_ab` A/B test (KT2, `crates/engine/src/decode/prefill/tune.rs`
family) and the `kernel-tuning` feature are the existing harness for the A/B. Bit-exactness is
achievable here exactly as Strata verified it (same arithmetic, different launch geometry) — unlike
the WMMA attention variant, this is a bit-exact-first project.

### 3d. Not candidates (after §2.1)

The head/sampler share is inside the ≈ 31% remainder together with moe/shared (unmeasurable by
skip, §2.1) and mixers/hc; `draft_wait` (0.71 ms, 9.5%) is attention-over-context + `eh_proj`
bound, not expert bound (research/11 §5) — the `attn` win of §2.1 already covers its attention
part.

## 4. Plan and gates

1. **Stage 0** (maintainer, XTX): `DECODE_SKIP` ablation at 267K and at 20K; the family shares of
   `trunk_wait`; the PCIe-ceiling check above. Go/no-go and target choice.
2. **Stage 1**: one kernel variant behind an env flag (the repo's `MVR_Q4B`-style pattern), target
   chosen per regime after §2.2: **the sparse-attention score/gather path at serving length**
   (§3a — 25–28% of the window at 240K and growing), then the GDN fusion set (§3c) for the ≤20K
   regime. The bandwidth-vs-compute gate (§2) is the first measurement: it decides between the
   split-K kernel and the tier policy. `round_profile` (B8) is the tool: per-dispatch GPU µs per
   kernel label, plus its own safe family ablation (the `DECODE_SKIP` server-side crash of §2.1 does
   not happen there — it profiles window spans with `accept(0)`). The three GDN matvecs now carry
   their own labels (`gdn_qkvz`, `gdn_ba`, `gdn_out`, 2026-12-14; the recorded commands are
   unchanged), so the GDN share splits into qkvz / beta-alpha / out matvecs and the conv / delta /
   norm kernels:

   ```
   cargo run -p engine --release --example round_profile -- --depths 19000 --prompt long --reps 24
   cargo run -p engine --release --example round_profile -- --depths 262144 --ctx 262144 \
       --prompt long250k --reps 24
   ```

   The first run is the 20K regime of §2.1; the second is the serving regime (tiered cache, host
   K/V) that §2.1 could not measure. The kernel target is the stage with the largest share of the
   2.6 ms; the Strata-0007 fusion set (§3c) applies to whichever of conv / delta / norm and the
   matvecs that is. Bit-exact against the incumbent on the token gate (`cargo test`, the spec
   tests) plus the `#[ignore = "needs the GPU"]` convention for the kernel itself.
3. **Stage 2**: XTX A/B at 20K and 267K (`bench-endpoint`, B7 protocol); expected payoff = the
   stage-0 share of the targeted family (GDN: up to ~2.5 ms/round at 20K).
4. **Stage 3**: default-on if it wins at both lengths; the WMMA variant only with the KL gate.

## 5. Risks

- **Bandwidth ceiling**: if the sparse gather is already at PCIe speed, kernel work is pointless
  (stage 0 decides; the tier policy is the alternative lever).
- **Numerics**: the WMMA/FA2 route is not bit-exact by construction (`hip:` header); the scalar
  route must keep the incumbent's FMA order or the bit-exact gate fails.
- **RADV**: all of this is Vulkan/RADV on Mesa, not ROCm — hipfire's exact-gfx1100 tuning does not
  transfer as code, only as shape.
- **Spec depth interaction**: at 267K the acceptance is 64.2% (HUD) vs ~75% at 20K (bench) — fewer
  accepted tokens per round raises the share of plain rounds; a kernel win must be measured at the
  serving length, not only at 20K.
- **Shortlist**: the same HUD session shows 44/651 drafts rejected as short-miss (6.8%) — the head
  could not propose them at all; `--shortlist` tuning is a separate, cheaper lever worth an A/B
  alongside.

## 6. What this needs from the maintainer

1. Stage-0 ablation numbers at 267K and 20K: `round_profile` at both regimes (§4 stage 1 — its
   built-in ablation is the safe replacement for the `DECODE_SKIP` server runs, which crash on
   `moe`/`routed`); the bench-endpoint runs of §2.1 already cover the two big families.
2. The PCIe-ceiling verdict (bandwidth-bound → tier policy project; compute-bound → §3a/§3b).
3. A decision per target: bit-exact scalar first (recommended) vs quality-gated WMMA.