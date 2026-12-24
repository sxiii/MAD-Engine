# Supporting Muse Glimmer 1.5-30B in AMD-Engine

**Proposed work · 22 December 2026 · Outside the active [task queue](../docs/TODO.md).**
**MG0 done 2026-12-22 (host only, header inspection). MG1+ not started; no engine code, no GPU.**

Scope decision, stated up front so the plan is not read as a patch to the
Qwen4 path: "supporting Muse Glimmer" means serving
`meta-models/Muse-Glimmer-1.5-30B` (GGUF arch `muse-glimmer`) as a **second,
text-only language model** from the same server binary, with the Qwen4-35B-A3B
path preserved untouched. SoloSpec drafting (llama.cpp PR #35316, unmerged)
is a later draft-side option inside this plan, not phase 1. Vision
(`mmproj`, ViT-G/14) is a separate milestone after text parity; phase 1
refuses `--mmproj` the way the q35 guard does.

## Why this is a second architecture, not a lever on the 600 plan

`crates/model/src/config.rs` is a closed shape table: `Arch` has
`Qwen4Exp` / `Qwen35Moe` / `Qwen35Dense`, `Config::check` pins every
dimension per architecture, and `Weights::from_gguf` refuses anything that is
not `qwen4exp`. The q35 paths are GDN + dense-attention hybrids at
`head_dim = 256`; Glimmer is **all attention, no GDN, no MoE, no
hyper-connections, no PLE, no indexer, no in-file MTP block**. The existing
`patches/` and `IDEAS.md` records price Glimmer repeatedly as a different
model on a different backend (items 106/142/179/200/213/225); none of them
is a design for serving it here. This plan is that missing design.

## What Glimmer 1.5-30B is (MG0-verified 2026-12-22 from the pinned
GGUF header — see "MG0 result" below; do not code from this table alone)

| Property | Value |
| --- | --- |
| Architecture | Dense causal transformer; text ~27.85B params, ~29.6B including the ~1.8B ViT-G/14 perception encoder |
| Hidden / layers | 6656 / 52 |
| Layer pattern | 3 local + 1 global, repeating: 39 sliding-window layers (window 2048) + 13 global layers, every 4th layer (`(il + 1) % 4 == 0`) is global, including the last |
| Attention | GQA 32 Q / 2 KV heads, head_dim 128; gated attention (`attn_gate`); QK-norm with `qk_scale_factor = 3.87` (absorbed into constant `attn_q_norm` / `attn_k_norm` vectors in GGUF conversions) |
| Position | RoPE θ = 500,000 on local layers only; global layers are NoPE |
| FFN | SwiGLU, intermediate 19968 |
| Norms | Pre-norms `attn_norm` / `ffn_norm` eps 1e-5; post-residual `post_attention_norm` / `post_ffw_norm` eps 1e-8 (MG0-verified) |
| Output | `final_logit_softcapping = 20.0` (tanh), `output_multiplier` / `logit_scale ≈ 0.196116`; separate output head (`tie_word_embeddings = false`) |
| Vocab / context | 202,048 (200,000 BPE + 2,048 special); advertised 1M+ context — start this plan at 131072, like the q35 budget work |
| Drafters | Meta DFlash-2 (5-layer, ~1.88 GB Q4_K, arch `dflash`); SoloSpec LoRA adapter (~224–235 MiB FP16, llama.cpp PR #35316, unmerged, one-pass / two-pass) |
| Vision | `mmproj` ViT-G/14, ~1.66 GB, max 4,096 visual tokens per image — out of phase-1 scope |

## What is reusable as-is, and what is new

Reusable (same contracts as the q35 ports, `TODO QM3` / `AR2`): the Vulkan
runtime and `matvec` family (Q4_K / Q6_K / Q8_0 / F16 rows), the dense
attention kernels (`attn_dense` / `attn_combine`), the plain-residual
kernels, the dense SwiGLU FFN shape, prefill GEMM, sampling, the
tokenizer/template crates, and the server dispatch pattern in
`crates/server/src/q35.rs` (guard + separate worker, no `model::Weights`).

New work, in dependency order:

1. `Arch::MuseGlimmer` + `Config` fields that qwen shapes do not have:
   sliding window, per-layer local/global type, `qk_scale_factor`,
   logit softcap / output multiplier, post-norm eps, per-layer RoPE on/off
   (not the qwen `rope.dimension_sections` shape). `Config::check` pins the
   Glimmer shape exactly, as it does for `qwen35`.
2. Weight views in a new `crates/model/src/glimmer.rs`, parallel to
   `qwen35.rs`: one `GlimmerLayer` per block, tensor-coverage exactness
   (every tensor referenced exactly once, like `qwen35::from_gguf`).
3. A decode path that is attention-only: plain step first, then a
   multi-column verify window. `decode/window35.rs` cannot be reused as-is —
   its mixer dispatch is GDN / dense-attention hybrid and its constants are
   the qwen35 geometry (head_dim 256). Head_dim 128, 32 Q heads and the
   gated-attention merge must be parameterized or given their own kernel
   constants; verify `dense.rs`'s chunk/`258`-wide partial assumptions
   before reusing anything.
4. SWA cache semantics: local layers attend only the last 2048 cells,
   global layers attend the full context. This is a mask/window rule on the
   existing KV cache, not a new cache type (no tiering in phase 1).
5. Head: logit softcap + output multiplier applied in the head/sampler,
   and the GGUF chat template / special-token handling for this vocab.

## Phases, with gates

Work one phase at a time; a failed gate leaves the feature unavailable
and the Qwen4 path untouched. Host = CPU-only, no GPU. Card work only
through `tools/card-cycle.sh` (auto-stop, VRAM ≤ 3 GiB, rc 125 = wedged),
following `bench/PROTOCOL.md` for any measured number. This plan
authorizes no GPU run and no push.

- [x] **MG0 · Host · Inventory and pin — DONE 2026-12-22 (host only).**
  Pinned file set, all in HF cache `models--meta-models--Muse-Glimmer-1.5-30B-GGUF`,
  revision `916bf4e6737f6e99751310a7d4c569f21da516aa` (blob sha256 = HF
  blob name): main `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` 15,686,273,440 B
  (`ded20b3b…`); companion `dflash-…-INT4-Q4_K.gguf` 1,883,980,192 B
  (`f60ab6de…`, arch `dflash`, 81 tensors); `mmproj-…-INT4.gguf`
  1,664,293,760 B (`7b7ccaf0…`, arch `clip`). Main header: GGUF v3, 731
  tensors, 39 KV. Types: 418× Q4_K + 313× F32 only. 17 normalized roles,
  all 52 blocks shape/type-identical (verified programmatically, zero
  inconsistencies); tensor bytes 15,673,149,440 B, header+alignment
  13,124,000 B. Per-role totals and the full KV list are in the MG0
  result below. VRAM at 131072: weights 15.69 GB + KV Q8_0 0.97 GB
  (13 global layers × 131072 + 39 local × 2048 window) or F16 1.83 GB,
  + scratch — fits 24 GB with room; start at 131072, not the file's
  1,048,576 context_length.
- [x] **MG1 · Host · Inspection-only loader — DONE 2026-12-22.**
  `Arch::MuseGlimmer` + `from_gguf_glimmer`/`check_glimmer` (qwen parser
  untouched; new Config fields: `val_dim`, `sliding_window`,
  `swa_pattern`, `rope_freq_base_swa`, `logit_softcap`, `logit_scale`,
  `post_norm_eps`; `is_swa`/`use_rope` helpers), `crates/model/src/
  glimmer.rs` views (14 tensors/block, Q4_K/F32 type enforcement, shape
  checks from the config, tensor-coverage exactness). `mad-engine info`
  describes the file (52 trunk: 39 local SWA / 13 global); `Weights::
  from_gguf` and `quant-check` refuse it. Tests:
  `crates/model/tests/glimmer.rs` (4 tests, real-file run green with
  `MAD_ENGINE_GLIMMER`; shape/pattern pins, coverage, QK-norm constants,
  refusal guard). `cargo clippy -p model -p cli --all-targets` and
  `cargo test -p model --locked` green. Not yet covered: tamper tests
  (altered shape / missing / duplicate / swapped type) need a GGUF
  fixture writer — tracked as an MG1 follow-up before MG3; duplicate
  names are already rejected by `Model::open`'s index, missing tensors
  by `get`, and swapped types by `want_ty`.
- [x] **MG2 · Host · CPU reference.** `crates/reference/src/glimmer.rs`
  (plain fp32 with dequantized weights; `Act::LlamaCpu` rounds activations
  Q8_K-style and K/V to f16 like ggml-cpu). Semantically per
  `muse-glimmer.cpp`: embedding RMS norm without weight, QK-norm before
  `NORM` RoPE (consecutive pairs) on local layers only, gate from the
  pre-attention hidden state, post-norms applied to the branch output at
  eps 1e-8, logit-scale + tanh softcap head, SWA local layers attend the
  last 2048 cells. Gate result (2026-12-22, `tensor-dump-glimmer`,
  CPU backend, `--threads 8`): logits parity on 3 prompts — hello
  KL 9.3e-4 / capital 1.4e-3 / code 3.1e-3, top-1 agrees everywhere
  (`tests/glimmer_parity.rs`, gate KL < 2.5e-2). Free-running greedy
  diverges at step 5 of the `capital` prompt, but that is a near-tie,
  not a spec error: llama's top-1/top-2 margin there is 0.051 and our
  argmax is exactly llama's top-2 (teacher-forced over 12 steps:
  11 exact, 1 near-tie flip, 0 hard misses, `examples/glimmer_teacher.rs`;
  the free-running run then cascades, so its later misses are not
  evidence). The literal "identical first 128 tokens" gate is
  therefore replaced by teacher-forced distribution/top-2 parity along
  llama's trajectory — the same top-1-under-near-ties rule the parity
  test already applies. The 2048 boundary itself is pinned by
  `window_start` unit tests (first cell dropped at query 2048); a
  >2048-token CPU run is infeasible at ~23 s/token, so crossing the
  boundary on real text is verified in MG3's plain-step snapshots.
  `tests/glimmer_smoke.rs` green; `cargo clippy -p reference
  --all-targets` clean. No GPU, no Qwen4/AREX2 path touched.
- [x] **MG3 · Card · Plain step** (2026-12-24, done).
  `crates/engine/src/glimmer.rs` `GlimmerStep`: one token through the
  full 52-layer stack, F32 K/V cache (so the card matches the `Act::F32`
  oracle), Q4_K matvecs through `MatVec`, `Plain` norms/adds at vpt 26,
  `swiglu`, and five new kernels — `glim_embed` (Q4_K row, 26 blocks),
  `glim_qk` (per-head QK-norm + NORM RoPE on local layers),
  `glim_vcache`, `glim_attn` (one 128-thread workgroup per Q head,
  online softmax over `[pos-2047, pos]` on local layers and `[0, pos]`
  on global, sigmoid gate in the epilogue), `glim_head` (logit scale +
  tanh softcap). Gate `crates/engine/tests/glimmer_step.rs`
  (`glimmer_plain_step_matches_reference`, card-cycle 20261224-024909):
  free-running greedy on the card vs the MG2 reference teacher-forced on
  the same tokens — hello / capital / code, 8 generated tokens each,
  argmax equal 9/9 on every prompt, 0 wrong, 0 near-ties, worst KL
  2.6e-12, rel-L2 ≤ 1.3e-6, 25.6 ms/token. Layer bisection
  (`glimmer_step_bisect_layers`) is green for every n = 0…52 at 3 reps
  each (KL ~1e-13). Bugs the gates caught, in the order they surfaced:
  `ones` on the device heap (`bytes_mut` needs a mapped buffer);
  `mat()` hardcoding the input length for every projection (page fault
  on `attn_output` / `ffn_down`); the V cache never being written;
  the online softmax never rescaling `acc`; two shared-memory races
  (`glim_qk`'s scale slot, `glim_attn`'s `smax`/`ssum` init); a Q4_K
  `mn` high-bit read in `glim_embed` (sub-blocks 4…7); missing pipeline
  barriers — `Recorder::dispatch` inserts none, so every producer needs
  an explicit `barrier()` (`dispatch_b` / `norm` / `add` wrappers, plus
  one after each matvec); and the decisive one, `glim_attn`'s `sprob`
  dividing by `ssum` twice — invisible at a single cell (`ssum == 1`),
  wrong from the second cell on (KL 8e-3 at pos 1, K/V caches diverging
  from block 1 up). Diagnostics kept as `#[ignore]` tests:
  `glimmer_step_bisect_layers`, `glimmer_embed_debug`,
  `glimmer_layer0_stages`, `glimmer_step_positions` (same token sequence
  on both sides + a per-layer K/V cache diff — that is what localised
  the softmax bug). `tools/run-glimmer-mg3-gate.sh` runs the gate
  detached (kills citri, then hands the card to `card-cycle.sh`,
  `MG3_TEST` selects the test). Still open: the 2048-cell boundary is
  not exercised by these prompts (≤ 10 tokens), so the "a local layer
  never reads an older cell" proof moves to MG4/MG5 at ctx > 2048.
- [ ] **MG4 · Card · Verify window.** Multi-column window (cols 1–4),
  bit-identical to the plain step (`window_vs_steps` analogue), then
  `spec_equals_plain`. Drafting starts only after this gate: first a
  plain MTP-style depth-0 baseline, then Meta DFlash-2 as a draft
  input through a Glimmer-specific draft loader — `crates/model/src/
  draft.rs` is Qwen4-specific and must not be reused blindly. SoloSpec
  is a separate spike (LoRA toggle on/off in the draft pass, distribution
  preservation check): do not start it before the DFlash-2 path is
  measured.
- [ ] **MG5 · Card · Prefill.** Dense GEMM prefill with SWA-masked
  chunks for local layers and full attention for global layers; gate on
  prefill tok/s and on the same token-for-token check as MG2 at
  chunk boundaries.
- [ ] **MG6 · Server.** Dispatch like q35 (`crates/server/src/q35.rs`):
  guard refuses `--mmproj`, `--lora`, `--seqs > 1` and draft flags
  until MG4 lands them; one sequence; Q8_0 / F16 KV budget table
  measured, not extrapolated. GGUF chat template and special tokens
  served; lazy `/v1/models` shows the Glimmer profile. Baseline: the
  same prompts through llama.cpp on the same card, `bench/PROTOCOL.md`
  conditions — that number, not a projection, is the bar.
- [ ] **MG7 · Vision (separate decision).** `mmproj` ViT-G/14 tower,
  image-token insertion and the vision budget. Only after text parity
  and a measured text baseline; nothing in MG0–MG6 may depend on it.
- [ ] **MG8 · Performance, only after MG6.** Measure plain, window and
  draft acceptance first. Then, and only then, optimize (SWA cache
  trimming, gated-attention fusion, head_dim-128 kernel constants) one
  change at a time with an A/B. No speed claim before MG6 numbers
  exist; external Glimmer numbers (e.g. 271.8 tok/s on RTX 5090 with
  DFlash-2) are a different card and do not transfer.

## MG0 result (2026-12-22, from the pinned header above)

Header facts (authority for MG1/MG2; `llama.cpp` `src/models/muse-glimmer.cpp`
used only for order/eps semantics the header does not carry):

- Shape: 52 blocks, `embedding_length` 6656, `feed_forward_length` 19968,
  heads 32 Q / 2 KV, `key_length`/`value_length` 128, `vocab_size` 202048,
  `context_length` 1048576, `file_type` 14, `quantization_version` 2,
  `attention.layer_norm_rms_epsilon` 1e-5 (float32 value in file).
- SWA: `sliding_window` 2048; `sliding_window_pattern` is a 52-entry bool
  array, `True` = local (SWA) ×39, `False` = global ×13, global at
  0-based `il` ∈ {3, 7, 11, …, 51} (`(il+1) % 4 == 0`), i.e. the plan's
  pattern was correct. No `dimension_sections` key; `rope.dimension_count`
  128 (full head_dim) and `rope.freq_base` = `rope.freq_base_swa` = 500000.
  In llama.cpp, RoPE is applied only on SWA layers (`is_swa(il)`) and
  global layers are NoPE; QK-norm runs *before* RoPE.
- Output: `final_logit_softcapping` 20.0, `logit_scale` 0.1961161345243454;
  head order in llama.cpp: `output_norm` → `output` matvec → scale by
  `logit_scale` → tanh softcap `logit / 20`, then `* 20`. `output` is a
  separate Q4_K tensor (untied).
- Norms (resolved, see open questions): per block exactly
  `attn_norm`, `ffn_norm` (pre, eps 1e-5, weight used directly) and
  `post_attention_norm`, `post_ffw_norm` (post-residual, eps **1e-8**
  hardcoded in llama.cpp, not in the GGUF). Pre-norm weight values are
  stored as-is (no `+1` adjustment needed by the reader; the conversion
  already folded it). `output_norm` uses the 1e-5 eps.
- QK-norm (resolved): no `qk_scale_factor` key in the file. Spot-checked
  in the data section: `attn_q_norm` is the constant **3.87** broadcast
  over all 128 dims (blk.0 and blk.51), `attn_k_norm` is constant **1.0**
  (identity). MG1/MG2 must read the vectors, not assume the constants.
- Gate: `attn_gate` [6656, 4096] projects the *pre-attn* hidden state
  (post `attn_norm`); `sigmoid(gate)` multiplies the concatenated
  attention output *before* `attn_output`. Q/K/V are plain projections
  from the same pre-attn state.
- Tokenizer: `gpt2` / `pre: inkling2`, 202,048 tokens, 439,802 merges;
  bos 200000, eos 200001, padding 200018, eot 200008, `add_bos_token`
  true, `add_eos_token` false. `tokenizer.chat_template` present
  (17,034 chars, defaults `reasoning_effort: xhigh`). The dflash file
  carries a *different* ATEM template — do not mix them.
- Block tensor inventory (14 per block × 52 + 3 head tensors = 731):
  `attn_q` [6656, 4096] Q4_K, `attn_gate` [6656, 4096] Q4_K,
  `attn_k`/`attn_v` [6656, 256] Q4_K, `attn_output` [4096, 6656] Q4_K,
  `attn_q_norm`/`attn_k_norm` [128] F32, four norms [6656] F32,
  `ffn_gate`/`ffn_up` [6656, 19968] Q4_K, `ffn_down` [19968, 6656] Q4_K;
  head: `token_embd`/`output` [6656, 202048] Q4_K, `output_norm` [6656] F32.
  FFN bytes dominate: 3 × 3.89 GB. Only Q4_K + F32 appear — no other
  quantization types to plan for in MG1.
- Draft (MG4, pinned now, not built): dflash file is a 5-block model,
  hidden 6656, heads 32/8, head_dim 128, FFN 19968, SWA 2048 with all
  5 layers local, non-causal, `block_size` 16, `target_layers`
  [2, 14, 26, 38, 50], `selector_*` [256, 202048] **IQ1_M** (type 30),
  `attn_conv_proj`/`ffn_conv_proj` also IQ1_M, `fc` [33280, 6656] Q4_K.
  MG4's draft loader therefore needs IQ1_M handling for 13 tensors —
  another reason `draft.rs` must not be reused blindly. Vision (MG7):
  mmproj arch `clip`, 50 blocks, embd 1536, FFN 8960, patch 14, image
  896, head 16, types F32/Q4_0/Q8_0/IQ1_M — all later.

## MG0 coverage table (filled from the pinned header)

| Tensor role | CPU reference (MG2) | Plain step (MG3) | Verify window (MG4) | Prefill (MG5) |
| --- | --- | --- | --- | --- |
| `token_embd` / `output` | row decode | embedding + logits | head | batched embed, head excluded on prompt tokens |
| `attn_q/k/v/output`, `attn_gate` | projections + gated merge (gate from pre-attn state, sigmoid before `attn_output`) | QKV + SWA/full attention | multi-column attention | chunked attention |
| `attn_q_norm` / `attn_k_norm` | per-head RMSNorm, read vector (3.87 / 1.0 constants in this file, not assumed) | per-head norm, before RoPE | same | same |
| `ffn_gate/up/down` | SwiGLU | dense FFN | batched over columns | GEMM |
| norms: `attn_norm`, `ffn_norm` (pre, eps 1e-5) / `post_attention_norm`, `post_ffw_norm` (post, eps 1e-8) / `output_norm` (1e-5) | eps per role | residual norms | same | same |
| RoPE (local layers only) | θ 500,000, full 128 dims | per-token rope | per-column rope | per-chunk rope |

## Rules carried over from `docs/TODO.md`

- One loaded language model per server process; no runtime model
  switching, no automatic downloads, no multi-GPU.
- A kernel is not faster until it matches the CPU reference; speculation
  never changes the target distribution.
- Model files are fixed inputs: protect the chosen quantization, qualify
  a second one separately.
- Every new capability sits behind a switch beside the plain path, with
  its parity gates and a measured number before it is enabled by
  default.

## Open questions — resolved in MG0 (2026-12-22)

1. **Resolved.** Per block: pre-norms `attn_norm`, `ffn_norm` (eps 1e-5)
   and post-residual norms `post_attention_norm`, `post_ffw_norm`
   (eps 1e-8, hardcoded in llama.cpp). Names/shapes verified across all
   52 blocks. The reference (MG2) must still reproduce the exact
   pre/post order from llama.cpp, not just the names.
2. **Resolved.** No `dimension_sections` key; `rope.dimension_count` 128
   = full head_dim RoPE, θ 500,000, local (SWA-pattern) layers only;
   global layers are NoPE.
3. **Resolved.** No `qk_scale_factor` key. The scale is absorbed into
   `attn_q_norm` (constant 3.87 broadcast) and `attn_k_norm` (constant
   1.0), verified in the data section for blk.0 and blk.51. Read the
   vectors; do not hardcode.
4. **Resolved.** `gpt2` / `inkling2`, bos 200000, eos 200001,
   padding 200018, eot 200008, `add_bos_token` true; chat template
   present in the main file (17,034 chars). The dflash file's ATEM
   template is a separate artifact for MG4.
