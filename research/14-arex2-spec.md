# 14 — AREX-2 (`qwen35` dense) port spec

Written 2026-12-21 from the model card, the GGUF headers of the local files and the first
llama.cpp measurements on the XTX. Nothing here was executed inside the engine yet.

## The model

BAAI/AREX-2 (revision `d4e3502f92d9e889031c2d04e387ab2eb3520268`), an agentic research model on
the Qwen3.8-27B base. GGUF arch **`qwen35`** (dense), vision-layout checkpoint
(`Qwen3_5ForConditionalGeneration`), served text-only.

Local files (downloaded 2026-12-21, `~/ai-models/arex2/`):

| File | Size | Role |
| --- | --- | --- |
| `BAAI_AREX-2-IQ4_XS.gguf` (bartowski) | 15.24 GB | target: 851 tensors, IQ4_XS/Q6_K/Q8_0/Q5_K/Q4_K/F32 — all types already in the quant crate |
| `mtp-BAAI_AREX-2-teacher-Q4_0.gguf` (tieubaoca) | 2.17 GB | MTP draft sidecar, **trained** on AREX-2 (from the Qwen3.8 BF16 MTP head), 18 tensors |
| `mtp-BAAI_AREX-2-pi-3epoch-shared-Q4_0.gguf` | 0.20 GB | smaller sidecar; **no `token_embd`/`output`** — llama.cpp cannot load it as `--model-draft` (checked, fails); dropped |

Text hyperparameters (from `config.json` and the GGUF header):

- 64 blocks = 64 trunk + **no MTP in the release file** (config declares `mtp_num_hidden_layers = 1`,
  the weights are not shipped — that is the "no free speculation" claim, confirmed by the header).
- 48 GDN + 16 full-attention layers, `full_attention_interval = 4`, pattern `(i+1) % 4 != 0`
  (same as qwen35moe/qwen4exp).
- n_embd 5120; full attention: 24 Q / 4 KV heads × 256, `attn_output_gate` (swish), q/k norms 256.
- GDN: conv kernel 4, state 128, 16 key groups, time-step rank 48, inner 6144.
- Dense FFN 17408 SwiGLU on every layer (no MoE, no shared expert).
- RoPE: sections [11, 11, 10, 0] (mrope interleaved, text-only uses the 32-dim part), base 1e7,
  `rope.dimension_count` 64, partial rotary 0.25.
- Vocab 248 320, tokenizer `pre = qwen35` (the regex the engine already accepts), ctx 262 144.
- RMS eps 1e-6.

### Tensor map (target, 851 tensors)

Per GDN layer (48): `attn_norm`, `attn_qkv` [5120, 10240] (q 6144 | k 2048 | v 2048),
`attn_gate` [5120, 6144], `ssm_a` [48], `ssm_alpha`/`ssm_beta` [5120, 48] each,
`ssm_conv1d` [4, 10240], `ssm_dt.bias` [48], `ssm_norm` [128], `ssm_out` [6144, 5120],
`post_attention_norm`, `ffn_{gate,up}` [5120, 17408], `ffn_down` [17408, 5120].

Per full-attention layer (16): `attn_norm`, `attn_q` [5120, 12288] (q | gate interleaved, as
qwen35moe), `attn_q_norm`/`attn_k_norm` [256], `attn_k`/`attn_v` [5120, 1024],
`attn_output` [6144, 5120], `post_attention_norm`, dense FFN as above.

Whole file: `token_embd` IQ4_XS [5120, 248320], `output` Q6_K, `output_norm` F32.

### Draft sidecar (teacher, 18 tensors)

One full-attention MTP block `blk.64` (`attn_q` [5120, 12288], `attn_k`/`attn_v` [5120, 1024],
`attn_output` [6144, 5120], dense FFN 17408, norms) + `nextn.eh_proj` [10240, 5120]
(embedding ⊕ hidden fusion, like the qwen4exp MTP block) + `nextn.{enorm,hnorm,shared_head_norm}`
+ **its own** `token_embd` Q5_K and `output` Q6_K. `nextn_predict_layers = 1`, block_count 65.
This is a standalone draft model in the llama.cpp `--spec-type draft-mtp` sense.

## Measured baseline (llama.cpp Vulkan, XTX, 2026-12-21, `tools/arex2-baseline.sh`,
`bench/results/card-cycle-20261221-074102/`)

| Config | Decode | Prefill | Draft |
| --- | --- | --- | --- |
| plain IQ4_XS | 21.7–22.4 tok/s (46 ms/token ≈ 330 GB/s = 34 % of the 960 GB/s bar) | ~490 tok/s | — |
| + teacher MTP, n-max 2 | 19.7–25.2 tok/s | ~370–430 tok/s | acceptance 0.56–0.90, mean len 2.1–2.8 |

Readings:

1. The Vulkan llama.cpp path runs the dense round at only ~34 % of bandwidth — per-round overhead
   (wave32 small matvecs at 5120 width, 64 layers, GDN state ops), not bandwidth, is the limit.
   That is the room a hand-written engine path has to claim.
2. The teacher MTP head transfers well: acceptance up to 0.90 with mean len 2.78 on `copy.txt`.
   A draft round costs ~2.4× a plain round in this build (two sequential draft steps + its own
   embd/head reads), so the measured speedup is small here — but in the engine's fused verify
   window the draft block is ~0.6 GB on top of 15.2 GB, i.e. nearly free per round.
3. Bandwidth budget for the engine: 15.24 GB per plain token. At the qwen4exp decode path's
   measured ~48 % of bandwidth (465 GB/s) plain decode is ~30 tok/s; with depth-2 MTP at mean len
   ~2.5 the round is ~15.8 GB → **~75–105 tok/s**. 100 tok/s is in reach; 200 tok/s is not
   (that would need ~3.3 TB/s on a dense file — no card has it).

## Port plan (TODO AR)

The skeleton is qwen35moe's minus MoE: GDN and dense-attention kernels, prefill scheme and the
parity tooling all exist. New ground: the dense FFN decode path at 17408/5120, the widths
(5120 embd, 24/4 heads), and the MTP sidecar as a second loaded model (the engine's MTP today is
in-file `blk.40` for qwen4exp; the DFlash2 drafter shows how to load a second GGUF).

- **AR0 (done 2026-12-21)**: `Arch::Qwen35Dense` parses `qwen35` (config `check()` pins the
  AREX-2 shape; the sidecar's 65-block file parses with `has_mtp()`); `mad-engine info` reports
  both files. `Weights::from_gguf` still refuses (loud AR error).
- **AR1**: CPU reference forward (`reference::qwen35dense`), parity vs `~/llama.cpp-rdna3`
  (`qwen35.cpp` exists there and the build runs — the baseline above loaded the file fine).
- **AR2**: GPU decode + prefill: dense FFN matvec path, GDN at 48 value heads / inner 6144,
  dense attention at 24/4 × 256, KL gate + greedy tests mirroring `tools/q35-test.sh`.
- **AR3**: MTP sidecar: load the teacher GGUF as a draft model, `nextn.eh_proj` fusion, verify
  window over the draft block (the qwen4exp MTP machinery is the template; the DFlash2 drafter
  loader the precedent for a second file).
- **AR4**: card benchmarks per `bench/PROTOCOL.md` vs the baseline above; acceptance reporting.

Order note: AR1/AR2 give a correct-but-slow engine (~30 tok/s plain). The speed story needs AR3.