# Qwen3.6-35B-A3B (`qwen35moe`) — spec and port notes

Derived 2026-12-18 from:

- `unsloth/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` metadata (first 40 MB of the file, header + tensor
  directory; the dump below is what `tools/ggufdump.py` reads),
- `Qwen/Qwen3.6-35B-A3B` `config.json` and `chat_template.jinja` on Hugging Face,
- the Qwen4-35B-A3B spec (`research/01-model-spec.md`) and its GGUF headers
  (`research/gguf-header-*.txt`) for the diff.

**Status legend as in research/01.** Nothing here was executed on the GPU; the engine port is the
TODO **QM** section. `Config::from_gguf` already parses this arch (commit of 2026-12-18);
`Weights::from_gguf` refuses it until QM1 lands.

## 1. GGUF metadata (actual file)

| key | value |
|---|---|
| `general.architecture` | `qwen35moe` |
| `general.name` | `Qwen3.6-35B-A3B` |
| `qwen35moe.block_count` | 40 (**no** `nextn_predict_layers` in the UD file) |
| `qwen35moe.context_length` | 262144 |
| `qwen35moe.embedding_length` | 2048 |
| `qwen35moe.attention.head_count` / `head_count_kv` | 16 / 2 |
| `qwen35moe.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35moe.rope.dimension_count` | 64, sections [11, 11, 10, 0], freq_base 1e7 |
| `qwen35moe.full_attention_interval` | 4 (no `attention.recurrent_layers` bool array) |
| `qwen35moe.expert_count` / `expert_used_count` | 256 / 8 |
| `qwen35moe.expert_feed_forward_length` / `expert_shared_feed_forward_length` | 512 / 512 |
| `qwen35moe.ssm.*` | conv 4, state 128, groups 16, dt_rank 32, inner 4096 |
| `tokenizer.ggml.model` / `pre` | `gpt2` / **`qwen35`** (same llama.cpp regex as qwen4) |
| vocab | 248320 (`output.weight` [2048, 248320] Q6_K, `token_embd.weight` Q8_0) |
| special ids | bos 248044, eos 248044; image 248056, video (config.json) |
| sampling defaults | top_k 20, top_p 0.95, temp 1.0 |

Absent vs `qwen4exp`: `hyper_connection.*`, `attention.indexer.*`, `attention.compress_ratios`,
`attention.recurrent_layers`, `ple.*`, `nextn_predict_layers`, `embedding_length_per_layer_input`.

## 2. Tensor map (733 tensors)

Per GDN layer (30 of them, `il % 4 != 3`):

- `blk.N.attn_norm.weight` [2048], `blk.N.attn_gate.weight` (output gate, 4096 rows)
- `blk.N.ssm_conv1d.weight`, `blk.N.ssm_a`, `blk.N.ssm_dt.bias`, `blk.N.ssm_norm.weight`
- `blk.N.ssm_alpha.weight` / `blk.N.ssm_beta.weight` — **separate** (qwen4exp fuses `ssm_beta_alpha`)
- `blk.N.ssm_out.weight`
- `blk.N.ffn_{gate,up,down}_{exps,shexp}`, `blk.N.ffn_gate_inp{,_shexp}`, `blk.N.post_attention_norm.weight`

Per attention layer (10 of them):

- `blk.N.attn_q.weight` [2048, 8192] — interleaved per head q|gate (same layout as qwen4exp's
  `attn_q`, but **not** fused with k/v: qwen4exp has one `attn_qkv_gate` [12288])
- `blk.N.attn_k.weight` / `blk.N.attn_v.weight` [512, 2048], `blk.N.attn_output.weight` [4096, 2048]
- `blk.N.attn_q_norm.weight` / `blk.N.attn_k_norm.weight` [256], `blk.N.attn_norm.weight`,
  `blk.N.post_attention_norm.weight`, ffn stack as above
- **no** indexer tensors (`attn_indexer_q/k` etc. do not exist), **no** `hc_*` tensors anywhere.

Top level: `token_embd.weight`, `output_norm.weight`, `output.weight`. No `per_layer_token_embd`
(PLE table), no `output_hc_*` (qwen4exp's hyper-connection head), no `blk.40.nextn.*` (MTP block —
the MTP GGUF `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` adds one).

## 3. Diff to `qwen4exp` (what the engine must drop)

| subsystem | qwen4exp | qwen35moe |
|---|---|---|
| residual | 4 hyper-connection streams (`hc_attn/ffn_{norm,up,down_inject}`, `output_hc_*`) | plain residual 2048 |
| PLE | layer 1, ngram 3, host table | absent |
| attention | indexer top-2048 sparse + K/V compress ratio 4 | dense full attention, no compression |
| MTP | block 40 with `nextn.*` | absent in UD file (optional via MTP-GGUF) |
| GDN weights | fused `attn_qkv_gate`, `ssm_beta_alpha` | separate `attn_q`/`attn_k`/`attn_v`, `ssm_alpha`/`ssm_beta` |
| trained ctx | 1048576 | 262144 |

Everything else — GDN math (conv 4 / 16×128 / 32), MoE shape (256×8, 512 + shared 512), RoPE
(interleaved M-RoPE, 64 dims, θ 1e7), vocab — is identical, so the GDN, MoE, GEMM, sample and
speculation kernels carry over as-is once the plumbing feeds them.

## 4. Port plan (TODO QM)

1. **QM1** — done 2026-12-18: parallel `model::qwen35::Qwen35Weights` (plain residual, unfused
   qkv + separate gate, no PLE/indexer/MTP, tensor-coverage assert); `Weights` untouched, the
   `load.rs` guard stays until QM3.
2. **QM2** — `reference`: CPU forward for `qwen35moe` (plain residual, dense attention, no PLE);
   parity against llama.cpp `qwen3_5_moe` before any GPU claim.
3. **QM3** — `engine`: prefill/decode graph without HC mixers and without the indexer/sparse path
   (dense attention window), retune grids (`tools/tune`), F16-prefill budget at 262144 ctx.
4. **QM4** — serving: MTP speculation off by default for non-MTP files; `--spec` needs the
   MTP-GGUF to stay on; vision tower against `mmproj-BF16.gguf` (separate file, vit crate exists).
5. **QM5** — gates: KL gate vs the QM2 reference, B7 bench, needle at 262144.