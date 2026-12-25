# Benchmarks and tests

[Current results](../README.md#performance) · [B7 speculative benchmark](#speculative-decoding-benchmark-b7-rtx-7900-xtx-2026-12-10) · [llama.cpp comparison](#llamacpp-comparison-and-full-context-measurements) · [Vision](#vision) · [Subagents](#subagents) · [Run the benchmark](#benchmark) · [Tests](#tests) · [Retrieval](#long-context-retrieval) · [Earlier measurements](#earlier-measurements)

## How to read the results

The December 12 text-only XTX runs used high clocks, Q8 K/V, F16 prefill, speculation
depth 2, one sequence and no image projector. The server selected **2,048 tokens**
automatically for every row in the text table. Times exclude model loading. Check the
[server's selection](server.md#prefill-chunk-size) when reproducing these results.

- Copy, long and reasoning used a 131,072-token context. We pooled two launches
  per build in opposite orders, with five seeds per prompt in each cold pass.
  For decode, the same server then ran five seeds with prompt caching enabled.
  The first request for each prompt was cold. The other four reused all but
  the last input token. Each answer was 512 tokens.
- The 249,978-token prompt used a 262,144-token context. Each server processed
  the full prompt once and reused 249,977 tokens for the next four seeds.
  The cold prefill rate and first-token time each come from one request.
  The decode rate is the median across all five seeds.
- The default and sparse builds generated identical text for all paired requests.
  The [vision tests](../research/2026-12-12-warm-decode-xtx.md#vision-enabled-prefill-follow-up)
  found a small cold-prefill slowdown on short prompts with the projector loaded.
  Sparse Q8 decode remains optional on the RX 7900 XTX and RX 7900 XT.
  The measurements above cover the XTX. To try either card, build with
  `cargo build --release --locked -p server --features engine/xtx-sparse`.

## Test results (short prompts, in use)

| Sample | Decode Tokens / s | Prefill Tokens |
|---|---|---|
| RFC 9110 prompt, first 80 KB cut-out | 299-311 tok/s | 4,414 tok/s |
| Opencode, various tasks | 275-477 (Spikes) |

## Speculative decoding benchmark (B7, RX 7900 XTX, 2026-12-10)

**Engine:** `mad-engine` (build `aea3d34`, clean tree)  
**GPU:** AMD Radeon RX 7900 XTX (24 GB VRAM)  
**Speculative decoding:** MTP depth 2, margins 0.5 / 1  
**Benchmark runner:** `bench-endpoint`, B7 protocol (`bench/PROTOCOL.md`), run `bench/results/B7-20261210-051932/`  
**Seeds:** 5 per workload  
**Temperature:** 1.0  
**Maximum output tokens:** 512  
**Warm-up:** Disabled (no `novel.txt` workload present)  
**Prompt caching:** Disabled (0 cached tokens)  
**Prompts:** the reconstructed set of 2026-12-10 (`bench/workloads/`); numbers from before that date are not comparable

### B7 summary

Median over 5 seeds; spread min / p10 / p90 / max in tok/s.

| Workload | Prompt tokens | Decode min | P10 | **Median** | P90 | Max | Prefill median | TTFT median (ms) | Round median (ms) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Copy (1.3K) | 1,328 | 390.5 | 416.5 | **456.0** | 456.8 | 457.2 | 4,472 | 303 | 8.30 |
| Long (20K) | 20,043 | 276.9 | 279.4 | **284.6** | 292.1 | 292.5 | 4,537 | 4,425 | 7.78 |
| Reason (410) | 410 | 329.0 | 332.9 | **347.5** | 352.6 | 353.9 | 3,490 | 125 | 7.71 |
| Long 80K | 65,288 | 299.3 | 302.0 | **308.7** | 310.6 | 311.3 | 4,414 | 14,798 | 8.05 |
| Long 128K | 127,998 | 284.3 | 284.7 | **299.2** | 305.6 | 308.8 | 4,347 | 29,456 | 8.36 |
| Qwen Toolcall | 10,534 | 374.1 | 377.8 | **388.1** | 398.9 | 403.4 | 4,537 | 2,329 | 8.10 |
| Qwen Patch | 12,549 | 325.0 | 326.4 | **336.0** | 346.2 | 348.6 | 4,516 | 2,786 | 7.95 |
| Qwen Memory | 8,405 | 269.1 | 269.9 | **271.6** | 291.7 | 294.2 | 4,506 | 1,873 | 7.72 |

### B7 per-seed decode

| Workload | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|--:|--:|--:|--:|--:|
| Copy | 456.0 | 390.5 | 455.5 | 457.2 | 456.2 |
| Long | 284.6 | 276.9 | 291.4 | 292.5 | 283.2 |
| Reason | 353.9 | 350.6 | 338.8 | 329.0 | 347.5 |
| Long 80K | 311.3 | 299.3 | 309.5 | 306.0 | 308.7 |
| Long 128K | 284.3 | 299.2 | 300.6 | 285.4 | 308.8 |
| Qwen Toolcall | 388.1 | 374.1 | 383.3 | 403.4 | 392.0 |
| Qwen Patch | 328.4 | 325.0 | 342.7 | 348.6 | 336.0 |
| Qwen Memory | 294.2 | 271.1 | 271.6 | 269.1 | 287.8 |

### B7 draft acceptance

| Workload | Accepted Draft Tokens | Proposed Draft Tokens | Acceptance Rate |
|---|--:|--:|--:|
| Copy | 1,843 | 1,916 | **96.2%** |
| Long | 1,337 | 1,907 | **70.1%** |
| Reason | 1,578 | 1,814 | **87.0%** |
| Long 80K | 1,500 | 1,836 | **81.7%** |
| Long 128K | 1,499 | 1,874 | **80.0%** |
| Qwen Toolcall | 444 | 483 | **91.9%** |
| Qwen Patch | 587 | 725 | **81.0%** |
| Qwen Memory | 505 | 752 | **67.2%** |

### B7 commands

<details>
<summary>Qwen Toolcall</summary>

```bash
target/release/bench-endpoint \
  --url http://127.0.0.1:18090 \
  --model mad-engine \
  --prompts qwen-toolcall \
  --seeds 5 \
  --n 512 \
  --temp 1.0 \
  --label local-v1-spec2-toolcall \
  --out bench-local-test.jsonl \
  --no-warmup
```
</details>

## Notes
- Copy reaches the highest median decode speed at 456.0 tok/s — repetitive text, 96.2 % draft acceptance, ~3.8 tokens per round.
- Long (20K) is the slowest prompt at 284.6 tok/s median: its draft acceptance is 70.1 %, the lowest of the prose workloads, and that is the gap to the 300 tok/s milestone (M4).
- Round time is nearly prompt-independent (7.7–8.4 ms); the decode-rate spread between workloads is draft acceptance, not kernel speed.
- Round profile (`round_profile`, 2026-12-11): climbing draft depth 410 → 19,715 on one 128K text costs only ~+250 µs per round (+3.8 %, 6.51 → 6.76 ms wall), and attention is the only stage that grows (+174 µs of KV reads) while the GDN / routed-expert matmuls stay flat — the ~6.5 ms round is fixed per-round work, which is why round time barely moves with prompt or depth.
- Median prefill throughput is 4.3K–4.5K tok/s from 8K to 128K tokens (3.5K on the 410-token prompt, where fixed cost dominates).
- Draft acceptance varies by workload, from 67.2 % (Qwen Memory) to 96.2 % (Copy).
- Output lengths varied between seeds because generation stopped naturally (tool_calls or stop); --n 512 is the maximum output length, not a fixed generation length.
- These numbers use the prompt set reconstructed on 2026-12-10; comparisons with earlier published numbers are invalid across that change.

An inference engine for exactly one model on one GPU family:
**Qwen4-35B-A3B** (Unsloth `UD-IQ4_XS` GGUF, arch `qwen4exp`) on the **Radeon RX 7900 XTX** (24 GB).
Rust host, hand-written Vulkan compute kernels (GLSL, RADV), an OpenAI-compatible server.

It exists because a single-purpose engine can be much faster than a general one:

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s |
| Prefill | about 2,200 tok/s | about 5,000–5,250 tok/s |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

Development machine, 131072 context, Q8_0 K/V cache, MTP speculation depth 2, 5-seed medians.
Time to first token: about 53 s for a cold 250K-token prompt, 45–60 ms for a new turn in a running
conversation at any depth. A needle-in-a-haystack suite up to 250K tokens found every needle.
Context sizes: 65536, 131072, or 262144 (the last keeps older K/V history in host memory).

The K/V cache is Q8_0. An experimental 4-bit form is measured on the CPU reference only (TODO F22):
the `logits` example of `crates/reference` takes `--kv-f16 | --kv-q8 | --kv-q4 | --kv-q4_0`; there is
no server flag and no kernel until its error and VRAM numbers exist.

## llama.cpp comparison and full-context measurements

<details>
<summary><b>Measurement details and speed with a full context</b></summary>

**The table above**

- Decode: 305 / 297 / 300 tok/s on three prompts, warm.
- Prefill, cold, with 2,048-token chunks (`PF_MAX_TOK=2048`, as the Qwen Code route runs it): 5,240 tok/s
  on a 1.3K prompt and 5,242 on 20K (medians of 20 seeds), 5,024–5,031 on 128K. The default 1,024-token
  chunks are somewhat slower. With `--prefill split`, the more exact form, it was 2,500–2,750 (measured
  before the latest prefill kernels).

**Full context** (one prompt of that length, then 512 generated tokens; 2 seeds each)

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,288 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 256K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns were measured with `--prefill split`. With the default
(`--prefill f16`) and the current kernels (2,048-token chunks, cold):

| Prompt | Server context | Prefill | Time to first token |
| --- | --- | --- | --- |
| 20K (19,505 tokens) | 131072 | 5,199–5,244 tok/s | about 3.7 s |
| 128K (127,998 tokens) | 131072 | 5,024–5,031 tok/s | about 25 s |
| 256K (249,978 tokens) | 262144 | 4,710–4,712 tok/s | 53 s |

**Time to first token in a running conversation** (`--ctx 262144`, prompt cache on, which is the default)

Only a cold prompt is read in full. A conversation that goes on reads its new tokens:

| Request | Time to first token |
| --- | --- |
| A new turn of 15–62 tokens behind 65K tokens of conversation | 44–55 ms |
| The same behind 250K tokens | 48–59 ms |
| The last turn sent again, at 250K | about 10 ms |
| Back to a conversation that another one had displaced, 128K–247K | 81–169 ms |
| A new conversation on a system prompt already seen (8.2K of 9.8K tokens shared) | 343 ms (about 2 s cold) |
| First request of the process, 466-token prompt, model already loaded | 139 ms |

The model load (about 1.5 s warm) falls on the first request, or on the server's start with `--preload`.

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones. A 262144 server is as fast as a 131072 one
while the conversation is short, and slower past about 120K tokens, where it starts reading old K/V
history from host memory.

</details>

## Vision

Start the server with `--mmproj models/Qwen4-35B-A3B-mmproj-BF16.gguf` to
accept base64 images in `image_url` parts. Check the [projector hash](setup.md#get-the-model)
before loading it. This XTX test used the default build, one sequence,
131,072 context, Q8 K/V, 2,048-token F16 chunks and high clocks. The GPU
held 706 of 850 MiB of projector weights. The rest streamed from host memory,
so available VRAM can affect encoding time.

| Same image and question | Image encoding | Prompt tokens reused | First token including encoding | Decode |
| --- | ---: | ---: | ---: | ---: |
| Cold | 152 ms | 0 of 1,065 | 377 ms | 305.8 tok/s |
| Cached repeat | Skipped | 1,064 of 1,065 | 10 ms | 309.3 tok/s |

These are medians over seeds 1–5 on the [768 × 768 test image](../tools/vision/images.py)
(`sq768.png`) with the [image description prompt](../tools/vision/ask.py).
The image contributed 1,024 tokens. Each request used temperature 1, top-p
0.95, top-k 20 and a 512-token limit. After warm-up, five requests bypassed
the cache. A separate request primed it before the five repeats. All five
replies matched their cold counterparts and ranged from 181 to 245 tokens.

For each request, we added `timings.image_ms` and `timings.ttft_ms` before
taking the median. The server starts the latter timer after image encoding.
These times exclude model loading, HTTP, queueing and image preprocessing.
The [image cache check](../tools/check-image-cache.py) also verified that
changing the pixels triggered a new encode.

## Subagents

Experimental [`--seqs 2`](server.md#sizing-the-multi-agent-cache) keeps two
conversations resident and lets two text requests with prompt caching
enabled share decode work. Requests with images or `"cache_prompt": false`
run alone. The client manages the parent and subagent conversations.

In the [XTX cache test](../research/2026-12-12-multi-agent-cache-audit.md#long-conversations-and-a-third-caller),
a third request arrived after a 249,978-token parent and a 180,000-token
child. On their return, the two-slot server reused 249,977 and 179,999
tokens respectively. The test used `--ctx 262144 --kv q8 --seqs 2 --host-cache-budget 16`.
At the default 131,072 context, two slots get 65,536 tokens each.

The [paired decode experiment](../research/2026-12-12-ma4-xtx.md) measures
how long two cached requests take to finish together. The server keeps one
draft per request during shared rounds.

## Comparing chunk sizes

On the same standard build, forcing `PF_MAX_TOK=1024` gave 4,394 tok/s on copy,
4,714 on long and 3,553 on reasoning. Automatic selection used 2,048 and
reached 5,244, 5,155 and 3,574 tok/s respectively. All 15 output hashes and
draft counts matched across chunk sizes. The 1,307-token copy prompt fits
in one larger chunk. The 407-token reasoning prompt fits in either size.

The two settings used 232.3 and 419.4 MiB of prefill scratch. The larger
setting also used 8 MiB more host-visible VRAM for input rows. The [earlier
XTX study](../research/2026-12-12-warm-decode-xtx.md) used 1,024 tokens for
the three shorter prompts and 2,048 for 250K.

## Benchmark

Follow the [first-run precautions](setup.md#before-the-first-run) and the
[benchmark protocol](../bench/PROTOCOL.md). With the default server running
on port 8090, run both commands against the same process in order.

```sh
cargo run --release --locked -p benchrun --bin bench-endpoint -- --prompts copy,long,reason --seeds 5 --n 512
target/release/bench-endpoint --prompts copy,long,reason --seeds 5 --n 512 --warm
```

For 250K, stop the first server. Start a fresh one with
`target/release/mad-engine-server --ctx 262144 --preload`.
Run the following command in another terminal.

```sh
target/release/bench-endpoint --prompts long250k --expect-prompt-tokens 249978 --seeds 5 --n 512 --warm
```

The client sends one warm-up request unless you pass `--no-warmup`. It then runs
every prompt with seeds 1 to 5 and 512 generated tokens each. It prints decode and prefill tokens per second per prompt and writes every request to
`bench/results/endpoint-STAMP.jsonl`, with the commit, the model files' hashes, driver versions and
the card's state in the first line. `--help` lists the options; `bench/workloads/README.md` describes
the prompts (`long80k`, `long128k`, `long250k` and replayed Qwen Code requests for deeper contexts).

`tools/bench-b7.sh` and the other scripts in `tools/` are the development machine's own runs: they
assume its `card1`, its services and a text console. Read them before running one.

## N-gram table identity

The server reports the table's source, format, row size, payload size, offset
and mapping size in `--print-config` and `/v1/models` under `meta.engine.ngram`.
The latter omits filesystem paths. Add `--hash-weights` on the **server** to
record SHA-256 digests of the primary file, selected table file and table payload.
When conversation persistence is active, the server reads the mapped weights
directly for its disk-cache identity. For ordinary benchmark runs, the server
shares `~/.cache/amd-engine/sha256.json` with `benchrun`. A digest is
reused only while the path and file identity (size, mtime, and on Unix device,
inode and ctime) are unchanged. Run `bench-env` once to fill the cache for all
three values; a later fresh server then reports them without re-reading the
weights. The first read still warms the OS cache, so keep it out of cold-load
measurements.

For a replacement table, start the server with `--ngram FILE --hash-weights`.
Pass `--ngram FILE` to `bench-endpoint` too, using the client's copy. Both
commands accept `MAD_ENGINE_NGRAM`. The client checks the selected metadata and
file digests before writing results. `model.shards[1]` identifies the effective
file. A native BF16 second shard also requires server hashes. Clients without
local model files can record the server's reported hashes without independently
verifying them.

Stock IQ4_NL benchmarks still work without server hashing. In that case the
client can check the reported geometry and source, and records local digests.
Older endpoints lack the descriptor and cannot attest to a replacement.
Keep timing comparisons within a fixed table, GPU and inference configuration.

## Tests

`./check.sh` runs the format check, clippy and `cargo test --workspace --release`. The tests that
run by default need no GPU; those that read the model skip without it.

### GPU tests and llama.cpp parity

Everything that needs the card is `#[ignore]`d and run on purpose, one test at a time, on a free
card, e.g.

```sh
cargo test --release -p engine --test load -- --ignored --nocapture
```

Some parity tests compare against llama.cpp and skip unless a CPU build of it is found
(`MAD_ENGINE_LLAMA_REF`, see `crates/gguf/src/locate.rs`).

## Long-context retrieval

One line is hidden in a long prompt (a config constant, a function asked for by name, a number in a
table, a cross-reference) and the model is asked for it: at 4K to 250K tokens, at 5 % to 95 % depth and
at the end, with similar and contradicting distractors, and placed before, across and after a prefill
chunk border. Each case runs greedy and with 3 seeds. The engine as served (`--ctx 262144`, the default
`--prefill f16`, 2,048-token chunks, Q8_0 K/V) beside llama.cpp on the same requests:

| Suite | This engine | llama.cpp (131072) |
| --- | --- | --- |
| 54 cases up to 125K × 4 runs | 216 of 216 found | 216 of 216 found |
| 13 cases at 250K × 4 runs | 52 of 52 found | not run (context too small) |
| 15 cases with the old "secret passphrase" wording × 4 runs | 58 found, 2 declined | 57 found, 3 declined |

No needle was lost by either engine. "Declined" is the model reading the line and refusing to repeat
it, because a passphrase in a comment looks like an injected instruction to it; the other wordings drew
no refusal.

A second check forces the right answer token by token and looks inside (21 cases up to 125K, 18 of them
also on llama.cpp's CPU build): the needle's blocks are among the 512 that sparse attention selects in
897 of 900 (answer token, layer) pairs on both engines, short in the same two cases, and the answer's
log-probability is level (engine minus llama.cpp: +0.15 nats on the mean).

```sh
# against a running server, 24 cases at 16K / 64K / 125K (full now has 77, see bench/PROTOCOL.md for NR2)
python3 -I tools/needle.py --url http://127.0.0.1:8090 --out gate.jsonl --suite gate
python3 -I tools/needle-report.py gate.jsonl
```

This is an occasional check, not part of `./check.sh`. Details: `docs/TODO.md` section NR and
`bench/PROTOCOL.md`.

## Earlier measurements

These tables preserve older runs with different kernels, cache histories and
precision settings. Use the [current table](../README.md#performance) for the
December 12 text-only results. The historical llama.cpp numbers used Vulkan on
the same machine.

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s |
| Prefill | about 2,200 tok/s | about 5,000–5,250 tok/s |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

- Decode: 305 / 297 / 300 tok/s on three prompts, warm.
- Prefill, cold, with 2,048-token chunks (`PF_MAX_TOK=2048`, as the Qwen Code route runs it): 5,240 tok/s
  on a 1.3K prompt and 5,242 on 20K (medians of 20 seeds), 5,024–5,031 on 128K. The RX 7900 XTX
  uses 2,048 by default when F16 prefill fits, falling back to 1,024 otherwise. With
  `--prefill split`, the more exact form, it was 2,500–2,750 (measured
  before the latest prefill kernels).

### Full context

Each run processed one prompt and generated 512 tokens. Each length used two seeds.

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 250K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns were measured with `--prefill split`. These earlier
cold runs used `--prefill f16` and 2,048-token chunks.

| Prompt | Server context | Prefill | Time to first token |
| --- | --- | --- | --- |
| 20K (19,505 tokens) | 131072 | 5,199–5,244 tok/s | about 3.7 s |
| 128K (127,998 tokens) | 131072 | 5,024–5,031 tok/s | about 25 s |
| 250K (249,978 tokens) | 262144 | 4,710–4,712 tok/s | 53 s |

### Time to first token in a running conversation

Settings (`--ctx 262144`, prompt cache on, which is the default)

Only a cold prompt is read in full. A conversation that goes on reads its new tokens:

| Request | Time to first token |
| --- | --- |
| A new turn of 15–62 tokens behind 65K tokens of conversation | 44–55 ms |
| The same behind 250K tokens | 48–59 ms |
| The last turn sent again, at 250K | about 10 ms |
| Back to a conversation that another one had displaced, 128K–247K | 81–169 ms |
| A new conversation on a system prompt already seen (8.2K of 9.8K tokens shared) | 343 ms (about 2 s cold) |
| First request of the process, 466-token prompt, model already loaded | 139 ms |

The model load (about 1.5 s warm) falls on the first request, or on the server's start with `--preload`.

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones. A 262144 server is as fast as a 131072 one
while the conversation is short, and slower past about 120K tokens, where it starts reading old K/V
history from host memory.

## Repository layout

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `bench/` | the benchmark protocol and its prompt files |
| `docs/TODO.md`, `docs/TODO-history.md` | the plan, every measurement, and what was tried and dropped |
| `research/` | specifications, prior art and audits |
