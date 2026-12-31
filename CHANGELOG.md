# Changelog

Measurements and the history of every subsystem are in `TODO.md` and `TODO-history.md`; this file lists
what changes for someone who uses the engine.

## 0.5.0

- The new [daily profile](docs/c102.md#daily-profile) supports one
  sequence at 64K, 128K and 256K on the RX 7900 XTX. It keeps expert
  weights on the GPU and uses automatic drafts. Try `--daily` with
  the profile helper included in both Linux XTX bundles.
- The [1M coding profile](docs/c102.md#1m-coding-profile) is experimental.
  Use `xtx_profiles.py --ctx 1048576 --code` to inspect it. The helper
  prints commands with `--command plan` or `--command serve`.
- The profile verifies up to three MTP drafts, checks longer answer
  matches before copying text and budgets an extra 156 MiB for expert
  weights. The 128K default and the other profile commands are unchanged.
- In development tests at 1,048,064 input tokens, median Python decode
  went from 222.6 to 261.2 tok/s. English prose went from 198.6 to
  220.9 tok/s. See [measurements and limitations](docs/c102.md#near-capacity-checks).
- For [#33](https://github.com/Maggus407/Crimson/issues/33), the
  [memory plan](docs/server.md#planning-for-512k-and-1m-on-smaller-hosts)
  can admit a fixed Q8 history on tighter Vulkan host heaps. The system
  RAM reserve stays at 4 GiB. This applies to two 512K slots or one
  1M slot without parking. When there is room for a prompt checkpoint
  per slot, the worker reserves the set before serving. With disk caching
  enabled, both slots can share a single 4 MiB transfer buffer on a tight
  heap. Both long windows remain experimental.
  Incompatible explicit KV sweep layouts now fail before the server
  listens. The plan also warns when it reduces parking capacity.
- The Linux [disk cache](docs/server.md#conversations-on-disk) now supports
  two slots. An orderly shutdown saves eligible histories separately.
  A restore can run alongside a request on the other slot.
- The README now links to the [experimental multi-GPU setup](research/multi-gpu/README.md)
  for source builds. The standard XTX profiles use one GPU.

## 0.4.0

- The Linux RX 7900 XTX bundles include [opt-in profiles](docs/c102.md)
  for 64K, 128K, 512K and 1M text contexts. Use `xtx_profiles.py` to
  inspect the memory plan and server commands. The default window stays
  at 128K. Source builds can enable the profiles with `engine/kv-overlap`.
- The long profiles overlap KV transfers with independent GPU work,
  reuse device memory for expert weights during decode and choose the
  number of host layers within the available memory budget. At one million
  input tokens, the measured cold prose request took 184.55 s including
  512 generated tokens, down from 261.90 s.
- A separate [experimental two-sequence configuration](docs/server.md)
  can keep two 512K Q8 conversations. The sequences share checkpoint
  capacity under tight host memory budgets. Thanks to @JinDongLi2002 for
  [requesting this](https://github.com/Maggus407/Crimson/issues/33).
- Explicit KV sweep layouts now go through the same checks during
  memory planning and load.

## 0.3.1

- On Linux, `--disk-cache` now hashes model shards in parallel at startup.
  The new cache key skips conversations saved with the previous hash.
  When combined with `--hash-weights`, a reporting cache miss can cause
  a second read of the weights. Thanks to @yzxzyz for #30.
- Fixed intermittent checkpoint and disk-cache test failures when the
  crash test started a child process. Thanks to @yzxzyz for #32.

- Select the Radeon AI PRO R9700 on RADV GFX1201 with `--device` to
  use V7 prefill automatically. When memory permits, the server uses
  2,048-token F16 chunks. It tries expert batches of 8,192 tokens, then
  4,096, then a single chunk. Smaller batches shorten the wait after
  cancellation. See the
  [measurements and controls](docs/benchmarks.md#radeon-ai-pro-r9700-prefill).
- On Linux x86-64, set `PF_PLE_READAHEAD=1` to request missing pages of
  the bundled IQ4_NL n-gram table ahead of CPU reads. This can help the
  first request when the table is cold and slow down later requests.
  It is off by default.

## 0.3.0

- Experimental long contexts now include 384K, 512K, 768K and 1M tokens.
  Use Q8 KV, one sequence and `--experimental-context`. Check memory with
  `--print-plan` first. Serving 768K or 1M also requires `--confirm-context`
  with the exact token count. [Capacity and validation](docs/context-compression-report.md)
  describes the limits, including what has been tested for retrieval.
- Source builds can enable experimental multi-GPU inference with
  `cargo build --release --locked -p server --features multi-gpu`.
  [Multi-GPU setup](research/multi-gpu/README.md) covers layer splits,
  pipelines, handoff and replicas. This mode does not support `--disk-cache`.
- The server supports Q8_0 host n-gram tables and reports reasoning token
  usage in chat completions.

- On the RX 7900 XTX, eligible text requests now use twelve-column verification
  automatically with `--mmproj`. Image requests and loads with insufficient free VRAM
  keep four columns. Thanks to [yzxzyz for reporting this](https://github.com/Maggus407/Crimson/issues/31).

- Linux servers can keep conversations across restarts and unloads with `--disk-cache DIR`.
  This opt-in feature is based on [PR #25 by yzxzyz](https://github.com/Maggus407/Crimson/pull/25).
  The v3 format checks compatibility with the loaded decoder and verifies payload blocks
  before reuse. Earlier cache files are skipped. The files contain private conversation data.
  See [conversations on disk](docs/server.md#conversations-on-disk) for setup, limits and diagnostics.

## 0.6.0 (2026-12-22)

- Upstream merge: the 14 Crimson commits since the fork point are merged in (TODO merge session,
  `cargo check --workspace` and `./check.sh --quick` green at the merge commit): batched prefill
  with the KV sweep (`PF_BATCH_TOK`, `PF_XTX_PREFILL`), the compact 16K prefill, 512K/1M expert
  memory, resident slots with rotation for up to five text requests, adaptive solo decode, the
  wide verify window, per-request diagnostics with `x-request-id`, the bridge MTP draft split and
  the hardened Chat Completions / Messages compatibility with its API regression tests. Fork
  features all survive the merge (LoRA, MAD-FWSP, q35-dense, `--stream-whole`, the 300K context,
  the HUD, the tree window); the perf-affecting upstream commits still owe their XTX baseline
  validation through `tools/card-cycle.sh` before a speedup is claimed.
- README rebuilt around a menu grid: usage modes (plain console, HUD default, web dashboard,
  agent console), the six-plus-one features, the tested-model families (Qwen4 trio and the
  `qwen35` family — Qwen3.8-27B, AREX-2, Qwen3.6-35B-A3B), the `mad-engine agent` flags, and the
  server-options table brought up to date (`--web`, `--spec-adaptive`, `--spec-tree`,
  `--prefill-chunk`, `--fwsp`, the experimental contexts and seats).
- Repository hygiene: `CONTRIBUTING.md` moves to `docs/`, the banner and screenshots to
  `docs/img/`, the loose run scripts to `tools/`; `server.log` and `heat.json` (a runtime
  `--expert-heat` artifact) are gitignored, and the dead `card-20261219/` folder is gone.

## 0.5.0 (2026-12-22)

- AREX-2 long prompts (TODO AR4): the chunked prefill no longer loses the card on prompts
  above ~18.4K tokens — the `qwen35` dense prefill now splits its command buffer every 512
  dispatches (`PF_FLUSH_K`, 0 restores the old shape). No output change (the KL gates are
  untouched); the PROTOCOL sweep runs end to end: plain 38.5-39.4 tok/s, teacher MTP 56-63
  tok/s inside on copy/reason.
- AREX-2 (TODO AR, user request): BAAI's dense 27B (`AREX-2-IQ4_XS`, arch `qwen35`) is now a
  third served model beside Qwen4-35B-A3B and Qwen3.6-35B-A3B — CPU reference with llama.cpp
  parity, GPU decode, chunked prefill (16/16 argmax vs steps, worst KL 4.4e-6), the teacher
  MTP sidecar draft (acceptance 0.605 vs the 0.5 floor, greedy streams identical to
  llama.cpp's draft-mtp reference), and the `:18092` q35 server route;
  `tools/arex2-bench.sh` runs the PROTOCOL.md-shaped sweep.
- LoRA (TODO `todo/2026-12-22-lora-r32.md`): rank up to 32 and `q/k/v/o` adapter targets,
  plus a PEFT safetensors → MAD adapter converter; the unknown-targets stem parse fixed
  (it rejected every adapter) and the load probe knows q/k/v.
- Web dashboard (TODO WD2): with `--web`, the dashboard's port also serves the chat page —
  a Chat tab streams answers from the server's own OpenAI endpoint (same admission permit,
  same engine worker), with per-answer tok/s and first-token time, Enter/Shift+Enter, Stop
  and Clear. The working-directory picker stays open. Stats-only behaviour is unchanged, and
  `--web` without the page still serves the same stats.
- Chat template: `reasoning_effort` is left UNDEFINED when a request names no effort, so
  the AREX-2 qwen35 template's `|default('xhigh')` fires and the server becomes ready
  without an explicit effort (qwen4 behaviour unchanged).
- Server: the q35 (dense) `/v1/models` reports the real architecture and GenStats
  `predicted_s` is total generation seconds, not per-token (the API used to report
  ~20000-35000 tok/s on the dense path).

## 0.4.0 (2026-12-20)

- Agent: the tool-round limit default rises from 32 to 96 and is now configurable —
  session setting `rounds` (`/engine plan rounds=N`, the General settings menu, and the
  `engine_configure` tool), 1..1024. Long tool sessions no longer stop with
  "tool round limit" at the old default.
- Agent: the context-size menu offers 512k and 1M when the worker runs with the matching
  `--ctx`; the planner accepts every tier the server has always supported.
- Tool routing: the `tool_search` description says the catalog holds tools that are not
  shown and to search before concluding one is missing; an unclear ranking gets one
  host-side widened pass. Refusing a search with no open handles no longer prints an
  empty handle map.
- CLI: `mad-engine tokenize` / `render` report a readable error instead of a panic on
  broken stdin, JSON or model files.
- The engine computes the same tokens on the same inputs; no decode, kernel or default
  serving setting changed.
## 0.2.0 (2026-12-17)

- The project is now MAD-Engine. Use `mad-engine agent`, `mad-engine info` and
  `mad-engine server`. Install the matching `mad-engine-server` beside `mad-engine`.
  Existing model IDs, session directories and environment variables still work.

- The experimental coding agent now stores new sessions in format 7.
  Preview an upgrade with `mad-engine agent migrate` before using `--apply`.
  Older clients require a [pre-upgrade backup](docs/harness/README.md#going-back-to-an-older-client).
- Inspect local model profiles and preview a change with `agent model-switch PORT`.
  Applying the change requires explicit approval. The tested 27B profile supports
  text only. Session history survives the return to the 35B worker.
- Reduced snapshot verification and session storage overhead. Preparing a fresh
  Python interpreter early requires both `AMD_AGENT_PREPARE_PYTHON=1` and
  `--check python`. Performance targets for large projects remain open.
- [Restricted agent defaults](docs/harness/h00-5/release-defaults.md) keep edits,
  checks and live input opt-in. Side replies cannot authorize actions. Live
  follow-ups reject recognized unsupported requests and recheck saved instructions
  on resume. Automatic repair and Git publication remain unavailable.
- `agent doctor` now identifies Git demo builds. Server `--print-config` reports
  listener policy, optional build features and the source of Side, Swarm and
  decision settings. Package builds reject unexpected Cargo features.

## 0.3.1 (2026-12-17)

- The control center shows the model it serves and the vision projector's state: a MODEL line with
  the reported name (`general.name`, else `--model-id` / `--alias`) and `vision: mmproj on · FILE`
  or `off`. The header is MAD-ENGINE now.
- Renamed the reported default model id from `mad-engine` to `MAD-Engine` (the `owned_by` field of
  `/v1/models` with it). Any requested model name is still accepted, so clients pinning
  `mad-engine` keep working; the binaries keep their names.
- Fixed: the CONTEXT chart was missing from the history grid until the first request ran — it now
  sits on the grid from the first frame, at zero until a request gives it something to show.

## 0.3.0 (2026-12-17)

- Added `--stream-whole`: a streaming answer carries the whole decode in one burst when it ends
  instead of a delta per few tokens. The SSE protocol is unchanged — only the pacing — so a client
  that cannot measure token arrivals still gets one clean number: its wall time over the completion
  tokens is the outside generation speed, to sit beside the `timings.predicted_per_second` the engine
  reports from inside.
- `bench-endpoint` books both speeds per request now: `tok_s` (decode inside the engine, from its
  `timings`) and `ext_tok_s` (outside: completion tokens over the whole wall time, prefill included),
  in the JSONL rows, the per-seed line and the closing table.
- The control center's history grid is a 3×2 table now — GPU load, VRAM and card power over the
  context window's fill, the decode rate and the junction temperature. Every chart rides a fixed
  scale with its value grid lines drawn through (load 25–100 %, VRAM 6–24 GiB, power 50–400 W,
  context 25–100 %, decode 130–550 tok/s, junction 10–110 °C) and a time ruler under it that follows
  the `<` / `>` time zoom. A narrow terminal keeps the old 2×2 of four charts.
- Fixed: the control center jolted at a phase switch (prefill → decode) — log lines written behind
  the alternate screen scrolled it. With the HUD up, the server's log now goes to
  `/tmp/mad-engine-server-hud.log` instead of the terminal; the screen keeps its one stable frame.
- The `--round-log` lines carry two more fields on MTP rounds: `alt1`, the draft head's second
  candidate at position 1, and `rej1`, the token the trunk sampled when draft 1 itself was rejected.
  With `tools/tree-headroom.py` they measure the draft-tree headroom offline (TODO O1): how often a
  rejected draft 1 landed on its own second candidate, the rate a `[id, d1, d1', d2]` window would
  convert. Logs of older builds keep parsing; the tool refuses a log without the fields.
- Fixed: `--prefill-chunk N` alone was silently overridden at load — the server's auto-selection
  read only `PF_MAX_TOK`, so the flag took effect only when the environment carried the same value.
  The auto-selection and the pre-load chunk report now consult the flag first, then the environment;
  `PF_MAX_TOK` conflicting with the flag is still refused at start.
- Added `--spec-adaptive`: the draft depth of every position is capped by its measured acceptance — a
  position whose moving acceptance falls under 0.10 stops being drafted, and a probe round every 96 MTP
  rounds re-measures the first cut position, so one that recovers comes back. Like every depth choice it
  cannot change the produced tokens (every draft is verified); it only trades draft and window cost
  against acceptance. Off by default; not yet measured against the serving gate (TODO I1).
- Added `--mtp-q4k`: the MTP block's expert tensors are repacked Q5_K → Q4_K in memory at start, so the
  draft path runs the trunk's proven Q4_K expert kernels at 4.5 instead of 5.5 bits per weight. Drafts
  are verified, so quality cannot change; acceptance may dip a little. Measured as a VRAM saving, not a
  speed one (`research/2026-12-14-session.md`).
- Added `--expert-heat FILE`: an expert-heat profile written at shutdown — per layer and expert, how
  often the router picked it (every 8th window sampled) — for expert caches and the choice of
  `--host-expert-layers`.
- Added the `ATT_ROUND` environment knob (64 / 128 / 256, default 64): attention columns scored and
  attended per prefill round. 128 / 256 amortise the prefill's score, top-k and combine over more
  queries (research/09 L3's cheap partial version: 19 ms of a 64 ms attention family at shallow depth);
  the round buffers grow with it (33 → 66 / 133 MiB), the per-column arithmetic is unchanged.
- `timings` labels GDN's three matvecs separately: `gdn_qkvz`, `gdn_ba`, `gdn_out`.
- The request body limit is now `MAD_ENGINE_BODY_LIMIT_MB` (default 128 MiB, was a fixed 64 MiB):
  a large file (a 70 MB book, say) posts to `/v1/chat/completions` in one request instead of
  being read in client-side chunks. A prompt past the context is still refused cleanly with
  `exceed_context_size_error` before any GPU work.
- Added LoRA support: `--lora FILE` loads a GGUF adapter (`adapter.type = "lora"`) and applies
  `scale · B (Aᵀ x)` after the `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ssm_out`, `ffn_down`,
  `ffn_down_shexp` and `ffn_down_exps` products of every block the adapter has tensors for, in
  decode, speculation, prefill and the MTP draft. One adapter per server; layers without adapter
  tensors keep the plain product, and a tensor the engine does not apply is a load error, never a
  silent skip. The rank goes up to 32 (was 8). `crates/oqe-conv`'s `lora-conv` converts a PEFT
  adapter directory (`adapter_config.json` + `adapter_model.safetensors`, q/k/v/o_proj at r ≤ 32)
  into this GGUF format.
- Added `POST /unload`, pending counts and per-sequence context reporting with contributions
  from [Lele7663 in PR #12](https://github.com/Maggus407/AMD-Engine/pull/12).
  Unloads have a separate queue and an optional `--unload-timeout`. A stopped worker
  reports HTTP 503 on `/health`. Busy queues send `Retry-After`.
- Added BF16 n-gram support following [arjeousski's PR #11](https://github.com/Maggus407/AMD-Engine/pull/11).
  Select a replacement with `--ngram` or `MAD_ENGINE_NGRAM`. Inspect the selection
  with `--print-config` and request digests with `--hash-weights`.
- The RX 7900 XTX selects 2,048-token F16 prefill when memory permits, checking
  on every load. Added shared BAR and available RAM checks. Host cache allocation
  failures can decline a park or checkpoint without stopping the worker.
  Eviction takes replay length and recency into account.
- Unrolled matrix products use the single-column pipeline for speculative decoding
  ([issue #13](https://github.com/Maggus407/AMD-Engine/issues/13)). Use `bash tools/check-spec.sh`
  to check parity locally. Startup checks subgroup support and logs driver and compiler
  details. Both binaries include the source commit in `--version`.
- The server recognizes delimiters by token ID, accepts `medium` reasoning effort
  and starts required tool calls immediately. The draft shortlist accepts zero
  or at least 4,096 entries. Duplicate options and missing values produce errors.
- The image limit applies per turn. Added `--image-strict-max` and `image_tokens`
  reporting. Model discovery checks the checkout's `models/` directory even when
  launched elsewhere. Errors identify the failing shard.
- Endpoint benchmarks omit the hostname, command line, URL and absolute input
  paths. The comparison tool understands older host-cache metadata.

- Added experimental `--seqs 2` for two resident conversations and overlapping
  text generation. The default remains one. At `--ctx 262144` each conversation
  keeps the full context. Smaller contexts are split between the two.
- Fixed stale pending-request counts after worker loss and preserved the original
  engine error for queued work held by a preloaded worker. A cancelled prefill
  counts only the prompt tokens actually decoded. Added
  `mad_engine_requests_disconnected_total` and [multi-agent release checks](tools/multiagent/README.md).

- A refused park leaves other conversations and their checkpoints intact. A successful
  park removes only the checkpoints needed after accounting for evictions. System
  headers and recent prompt ends stay with each conversation across resident switches
  and restores.
- Added optional `--host-cache-budget GIB` for host KV and checkpoint buffers.
  `--park-budget` keeps its existing scope. Chat timings now include `cache_memory`
  and ordered `cache_events`, including work before a cold request and both stages
  of a response with a reasoning budget.

- The server stops decoding if a GPU error occurs while parking a conversation, including
  before a request with `cache_prompt: false`. Insufficient parking space still allows
  the request to run and sets `timings.park_refused`. Rust callers of `Session::park_live`
  now receive `gpu::Result<ParkOutcome>` with `Skipped`, `Refused` or `Parked` on success.

- Added `--park` and `--park-budget` to configure how many conversations the server keeps
  in host memory and how much memory they share. Defaults remain 3 conversations and 4 GiB.
  Thanks to [@matthewlenz](https://github.com/matthewlenz) for the implementation and
  multi-agent benchmarks in [PR #9](https://github.com/Maggus407/AMD-Engine/pull/9).

- Added a [resumable kernel tuner](tools/tune/README.md) and a trace reader for cold
  prefill. The experimental `engine/xtx-sparse` feature stays off by default. In
  [XTX tests](research/2026-12-12-xtx-release.md), it improved decode throughput
  but slowed cold prefill. The GPU measurements used a development build that also
  contained separate, unpublished multi-sequence changes.

- Added an opt-in `gpu/blocking-wait` build feature for CPU-limited rentals. The default
  still polls GPU fences. [Testing on a second XTX](bench/PROTOCOL.md#testing-on-a-second-xtx)
  covers the portable test bundle and cloud baseline comparisons.

- `mad-engine --model FILE quant-check` compares a candidate GGUF against the current
  UD-IQ4_XS layout without a GPU. The loader now checks each tensor's role, shape and shard.
  `tools/compare-xtx.py` compares matched XTX benchmark runs offline.

- Experimental `--host-expert-layers N` moves selected routed experts to system memory for
  smaller RDNA3 cards. The XTX default remains zero. The server checks weight budgets before
  prefetching the lookup table.
- POST requests share eight slots. Excess requests return HTTP 503. Images are limited to
  16,384 embeddings per request. Fractional token limits are rejected.
- Cold requests bypass shared image embeddings. Prefix matching uses the full image ID and
  grid. Usage accounts for the forced end of reasoning.
- Updated `serde_json` to 1.0.157. Model metadata now reports `mmproj` and `round_log` as
  true or null and only the executable filename in `binary`.

## 0.2.0 (2026-12-12)

- Prefill attention reads the K/V cells of two adjacent prompt positions in one product
  (`pf_pair_union`, `pf_attn_pair`): cold prefill about 7 % faster (4,874 → 5,199–5,244 prompt tok/s on a
  19.5K prompt, 4,676 → 5,024–5,031 on a 128K prompt). Queries, cells and weights enter these products as
  single f16. `PF_ATTN_PAIR=0` restores the previous kernel.
- At `--ctx 262144`, decode past about 104K tokens of context reads the attention index once for all
  columns of a verify window: about 2 % faster at 250K (272 → 277 tok/s), the same output. Shorter
  sequences and smaller contexts are unchanged. `ATTN_SCORE_WIN=0` restores the previous kernel.

- At `--ctx 262144`, prefill past about 130K tokens reads the K/V history it needs from host memory once
  per chunk and layer instead of once per pair of prompt positions: a cold 250K prompt 28–30 % faster
  (3,524–3,566 → 4,526–4,607 tok/s, first token after 54–55 s instead of 70–71 s), the same output.
  `PF_STAGE=0` restores the previous path.
- At `--ctx 262144`, decode between about 104K and 131K tokens of context is 1–2 % faster (a simpler top-k
  that selects the same blocks there), the same output. `TOPK_ONE=0` restores the previous form.
- A conversation keeps state checkpoints at the end of the last two prompts and of the system message: a
  resent or rewritten last turn starts at once (one token to decode instead of 1.7–3.6K, at 245K 42 ms
  instead of 1.2 s to the first token), and edits further back re-read fewer tokens.
- The draft index over the conversation is kept between requests: a resent turn at 250K tokens starts
  after about 10 ms instead of 40.
- The engine stops using the card for good, with an error, at the first page fault or lost device instead
  of submitting more work (which had reset the card once in testing).
- The checkpoint at the end of a conversation's system part is taken only when that part is at least
  1,024 tokens long, and where it really ends (behind the client's system message, not only behind the
  tool list). A chat without tools no longer starts with a chunk of the template's 13-token system block:
  its first request gets the first token about 45 ms sooner (184 → 139 ms for a 466-token prompt). A new
  conversation on the same system prompt and tools re-reads 3 tokens of it instead of up to 3,300 (first
  token after 0.34 s instead of 0.60 s). `CKPT_HEADER_MIN=0` restores the previous rule.
- An append of 26 to 38 new tokens to a conversation goes through a prefill chunk instead of single
  windows: first token after 51–58 ms instead of 62–94 ms. `PF_CHUNK_MIN=40` restores the previous limit.
- `--preload` loads the model into VRAM when the server starts instead of with the first chat request,
  which then does not wait for the load (about 1.6 s). Off by default: the card is taken from the start.
- `timings.prefix_n`: the prompt tokens a request shares with a conversation the engine still holds;
  `prefix_n − cache_n` of them were read again.

- Sessions (an outside audit, five findings):
  - a request that shares only the beginning of a parked conversation (a sub-agent on the same system
    prompt, an edited history) no longer discards the rest of that conversation: going back to it
    decodes nothing again (11.6K tokens: 17 ms instead of about 2.5 s);
  - a request cancelled while an image is being decoded keeps what was decoded, and a new image in the
    next request no longer drops the conversation the decoder holds;
  - an image prompt that ends within a few dozen tokens of the context size no longer stops the engine
    after a prefix hit;
  - when host memory is too short to park a conversation, the conversations already parked stay;
  - a request that is refused (too long, a bad parameter) no longer empties the tokenizer's cache of
    the conversation before it.
- `timings` reports `parked`, `unparked` and `swap_ms`, and where the prompt started and what keeping the
  conversations cost: `resume` (`live`, `checkpoint`, `parked` or `reset`), `ckpt_n` / `ckpt_ms`,
  `flip_n` / `flip_ms` / `tier_ms` (the 262144 cache's ring ↔ host bookkeeping), `pre_ms` (`resume`,
  `shortlist`, `suffix_join`: host time before the prompt's GPU work) and `slot_promotions` (262144 only).
- `tools/agent-replay.py`: an agent session with scripted turns (Qwen Code's request shape, tool results of a
  real session's sizes) against the endpoint, from 8K to 250K tokens; `--dry` checks on the host that each
  request extends the one before.
- `PF_TRACE=1` (server, tests, examples): one line on stderr per prefill chunk, prompt checkpoint and change
  of the 262144 cache's kernel form, with the time split into GPU wait and host parts and stamps that match
  `journalctl -k -o short-monotonic`. Off by default; nothing else changes.
- DFlash2 (the external block drafter, Unsloth's GGUF files of 2026-12-09) was measured again and is not
  used: on this engine's output it confirms 1.1–2.0 of its 7 proposals per round at temperature 1, and no
  way of mixing it with the built-in MTP drafts comes out ahead (`bench/DFLASH2-FINDINGS.md`). The engine
  and the server do not read a drafter file; serving is unchanged. New for whoever wants to repeat the
  measurement: a CPU reference of the drafter with a parity test against llama.cpp
  (`cargo test -p reference --release --test dflash`), `examples/dflash_taps`, `examples/dflash_replay`
  and `tools/dflash-project.py`.
- Server: Anthropic's `/v1/messages` (with `count_tokens`), which Claude Code speaks, `/slots`, and
  `thinking_budget_tokens` to cap the reasoning (public PR #4, @FoxesRCool1).
- Server: `reasoning_effort` is also read inside `chat_template_kwargs` (llama-server's form; it was
  ignored there), and a non-streaming answer to `response_format` `json_object` / `json_schema` is cut
  down to the JSON itself, without a code fence or text after it. `--alias NAME` sets the model name in
  responses; `--temp`, `--top-p`, `--top-k`, `--presence-penalty` set sampling defaults for requests that
  leave the field out (public PR #5, @FoxesRCool1).
- Server: `--reasoning-budget N` gives a request without `thinking_budget_tokens` a thinking budget of N
  tokens, at most three quarters of its `max_tokens`; `--no-tools-note` adds a system message that says
  there are no tools to a request with neither tools nor a system message. Both off by default (public
  PR #6, @FoxesRCool1).
- Server: a streamed answer to `response_format` `json_object` / `json_schema` is cut down to the JSON
  too: the opening code fence and anything after the value are not sent (public PR #7, @FoxesRCool1).

## 0.1.0 (2026-12-10)

The first version meant to be installed by others (section U of `TODO.md`, after issue #1).

- The benchmark runs from a clone: the prompt files of the protocol are in `bench/workloads/`.
  `bench-endpoint --no-warmup` no longer reads the warm-up prompt, the runner defaults to the server's
  port 8090 and has `--help`.
- The model is found in `./models/`, `~/.local/share/mad-engine/` or `~/Downloads/`, or named with
  `--model FILE` / `MAD_ENGINE_MODEL`. No path of the development machine is left in the server, the
  tools or the tests.
- `mad-engine server --help` and `--version`; an unknown option is refused instead of ignored.
- `--device INDEX|NAME` and `--list-devices`; missing Vulkan extensions are named in the error.
- A model file of another quantisation is refused when it is opened; `mad-engine info` and `/v1/models`
  say which revision of the MTP block a file carries.
- `--ctx 16384` and `--ctx 32768` (not measured yet).
- `cargo test --workspace` passes without the model files.
- `LICENSE` and `THIRD-PARTY-NOTICES.md`.
