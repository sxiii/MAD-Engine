![MAD Engine](docs/img/mad-header.png)

<a id="menu"></a>

<table>
<tr>
<td><a href="#usage-modes--up">Usage modes</a></td>
<td><a href="#features--up">Features</a></td>
<td><a href="#tested-models--up">Tested models</a></td>
<td><a href="#harness--up">Harness</a></td>
<td><a href="#improvements-over-upstream--up">Improvements</a></td>
<td><a href="#tools-it-was-tried-with--up">Tools tried with</a></td>
</tr>
<tr>
<td><a href="#performance--up">Performance</a></td>
<td><a href="#test-platform-sxiii--up">Test platform</a></td>
<td><a href="#download--run-test-data--up">Test data</a></td>
<td><a href="#next-steps--up">Next steps</a></td>
<td><a href="#read-this-first--up">Read this first</a></td>
<td><a href="#get-the-engine--up">Get the engine</a></td>
</tr>
<tr>
<td><a href="#quick-start--up">Quick start</a></td>
<td><a href="#setup-in-detail--up">Setup in detail</a></td>
<td><a href="#benchmark--up">Benchmark</a></td>
<td><a href="#tests--up">Tests</a></td>
<td><a href="#where-things-are--up">Where things are</a></td>
<td><a href="#licence--up">Licence</a></td>
</tr>
</table>

# MAD Engine
![MAD Engine session](docs/img/screenshot.png)

So fast, that it as well might be MAD!... Tested on my desktop PC with Radeon 7900 XTX. Worked like a charm from the first try (no joke).

Peak **531 tok/s** decode (!), **270–370 tok/s** stable in tests and daily use (depending on the use-case, context window and settings), **332 tok/s** median on a 19,505-token prompt. Context windows up to 1M tokens tested: 300K and above run close to 300 tok/s, and the highest peaks I've seen were at 1M. Several Qwen4 models and their fork versions tried — see [Tested models](#tested-models--up).

[See the setup, cold timings and vision results](docs/benchmarks.md). Support for [other Radeon cards](docs/setup.md#smaller-rdna3-cards) is experimental.

## Usage modes [∧ up](#menu)

The engine runs in four modes over the same engine core — pick by how you watch it:

1. **Plain console** — `mad-engine server --no-hud` is the server headless with plain log output,
   for API clients. And `mad-engine` with no arguments opens the terminal TUI; it reuses a local
   engine on 127.0.0.1:8090 when one is running and starts one when none is, and nothing touches
   the GPU until the first request.
2. **HUD (default)** — `mad-engine server` on its own draws the server's control center in its own
   terminal (the HUD turns on by itself when both stdin and stdout are terminals): load progress,
   live tok/s, requests, VRAM / power / temperature telemetry and a 3×2 history grid with hotkeys
   `d` / `g` / `h` / `q` / `x`. The server's log goes to `/tmp/mad-engine-server-hud.log`, so the
   screen never scrolls.
3. **Web dashboard** — `--web` serves the stats dashboard, the same data as the HUD with charts, on
   a second port (the API port + 1 by default; `--web-port N` chooses it).
4. **Agent console** — `mad-engine agent chat` (or `agent run "task"`) is the coding harness from
   upstream in the terminal: isolated editing sessions with tool calls, diffs and resume, against
   the local engine or any OpenAI-compatible server. Flags in [Agentic coding](#setup-in-detail--up)
   below; it rides the same `mad-engine` CLI binary, not a separate one.

Any client that speaks OpenAI or Anthropic's API can talk to the server behind all of them.

![MAD Engine web dashboard](docs/img/mad-engine-web.png)

## Features [∧ up](#menu)

The six headline ones:

1. **Speed** — peak **531 tok/s** decode on an RX 7900 XTX, 270–370 tok/s stable; context windows
   up to 1M tokens tested.
2. **Three interfaces** — terminal TUI, live server HUD (`--hud`) and web dashboard (`--web`), all
   behind an OpenAI- and Anthropic-compatible HTTP API; plus the `mad-engine agent` coding harness
   as a fourth, agentic one.
3. **Speculative decoding** — the model's own MTP block, depth up to 3, adaptive depth
   (`--spec-adaptive`), suffix and in-tool-call drafts; every draft is verified, so the produced
   tokens never depend on the speed settings.
4. **LoRA** — `--lora FILE` applies a GGUF adapter on top of the model (attention, SSM output and
   FFN-down products, up to rank 32). No upstream equivalent.
5. **Vision, tools and reasoning** — image input via `--mmproj`, tool calls, `reasoning_effort` and
   thinking-budget control, JSON output mode.
6. **Long context and memory packing** — 300K–1M contexts with host-RAM K/V, needle retrieval
   verified to 250K tokens; batched prefill, resident multi-seat conversations (`--seqs`) and
   parked conversations.
7. **Agentic coding harness** — `mad-engine agent`, from upstream: isolated coding sessions with
   tool calls, file edits, checkpoints and resume, against the local engine (`http`/`native`) or
   any OpenAI-compatible server — the engine driving itself, most of this repo's commits included.

## Tested models [∧ up](#menu)

All three run on the RX 7900 XTX with the same engine settings; "fork" versions of Qwen4
(abliterated, heretic, etc.) work like the normal model — same quants, same speeds, no engine
changes. Context windows up to 1M tokens tested; 300K and above run close to 300 tok/s.

- [Qwen4-35B-A3B-UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) — the "normal" model (Unsloth)
- [Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS](https://huggingface.co/PersonneAdmin/Qwen4-35B-A3B-OBLITERATED-GGUF) — abliterated (PersonneAdmin)
- [Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-IQ4_XS](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF) — heretic (OS-Software)

Qwen4 is not the only family the engine carries. AREX-2 (BAAI's Qwen3.8-27B dense, architecture
`qwen35`) runs on the same card through the `q35` path with a teacher MTP sidecar
(`--mtp-sidecar FILE` — the dense file carries no draft block of its own), and `qwen35moe` files
are read as well. The MAD-FWSP steering table `LFO-58B-MAD` (the `--fwsp` sidecar over `--ngram`)
lives in this tree too. The engine refuses anything else by name at load: it knows
`qwen4exp`, `qwen35moe` and `qwen35`, and says so in the error.

The `qwen35` family the engine reads, in the same spirit as the trio above:

- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — the base family itself; anything on the
  `qwen35` architecture with the shape the engine pins loads like AREX-2 does
- [BAAI AREX-2](https://huggingface.co/BAAI/AREX-2) — the agentic research model on that base,
  running in-engine on the XTX (the `q35` path, teacher MTP sidecar for drafts)
- [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) — the MoE sibling of the family
  (`qwen35moe`), the engine's second model after Qwen4

## Harness [∧ up](#menu)

Most of the commits in this repo are made with this engine & qwen4 itself, while ideas for improvement came from original author, me, and also AI itself. This engine is based on [Crimson](https://github.com/Maggus407/Crimson) (then called AMD-XTX-Qwen4-Engine) — the upstream that started it all and the original motivation for this fork; its engine work is merged in as it lands. On top of it this repo adds its own name, the coding harness/TUI, and a long tail of extra features.

## Improvements over upstream [∧ up](#menu)

Compared to upstream [Crimson](https://github.com/Maggus407/Crimson), this fork keeps merging upstream's engine work and adds on top of it:

- **LoRA support** — `--lora FILE` applies a GGUF adapter (`adapter.type = "lora"`) on top of the model: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ssm_out` and both `ffn_down` products get the adapter's increment in decode, speculation, prefill and the MTP draft, up to rank 32. A PEFT adapter directory converts with `crates/oqe-conv`'s `lora-conv`. An adapter tensor the engine does not apply is a load error, never a silent skip. No upstream equivalent.
- **TUI / HUD** — `--hud` draws the server's control center in its own terminal: load progress, tokens per second, live requests, memory report, and a 3×2 history grid (GPU load, VRAM, card power, context fill, decode rate, junction temperature) on fixed scales with value grid lines and a time ruler (`--no-hud` for piped setups).
- **`--model-id NAME`** — report any model name in `/v1/models` and answers, handy for llama-swap style routing.
- **Developer CLI** — `mad-engine` inspects the model without a GPU: `quant-check`, `info`, `tokenize`, `render`.
- A long tail of engine tuning, benchmarks and tools (`bench/`, `tools/`) that upstream does not carry.

## Tools it was tried with [∧ up](#menu)
It works nicely pretty much with everything, but this is the list of what I tried so far:
* **Goose / Goose Desktop** — Recommended
* OpenCode (both CLI and GUI)
* Hermes Agent CLI
* Pi (Pi-Rust), and Orbit — its GUI
* Aider
* curl ;)

Some harnesses benefit from config file edit to set up correctly limits etc.

## Performance [∧ up](#menu)

Peak decode across all my tests: **531 tok/s** (RX 7900 XTX). During the benchmark runs (Copy
workload, speculation depth 2): **456 tok/s** median decode; stable **270–370 tok/s** in tests and
daily use depending on the use-case, context window and settings.
Full tables — per-workload spreads, draft acceptance, benchmark commands, llama.cpp comparison and
full-context (64K–256K) measurements — in [docs/benchmarks.md](docs/benchmarks.md).

## Test platform (sxiii) [∧ up](#menu)

| Component | Tested setup |
|---|---|
| Operating system | Garuda Linux |
| GPU | AMD Radeon RX 7900 XTX, 24 GB, RDNA 3 (`gfx1100`) |
| CPU | AMD Ryzen 7 5800X, 8 cores |
| System RAM | 64 GiB installed (2 × 32 GiB DDR4-3200; 128 GiB motherboard capacity) |
| Kernel | Linux 7.3.6-zen1-2-zen (`x86_64`) |
| Engine | Custom |
| Models | see [Tested models](#tested-models--up) |
| Long-prompt test | RFC 9110 prompt, 20,092 tokens |

<img width="1280" height="634" alt="image" src="https://github.com/user-attachments/assets/801551e5-b1af-44bf-b452-179df4f3d4b0" />

## Download & run test data [∧ up](#menu)
To download the test data, please follow this manual. Model & engine seems to work pretty good on large~ish prompt (80 KB). I've prepared it this way:
```sh
mkdir -p ~/ai-models/bench-prompts
cd ~/ai-models/bench-prompts

curl -L --fail --retry 3 \
  https://www.rfc-editor.org/rfc/rfc9110.txt \
  -o rfc9110-full.txt

# This takes first 80 KB, ending on newline
head -c 80000 rfc9110-full.txt | sed '$d' > rfc9110-18k.txt

wc -c -w rfc9110-18k.txt
```

To use this file in prompt, run the following:
```sh
cd ~/ai-models/bench-prompts

jq -n --rawfile doc rfc9110-18k.txt '{
  model: "Qwen4-35B-A3B-UD-IQ3_XXS",
  messages: [{
    role: "user",
    content: (
      "Analyze the following technical specification in detail. " +
      "Explain its architecture, major concepts, protocol rules, " +
      "important constraints, and relationships between sections. " +
      "Identify subtle technical details and provide a structured summary. " +
      "Do not omit important information.\n\n" +
      "DOCUMENT START\n\n" + $doc +
      "\n\nDOCUMENT END"
    )
  }],
  max_tokens: 1024,
  temperature: 0.7
}' | curl -sS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @- | jq '.usage, .timings'
```

## Next steps [∧ up](#menu)
* **Validate the upstream merge on the card** — the five performance commits from Crimson (adaptive
  solo decode, compact 16K prefill, 512K/1M expert memory, prefill batching, resident slots) owe an
  XTX baseline run through `tools/card-cycle.sh` per `bench/PROTOCOL.md` before we claim any speedup
* **AREX-2 (`qwen35`) close-out (QM5)** — the KL-vs-trace gate passes; the needle-at-262144 and B7
  gates are next, then the README's "one model file" line can become a multi-model one
* **Measurements at 307K / 524K / 1M depth (LW3/LW4)** — decode round-time and the marginal-prefill
  curve at the large contexts, deciding when the host-KV compression boxes become must-haves
* **Tree verification close-out (R3)** — `--spec-tree` is implemented; it needs acceptance and
  benchmark numbers on the card against chain verification before it leaves the default-off state
* **ResidualKV-style KV compression (RK)** — only if long-context VRAM pressure ever demands it;
  plan and feasibility analysis in `docs/TODO.md`, section RK

## Read this first [∧ up](#menu)

- **It can reset your GPU.** One test (`spec_equals_plain`) reset the card several times when run
  next to a desktop session. A reset closes your compositor and everything in it. Save your work
  before the first runs.
- **It needs a 24 GB card.** The weights alone take 19.2 GiB of VRAM and none of them can stay in
  host memory. Cards with 8, 16 or 20 GB are refused with the amount the engine would need.

<details>
<summary>More on what is and is not verified</summary>

- The RX 7900 XTX is the only card that has run it. Other RDNA3 cards with 24 GB or more (the
  Radeon Pro siblings) are opened and unverified; any other card only with `--device`, also
  unverified.
- Server, tools and tests no longer assume the development machine's paths; the scripts under
  `tools/` still do (see [Benchmark](#benchmark--up)).
- The raw benchmark logs are not in this repository; the numbers are quoted in `docs/TODO.md`.

</details>

## Get the engine [∧ up](#menu)

Every release ships packages for the major distribution families. The links point at the release
page rather than at individual files, so this table never needs editing when a version comes out —
the assets under the link always carry the newest one. The packages hold the server and the CLI;
the 32 GB model files are not in them and never will be (see *Get the model* below), and each one
names the Vulkan loader it `dlopen`s, because no package manager can see that.

<table>
  <tr>
    <td align="center" width="17%">
      <a href="https://github.com/sxiii/MAD-Engine/releases/latest">
        <img src="docs/img/ubuntu.svg" alt="Ubuntu" height="28">
        <img src="docs/img/debian.svg" alt="Debian" height="28">
        <img src="docs/img/linuxmint.svg" alt="Mint" height="28">
      </a>
    </td>
    <td align="center" width="17%">
      <a href="https://github.com/sxiii/MAD-Engine/releases/latest">
        <img src="docs/img/fedora.svg" alt="Fedora" height="28">
        <img src="docs/img/opensuse.svg" alt="openSUSE" height="28">
      </a>
    </td>
    <td align="center" width="17%">
      <a href="https://github.com/sxiii/MAD-Engine/releases/latest">
        <img src="docs/img/alpine.svg" alt="Alpine" height="28">
      </a>
    </td>
    <td align="center" width="17%">
      <a href="https://github.com/sxiii/MAD-Engine/releases/latest">
        <img src="docs/img/arch.svg" alt="Arch Linux" height="28">
      </a>
    </td>
    <td align="center" width="16%">
      <a href="https://github.com/sxiii/MAD-Engine/releases/latest">
        <img src="docs/img/appimage.svg" alt="AppImage" height="28">
      </a>
    </td>
    <td align="center" width="16%">
      <a href="https://github.com/sxiii/MAD-Engine/pkgs/container/mad-engine">
        <img src="docs/img/docker.svg" alt="Docker" height="28">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">Ubuntu / Debian / Mint</td>
    <td align="center">Fedora / openSUSE</td>
    <td align="center">Alpine</td>
    <td align="center">Arch and friends</td>
    <td align="center">Any distro</td>
    <td align="center">Docker / OCI</td>
  </tr>
  <tr>
    <td align="center"><code>.deb</code></td>
    <td align="center"><code>.rpm</code></td>
    <td align="center"><code>.apk</code></td>
    <td align="center"><code>.pkg.tar.zst</code></td>
    <td align="center"><code>.AppImage</code></td>
    <td align="center"><code>ghcr.io</code></td>
  </tr>
</table>

On Nix, `nix run github:sxiii/MAD-Engine` builds the engine from source (`flake.nix`); the plain
tarball and its `SHA256SUMS` are on the same release page. What each package contains, and how it
is built, is in [distribution/README.md](distribution/README.md).

### Where the engine looks [∧ up](#menu)

The server and CLI use the first matching **Part 1** file in this order and look for **Part 2** beside it.

1. `./models/` in the directory where you run the command
2. `models/` in the checkout used to build the binary
3. `$XDG_DATA_HOME/mad-engine/` (usually `~/.local/share/mad-engine/`)
4. `~/Downloads/`

For any other folder, or to choose between multiple copies, set `MAD_ENGINE_MODEL` to the **Part 1 file**
before running the quick start. Replace `/path/to` with your directory.

```sh
git clone https://github.com/sxiii/MAD-Engine.git
cd MAD-Engine
cargo build --release --locked -p server -p cli
cd target/release
```

## Quick start [∧ up](#menu)

You need a free RX 7900 XTX on Linux with Mesa RADV, Rust, `glslangValidator` 16.6 or newer, and the
two model shards (32 GB).

```sh
git clone https://github.com/sxiii/MAD-Engine.git
cd MAD-Engine
cargo build --release -p server -p cli

# Path of the first shard. Default: MAD_ENGINE_MODEL, else that file in ./models/,
# ~/.local/share/mad-engine/ or ~/Downloads/
export MAD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# No GPU needed: prints the model configuration if the files are found and are the right ones.
target/release/mad-engine info

# The default route: the TUI. It reuses the local engine on 127.0.0.1:8090 when one is
# running and starts one when none is; nothing touches the GPU until the first request.
target/release/mad-engine

# The same engine headless, for API clients (the curl below):
target/release/mad-engine server --port 8090 --ctx 131072

# ...or with a LoRA adapter on top (one adapter per server; see "Improvements over upstream")
target/release/mad-engine server --port 8090 --ctx 131072 --lora /path/to/adapter.gguf
```

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mad-engine",
  "messages": [{"role": "user", "content": "Write a haiku about VRAM."}],
  "max_tokens": 2000
}'
```

The model reasons before it answers: the reasoning comes in `reasoning_content` and counts against
`max_tokens`, so a small limit can end the reply before any `content` (`finish_reason: "length"`).
`"chat_template_kwargs": {"enable_thinking": false}` in the request skips the reasoning, and
`"reasoning_effort"` (`low`, `high`, `xhigh`), top level or inside `chat_template_kwargs`, sets how
much of it there is.

`"response_format": {"type": "json_object"}` (or `json_schema`) does not constrain the model, but the
answer is cut down to the JSON itself, streamed or not: no code fence, nothing after it.

Endpoints: `/v1/chat/completions` (streaming and tool calls), `/v1/models`, `/tokenize`,
`/apply-template`, `/metrics`, `/slots`, and Anthropic's `/v1/messages` (with `count_tokens`), which
Claude Code speaks. `thinking_budget_tokens` caps the reasoning, as in llama-server. `--reasoning-budget N` gives a
request without one a budget of N tokens, at most three quarters of its `max_tokens`, and `--no-tools-note`
tells a request that has neither tools nor a system message that it has none.
One request at a time. There is no authentication: keep it on
`127.0.0.1`.

## Setup in detail [∧ up](#menu)

<details>
<summary><b>What you need</b></summary>

| Item | Requirement |
| --- | --- |
| GPU | Radeon RX 7900 XTX (24 GB). About 21.7 GiB of VRAM must be free at 131072 context, so the desktop on the same card may hold at most roughly 2.4 GiB |
| OS / driver | Linux with Mesa RADV. Developed on Arch Linux, kernel 7.3, Mesa 26.3.1. The driver must offer `VK_KHR_cooperative_matrix` |
| Host RAM | Developed with 62 GiB. The engine keeps an 11.5 GB lookup table in RAM, and the 20.5 GB weight file sits in the page cache |
| Build tools | Rust 1.99.1 through `rustup` (pinned in `rust-toolchain.toml`), the Vulkan loader, and `glslangValidator` from glslang 16.6 or newer (package `glslang`). Ubuntu 24.04 ships 15.1, which fails on one kernel: take the release from <https://github.com/KhronosGroup/glslang/releases> |
| Model | Both shards of `Qwen4-35B-A3B-UD-IQ4_XS`, 32 GB together (see "Get the model") |

</details>

<details>
<summary><b>Get the model</b></summary>

The files are Unsloth's, from <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>. Put them into one
directory:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B-mmproj-BF16.gguf` (only for image input) | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

The engine looks for the first shard in `./models/`, `~/.local/share/mad-engine/` and `~/Downloads/`;
`--model FILE` or `MAD_ENGINE_MODEL=FILE` names any other place. The second shard is found beside
the first.

The first shard changed on 2026-12-07, when Qwen replaced the draft (MTP) block; the hash above is
the file since then. A download from before (`513d029c…`) runs too, with fewer accepted drafts and
so a lower decode speed; `mad-engine info` says which one a file is.

</details>

<details>
<summary><b>Before the first run</b> (free the card, pin the clocks, check the upload)</summary>

1. **Free the card.** Stop every other program that holds VRAM (other model servers, games). Check
   with `cat /sys/class/drm/card*/device/mem_info_vram_used`.
2. **Pin the GPU clocks** for full speed (as root; it returns to `auto` after a reboot). Find the
   7900 XTX's `cardN` first: on the development machine it is `card1`, and the scripts in `tools/`
   assume that.
   ```sh
   echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
   ```
3. **Check the upload**, once. This loads all weights and compares a hash of every tensor on the
   card with the file:
   ```sh
   cargo test --release -p engine --test load -- --ignored --nocapture
   ```
4. Optional: let the server lock its lookup table in RAM (`ulimit -l unlimited`, or
   `LimitMEMLOCK=infinity` in a systemd unit). Without it the server prints "n-gram table not
   locked" and still works. The table takes about 11 GB of RAM while the model is loaded.

   In a `systemctl --user` unit that line alone does nothing, because your user's own limit (often
   8 MB) caps it. Raise that too, then log in again:
   ```sh
   sudo mkdir -p /etc/systemd/system/user@$(id -u).service.d
   printf '[Service]\nLimitMEMLOCK=infinity\n' | sudo tee /etc/systemd/system/user@$(id -u).service.d/memlock.conf
   sudo systemctl daemon-reload
   ```

</details>

<details>
<summary><b>Server options</b></summary>

`mad-engine-server --help` lists every option; an option it does not know is refused. The ones
most often needed:

| Flag | Meaning |
| --- | --- |
| `--model FILE` | the first shard, if it is not in one of the places the engine looks in |
| `--ctx N` | context size (default 131072): `16384`–`262144`, plus the large single-seat sizes `307200`, `524288`, `1048576` (Q8, one seat) — above 262144 the K/V history grows in host RAM. `393216` and `786432` need `--experimental-context`; `786432` and `1048576` also need `--confirm-context N`. `16384` and `32768` start as well and leave more VRAM to the desktop; they have not been measured |
| `--seqs 1…5` | resident sequences sharing one context's card memory (default 1); `3`–`5` need `--experimental-seqs`. Either `--seqs 2` or `--ctx` over 262144, not both: the on-card K/V ring is split between the seats, and above 262144 there is no ring left to split — the server refuses the combination at startup |
| `--host ADDR`, `--port N` | where to listen (127.0.0.1, 8090) |
| `--device INDEX\|NAME`, `--list-devices` | which card to open, if the default (the RDNA3 card with the most VRAM) is not the right one |
| `--spec 0…3` | speculation depth with the model's own MTP block (default 2) |
| `--depth-long N` | prompts longer than N tokens run at depth 3 (default 0 = off). The 2026-12-19 same-build A/B measured +5.6 % / +4.0 % on the 80K/128K code workloads and −4.1 % on short patch replies, so only the long class is promoted; the produced tokens do not depend on the depth |
| `--spec-adaptive` | cap the draft depth per position by its measured acceptance, probing to recover; like every depth choice it cannot change the produced tokens, only the cost |
| `--spec-tree` | verify the drafts as a tree window `[id, d1, d1', d2]` instead of a chain: a rejected draft 1 can still convert into two tokens (off; needs `--spec 2`) |
| `--prefill-chunk N` | prompt tokens per prefill chunk (`PF_MAX_TOK` as an option; default 2048 on the XTX with f16 and enough VRAM) |
| `--preload` | load the model into VRAM at start instead of with the first chat request |
| `--hud \| --no-hud` | the control-center screen of the server's own terminal (auto when both stdin and stdout are a terminal, off in a piped route): live tok/s, the session's tokens, the card's telemetry, a 3×2 history grid with fixed scales and time rulers, hotkeys `d` / `g` / `h` / `q` / `x`. With the HUD up the server's log goes to `/tmp/mad-engine-server-hud.log`, so the screen never scrolls |
| `--stream-whole` | a streaming answer carries the whole decode in one burst at the end instead of a delta per few tokens: the client's wall time over the completion tokens is then the outside generation speed |
| `--idle-unload SECONDS` | free the card after this long without a request |
| `--fwsp off\|dry-run\|apply` | the MAD-FWSP control plane over a `*.plegg` sidecar (needs `--ngram FILE.plegg`): steering rows applied on top of the model, with `GET /fwsp/status` and `POST /fwsp/revert` |
| `--web`, `--web-port N` | the stats dashboard — the HUD's data with charts — on a second port (API port + 1 by default); see [Usage modes](#usage-modes--up) |
| `--alias NAME` | the model name in responses (default `mad-engine`), for clients that expect a particular one |
| `--temp`, `--top-p`, `--top-k`, `--presence-penalty` | sampling defaults for requests that leave the field out (otherwise the model card's values) |
| `PF_MAX_TOK=2048` (environment) | prompt tokens per prefill chunk (default 1024): faster on long prompts, needs more VRAM |
| `--mmproj FILE` | image input: `image_url` parts (data: URIs, base64) through the vision tower of FILE, 1024 tokens per image (`--image-min-tokens`, `--image-max-tokens`); its weights go on the card as far as more than `--vision-reserve` MiB (256) of VRAM stay free, the rest is streamed from host memory |

</details>

<details>
<summary><b>If it does not start</b></summary>

| Message | Meaning |
| --- | --- |
| `model not found (tried …)` | none of the listed paths holds the first shard: `--model FILE` |
| `not the Unsloth UD-IQ4_XS quantisation …` | another quant of the model; only UD-IQ4_XS runs |
| `architecture …, expected qwen4exp` / `unsupported model: …` | another model |
| `no RDNA3 Radeon card on the RADV driver … found …` | the card is not an RX 7000 on Mesa's RADV; the message lists what the Vulkan loader offers |
| `… has no VK_KHR_cooperative_matrix …` | the Mesa version is too old for the card |
| `cannot load: … need … GiB, only … GiB free` (HTTP 503 on the first request) | not enough free VRAM: close what holds it, or use a smaller `--ctx` |
| `glslangValidator not found` (while building) | install the `glslang` package |
| `shader compile failed: … extension not supported` (while building) | glslang is older than 16.6 |

</details>

<details>
<summary><b>Qwen Code</b></summary>

`tools/qwen-code/settings.json` is a provider entry for the `qwen` CLI. Its `baseUrl` points at
port 8080 (a llama-swap router on the development machine); change it to the port you started the
server on.

</details>

<details>
<summary><b>Agentic coding</b> (`mad-engine agent`)</summary>

The coding harness from upstream runs isolated editing sessions against the engine itself or any
OpenAI-compatible server: tool calls, file edits with diffs, session checkpoints and resume.

```sh
target/release/mad-engine agent run "fix the failing test"   # one session, applies edits
target/release/mad-engine agent chat                         # interactive, one message per line
target/release/mad-engine agent doctor                       # checks the worker before a session
target/release/mad-engine agent models list                  # the models a worker offers
```

The options most often touched (`mad-engine agent --help` lists every one):

| Flag | Meaning |
| --- | --- |
| `--backend http\|native\|replay`, `--port N` | where the sessions run: a server on `--port` (default 8090), the engine in-process, or a recorded replay |
| `--adapter engine\|messages` | the worker's protocol: this engine's, or an OpenAI `/v1/messages`-style one (`--render` for the template path) |
| `--workspace DIR`, `--session NAME` | the directory the session edits and its name; `status`, `diff`, `apply`, `check` and `resume` work on saved sessions |
| `--no-tools` | text answers only, no tool history |
| `--effort off\|low\|high\|xhigh`, `--rounds N`, `--per-call N` | reasoning effort and the session's budget |
| `--checkpoint`, `--checkpoint-min N` | save session checkpoints on the native backend (and skip tiny ones); `--checkpoint-read-only` restores only |
| `--spec N` | the native backend's draft depth, 0 disables MTP |
| `--repo-tools` | local paged search, byte-limited reads and artifact ranges inside the workspace |
| `--tool-routing off\|core\|all\|rules\|bm25\|blink\|hybrid\|adaptive\|shadow` | how tool results are ranked and cached (default off) |

`agent doctor` runs two synthetic generations against the selected worker first; `models calibrate`
probes six streamed requests on a dedicated local worker.

</details>

<details>
<summary><b>Let an AI agent set it up</b> (a prompt to paste)</summary>

Paste this into a coding agent (Claude Code, Qwen Code, …) started in an empty directory on the
machine with the card:

```text
Set up the MAD-Engine inference engine from
https://github.com/sxiii/MAD-Engine on this machine and get one chat completion out
of it. Work step by step and stop at the first step that fails; explain what failed instead of
working around it.

Rules:
- This engine needs an RDNA3 Radeon card with 24 GB (the RX 7900 XTX is the only one it has run
  on) with Mesa RADV on Linux. If this machine has no such card, stop and say so: a card with less
  VRAM cannot load the model.
- Never run sudo yourself. When a step needs root, show me the exact command and wait.
- Do not start any GPU workload while another program holds more than about 2.4 GiB of VRAM. Check
  /sys/class/drm/card*/device/mem_info_vram_used first and tell me what to close.
- The first GPU runs can reset the card and close my desktop session. Tell me to save my work
  before the first one, and wait for my go-ahead.
- Do not change power limits, clocks or voltages of the card, apart from the performance level in
  step 6. Do not modify system packages without asking.
- After any amdgpu reset or ring timeout in `journalctl -k`, stop. Do not repeat the run.

Steps:
1. Read README.md of the repository. Check the hardware and software: GPU model and its cardN
   under /sys/class/drm, kernel, Mesa version, that `vulkaninfo` lists VK_KHR_cooperative_matrix
   for the RADV device, free RAM, `glslangValidator`, `rustup`. Report what is missing and how to
   install it on this distribution.
2. Clone the repository and build: `cargo build --release -p server -p cli`.
3. Find the two model shards (Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf and
   -00002-of-00002.gguf; README section "Get the model"). If they are not on disk, ask me where I
   put them or whether to download them; do not download 32 GB without asking. Check their SHA-256
   against the README. Set MAD_ENGINE_MODEL to the first shard unless it is in one of the places
   the engine looks in.
4. Run `target/release/mad-engine info` (no GPU) and show me the output.
5. The scripts in tools/ assume the card is card1. If it is a different cardN here, tell me, and
   use the right path in every command you run.
6. Ask me to pin the clocks:
   echo high | sudo tee /sys/class/drm/<cardN>/device/power_dpm_force_performance_level
7. After my go-ahead, check the upload:
   `cargo test --release -p engine --test load -- --ignored --nocapture`
   It must end with "mismatches []".
8. Start `target/release/mad-engine server --port 8090 --ctx 131072` in the background, wait for
   it to listen, send one chat completion with curl, and show me the answer and the `timings`
   block (tokens per second). Check `journalctl -k` for amdgpu messages afterwards.
9. Summarise: versions found, load time, decode speed, anything that differed from the README.
```

</details>

## Benchmark [∧ up](#menu)

The requests of `bench/PROTOCOL.md` against a running server; the prompt files are in
`bench/workloads/`:

```sh
target/release/mad-engine-server --ctx 131072 &          # port 8090
cargo run --release -p benchrun --bin bench-endpoint -- --prompts copy,long,reason
```

<details>
<summary>What it does and what it writes</summary>

One warm-up request (`--no-warmup` skips it), then every prompt with seeds 1 to 5 and 512 generated
tokens each. It prints decode and prefill tokens per second per prompt and writes every request to
`bench/results/endpoint-STAMP.jsonl`, with the commit, the model files' hashes, driver versions and
the card's state in the first line. `--help` lists the options; `bench/workloads/README.md` describes
the prompts (`long80k`, `long128k`, `long250k` and replayed Qwen Code requests for deeper contexts).

The numbers at the top of this page were taken with the clocks pinned ("Before the first run",
step 2) and nothing else on the card.

`tools/bench-b7.sh` and the other scripts in `tools/` are the development machine's own runs: they
assume its `card1`, its services and a text console. Read them before running one.

</details>

## Tests [∧ up](#menu)

`./check.sh` runs three lints — file length (`tools/lint-lines.sh`), module reachability
(`tools/lint-mods.sh`: no source file that no `mod` declaration points at) and the server's options in
the shell scripts (`tools/lint-server-flags.py`) — then `cargo fmt --check`, clippy without warnings and
`cargo test --workspace --release`. The tests that run by default need no GPU; those that read the model
skip without it. CI runs the same lints and the same two cargo steps (`.github/workflows/ci.yml`).

<details>
<summary>GPU tests and llama.cpp parity tests</summary>

Everything that needs the card is `#[ignore]`d and run on purpose, one test at a time, on a free
card, e.g.

```sh
cargo test --release -p engine --test load -- --ignored --nocapture
```

Some parity tests compare against llama.cpp and skip unless a CPU build of it is found
(`MAD_ENGINE_LLAMA_REF`, see `crates/gguf/src/locate.rs`).

</details>

<details>
<summary><b>Long-context retrieval</b> (needle in a haystack, up to 250K tokens)</summary>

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
# against a running server; 24 cases at 16K / 64K / 125K (--suite full: the 67 cases above, about 30 min)
python3 -I tools/needle.py --url http://127.0.0.1:8090 --out gate.jsonl --suite gate
python3 -I tools/needle-report.py gate.jsonl
```

This is an occasional check, not part of `./check.sh`. Details: `docs/TODO.md` section NR and
`bench/PROTOCOL.md`.

</details>

## Where things are [∧ up](#menu)

The root carries only the files a visitor and the tooling need: this README, the
agent rules (`CLAUDE.md`, `AGENTS.md`), the release files (`CHANGELOG.md`,
`THIRD-PARTY-NOTICES.md`), the build manifests (cargo, flake, `check.sh`, `.github/`)
and the live session file (`PROGRESS.md`). Everything else is in
a folder — `docs/` (including `CONTRIBUTING.md` and the images in `docs/img/`),
`tools/` (every script, `runserver.sh` included), `research/`, `bench/`, `configs/`.

### Documentation map (all in `docs/`) [∧ up](#menu)

| File | What is in it | Cite it when… |
| --- | --- | --- |
| `docs/TODO.md` | the live plan: every box, every measurement, what to do next | reporting a number or a decision; "next task" = first unchecked box |
| `docs/TODO-history.md` | the frozen plan up to 2026-12-07: how each subsystem was built and what was dropped | touching an old subsystem (its "old N.N" boxes) |
| `docs/IDEAS.md` | candidate improvements, each with its arithmetic | proposing or evaluating a new lever |
| `docs/PROGRESS.md` | the latest working session: done, decided, not done | looking up what a session changed and why |
| `docs/Report.md` | the audit report | checking a claim against the audit |
| `docs/benchmarks.md` | every benchmark table: B7 speculative decoding, full context, llama.cpp comparison | quoting speeds (the README keeps only the headline) |
| `docs/setup.md` | hardware, clocks, model files and hashes | setting the engine up on a machine |
| `docs/server.md` | the server's options and behaviour in detail | a flag question |
| `docs/harness/` | the coding harness's design and release notes | working on `mad-engine agent` |

### Repository layout [∧ up](#menu)

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server (`mad-engine-server`) |
| `crates/agent` | the experimental coding harness (`mad-engine agent`) |
| `crates/cli` | the `mad-engine` CLI: `info`, `quant-check`, `tokenize`, `render`, `agent` |
| `crates/vision` | the vision tower's CPU half: patch embedding, frame pairs |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `crates/benchrun` | `bench-endpoint`, the benchmark runner |
| `crates/fwsp-core`, `oqe-conv`, `plegg`, `routing`, `decision`, `artifact`, `loopguard`, `stdio` | the workspace's support crates |
| `bench/` | the benchmark protocol and its prompt files |
| `tools/` | the development machine's scripts |
| `docs/` | the map above: plan, history, ideas, reports, benchmarks, setup, harness |
| `todo/` | private research queues (per-topic task files) |
| `research/` | specifications, prior art and audits |

When another document points at the plan, the measurements or an idea, it means
the file in `docs/` — the citations inside the old documents kept their wording;
the links were updated.

## Licence [∧ up](#menu)

MIT, see `LICENSE`. Parts are ported from llama.cpp (MIT), and four of the benchmark prompts contain its
source text; `THIRD-PARTY-NOTICES.md` lists them with its licence. The design also draws on Strata (MIT)
and hipfire (Apache-2.0), ideas only.
