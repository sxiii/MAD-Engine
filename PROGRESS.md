# PROGRESS — 2026-12-21 session: twenty-fourth web pass + WD2 chat half shipped

This session ran the twenty-fourth web pass against the records, priced what the window added, and
shipped the chat half of WD2 — the one open box that is safe to close without the card. The engine
never ran with a model in this session; the card was not touched at all (the serving route stayed up).

## What shipped

- **WD2 chat half** (the code change of this session, safe by construction): the `--web` listener
  now serves `/api/v1/chat/completions` beside `/api/stats` and the page.
  - `crates/server/src/web.rs`: `router(state, api)` takes the API's `Arc<App>` (or `None`); the
    chat route takes its admission permit the way `crate::api`'s middleware does and calls the
    API's own chat handler — same engine worker, same queue size (`MAX_PENDING`), same body limit,
    one extra route on the dashboard's port, no second origin for the page.
  - `crates/server/src/web/chat.rs` (new, split out for the file-length lint): the handler and its
    unit test — without an engine the route answers 404 and never reaches the GPU.
  - `crates/server/src/api.rs` / `api/chat.rs` / `startup.rs` / `main.rs`: visibility and plumbing
    only (`pub(crate)` on `chat`, `mod chat`, `MAX_PENDING`; `start_interruptible` returns the app
    beside the router). `api.rs` stays at its 492-line baseline — no code was added to it.
  - `crates/server/src/web/dashboard.html`: Stats/Chat tabs; the chat view streams the SSE answer
    with tok/s + first-token time per answer, Enter/Shift+Enter, Stop (AbortController), Clear,
    temperature and max-tokens fields, history kept client-side and replayed on every send.
  - **Working-directory picker stays open** — it is the harness surface, not the server's.
- **Twenty-fourth web pass** (`docs/IDEAS.md`, items 141–144): window ≈01:30→02:30 UTC 12-21.
  #35350 (draft-simple's full recurrent-state checkpoint per verify cycle — 4–9× slower than no
  draft under RPC tensor-split; external pricing of the bounded-state line R3's per-branch GDN
  commit must keep), #35316 (SoloSpec LoRA self-drafter, +60 % on Muse Glimmer — n/a under the
  built-in MTP block), the in-window batch (#35158 knapsack TP replication, #18688 Fuzzy SD
  closed out against the exactness rule, #29676 PTQ1_0, #32588, #35351), and the DDG pricing
  (Junie expert-cache post and the llm-bench.io aggregate — residency family, ecosystem band).
  Nulls as usual: Strata and stew675 quiet in-window, no `qwen4exp` push, arXiv empty × 2.
  **Net effect: no new shippable lever — the plan stands unchanged (R3 tree → S5(c)).**
- `docs/TODO.md`: the WD2 box carries the chat-half note and the live-verification caveat; left
  unchecked because the picker remains.

## Gates

`./check.sh --quick` green before this commit: file-length + lint-mods + lint-server-flags +
`cargo fmt --check` + `cargo clippy --workspace --all-targets -D warnings` + quick tests, with
`web::chat::tests::chat_without_engine_is_404` passing.

## Not done / next

- **WD2 live verification**: the running route (restarted 2026-12-21 03:03, `--ctx 307200`, no
  `--web`) does not serve the dashboard. On the next route start with `--web`, check the Chat tab
  and a streamed answer against `:18091/api/v1/chat/completions`. Do not restart the serving route
  for this alone unless the user wants the dashboard back.
- The 600 plan is unchanged: R3 tree gates (with #35350's bounded-state lesson) → S5(c); I2 parked
  pending its A/B; item 96's QSA short-prefix bypass ahead of R3 only if S5(c) shows the
  short-context indexer share.
- QM5 devcoredump capture still needs the user's sudo saver on the next hang.
- Untracked local artifacts left as they were: `heat.json` (modified by an earlier profiling run)
  and the `bench/results/card-cycle-20261221-*` directories — not part of this session's work.
## Addendum 2026-12-21 03:45 — second session of the day: G5 closed, the prefill observation resolved

- **G5 closed (host only)**: the README's quick start and the agent-install checklist now lead with
  `mad-engine` — bare it opens the TUI and reuses or starts the local engine on 127.0.0.1:8090
  (the launcher validates a listener before spawning, a running route is never doubled), headless is
  `mad-engine server` (the companion exec, same options). G1–G3 are [x], G4 void — the box's own
  condition. Benchmark/tools sections keep the direct server binary: a frozen protocol wants the
  binary, not the route.
- **The prefill observation of 03:24 is resolved — no regression, a fresh-route transient.** The
  03:38 smoke on the same route after ~15 min of serving (the user's own testing): prefill medians
  copy 5132.8 / long 5113.5 / reason 3645.2 tok/s and copy TTFT 263.1 ms — back at the 03:17
  baseline (5165 / 5152 / 3650, TTFT 266) instead of the fresh-route 4823–4844 / 3421–3530. The
  4–6 % dip was the cold host-file-cache / PLE-warm state right after the restart (the same effect
  `tools/bench-prefill.sh` warms for before measuring), not today's commits and not the `--hud` tty.
  Decode unchanged in the same smoke (copy 311.2 / long 332.6 / reason 307.7, trunk_wait
  6896 / 7239 / 6895 µs). `bench/results/smoke-20261221-0338/`.
- **WD2 verified live** (the parallel session's commit 4f31a05 left it "not verified live — the
  running route has no --web"): the 03:35 card cycle had already brought the route up on the 03:33
  WD2 build with `--web`; a real completion through `:18091/api/v1/chat/completions` answered
  (reasoning_content streamed, finish_reason length at max_tokens 16 — the route works).
- Vector sweep for the user's "ещё векторы" request: O2 and the GDN fusion set were already closed
  by measurement (2026-12-19), the MVR_DEDUP re-pair closed with no win (docs/PROGRESS.md step 2),
  and S5's mechanism space is exhausted per its own record — the genuinely open items are LW2–LW5
  (card), QM5 (needs the user's sudo) and R3 (project).

## Addendum 2026-12-21 04:00 — bulletproof route restart: card-cycle restore fix + watchdog

The 03:46 outage (cycle 20261221-034622): the captured route cmdline already ended `--hud --web`
(it came from a prior restore), card-cycle.sh appended another `--hud` unconditionally, args.rs
rejected it (`duplicate --hud`), the server never started, and the route stayed down until a manual
restart. Two changes make that class of outage self-healing:

- **tools/card-cycle.sh**: the restore appends `--hud` only when the captured cmdline lacks it
  (same case-check the temporary /tmp/mad-web-restore.sh used); the screen branch now logs the
  restore output to `$LOGDIR/restore.log` via `screen -L -Logfile`, so "see restore.log" always
  points at a real file (it pointed at a nonexistent one in the 03:46 incident).
- **tools/route-watchdog.sh** (new): a Goose-independent restart loop, run once per login as
  `screen -dmS mad-watchdog tools/route-watchdog.sh`. Every 10 s it checks :18090/v1/models; when
  the port is down it restarts the route from /tmp/mad-card-cycle/restore-cmdline + restore-env.
  It never fights a sanctioned cycle: it stays quiet while /tmp/mad-card-cycle/pending exists, never
  launches while a mad-engine-server process exists (may still be loading), waits for VRAM to free
  before launching, and cools down 60 s after a fast failure (<30 s uptime = bad args/OOM). Started
  live at 03:59 (idle while the route serves — no GPU touched); the pgrep guard was dry-tested
  against the live route with a fake port/state.

Verified: `sh -n` clean on both scripts, `screen -L -Logfile` confirmed to write the log file,
./check.sh --quick ALL OK. The watchdog is the net under card-cycle's restore; the cycle remains
the only sanctioned way to touch the card.

## Addendum 2026-12-21 04:12 — LW2 sizing half measured: all three long windows fit the card

The LW2 footprint run (cycle 20261221-040218, one child process per size after harness fix 99325f3):
307200 → 1.923 GiB per-sequence, 524288 → 1.919 GiB, 1048576 → 1.936 GiB — all at or below the
131072 level, margin met (0.25 GiB) at each, heap 0 free 1.93–1.95 GiB of 22.93–22.97 GiB budget,
GTT +0 MiB since start, BAR free 0.108 GiB, every load accepted beside the desktop. The first
attempt (0350) ran all three sizes in one footprint_one process and died OutOfBudget at 524288
(need 562184192, free 367190016) — amdgpu does not reclaim the freed arenas within a process,
which is exactly what the one-child-per-config pattern exists for.

Protocol smokes around the cycle: pre (04:01, route up ~9 min) long 333.7 / reason 307.0 /
prefill 5145.8 / 3547.7; post on the fresh route (04:03, ~1 min up) dipped 3–4%; repeat at
04:09 (route up 7.5 min) back at baseline — long 333.2 / reason 309.6 / prefill 5152.7 /
3637.7 — the 04:03 dip is the known cold-host-cache transient, same resolution as the 03:38
observation. LW2's remaining step: the ≈ 307K park (T5's path) without a refusal.

Also live-verified this session: the card-cycle restore dedup fix held (captured cmdline without
--hud got exactly one --hud appended; route served in ~20 s off the warm page cache) and the
route-watchdog stayed quiet through both cycles' pending windows (two cycles ran while it was up).

## Addendum 2026-12-21 04:25 — third session of the day: the twenty-fifth web pass (window ≈02:30→03:25 UTC)

This session ran the twenty-fifth web pass against the records. The engine never ran with a model;
the card was not touched (the serving route stayed up). No crate code changed — every candidate the
window produced is a records item, and the one cross-checkable lesson was checked against the code
and already satisfied.

## What the pass found (docs/IDEAS.md, items 145–149)

- **#33871 in-window turn (item 145)**: the Qwen4-35B-A3B illegal-memory-access thread now names
  its faulting kernel — the DFlash *drafter's* `FLASH_ATTN_EXT` on the CUDA MMA f16 path (head 128,
  4–8 query tokens), reproduced within minutes on a second card generation, gone with a kernel
  swap. Recorded as kernel-side design evidence for R3: the tree path's per-column kernel changes
  are the fragile surface, and the P2/P3 bit-gates stay the merge bar. No CUDA surface in MAD.
- **#35353 (item 146)**: the fix PR for #35347 (item 135's gradient-rows guard bug) — that family
  closes with an upstream test, the way item 132 closed #35330. MAD has no ggml backend-op surface.
- **The #34174 determinism thread (item 147)**: mapped-KV engines lose greedy reproducibility to
  top-k gather order; the ecosystem's fix class is "a stable tie-break in top-k". Cross-checked
  against `kernels/inc/attn_topk.glsl` this session: MAD's header carries exactly that rule (lower
  block index on ties, ascending output order) and the radix-select compaction takes ties by
  ascending index — the lesson is already shipped and pinned by `attn_xp_same_bits` /
  `attn_wide_same_bits`. Nothing to change.
- **arXiv 2612.17739, BudgetSpec (item 148)**: verification/drafting-cost reduction on SGLang
  DSpark (sparse drafting + graph-aware cost model), +6.07 % at concurrency 64 on A100/Qwen3-8B;
  the transferable piece is the +1.6–2.4 % sparse-over-dense-drafting split — external pricing of
  the draft-cost share R3/S5(c) measure on the card. Found via DDG; the arXiv API's `ti:` query was
  empty for it, so the API stays an unreliable net.
- **The batch and nulls (item 149)**: the Ascend GDN-prefill pair, the CUDA/ARM/Adreno/HGGC/CI/docs
  fragments swept; Strata, stew675, `qwen4exp`, IdioticRemi, sinference, arXiv × 2 and the HF daily
  papers all quiet in-window — every standing item stands.

## Why no code shipped this session

Each item is either a records close-out, a wrong-silicon/wrong-backend fragment, or a lesson MAD
already carries (item 147's tie rule). Nothing in the window has a MAD-side mechanism that could be
implemented without a card A/B against the XTX baseline (`bench/PROTOCOL.md`), and a web pass has
never been a licence to touch decode kernels unmeasured. The 600-tok/s plan is unchanged:
**R3 tree gates → S5(c)**, I2 parked pending its A/B, item 96's QSA short-prefix bypass ahead of R3
only if S5(c) shows the short-context indexer share.

## Gates

Docs-only change (`docs/IDEAS.md` + this file); `./check.sh --quick` run before the commit as the
standing pre-push gate. Untracked local artifacts left as they were: `heat.json` (modified by an
earlier profiling run) and the `bench/results/card-cycle-20261221-*` directories.

## Addendum 2026-12-21 05:22 — LW2 closed: the ≈ 304K sequence parks and comes back without a refusal

The park half of LW2 (T5's path) ran on the live ctx-307200 route at 05:19, no card cycle needed —
plain serving requests. Workload: bench/workloads/long304k.txt, 303,852 rendered tokens (the longest
prompt that fits 307200 with generation headroom; padded from long250k.txt with repetitions of its own
tail via `mad-engine render` counting, because ~/llama.cpp is gone and build-long128k.py's source-append
path cannot run — padding is fine here, the test measures park/unpark, not output quality).

Sequence of requests and what /api/stats reported per request:
- A, the 304K prompt: accepted, prompt_n=303,852, prefill 3830 tok/s (deep-context prefill, vs the
  ~5100 shallow baseline), 79.7 s, parked=True.
- B, the qwen-memory side request (8,405 tokens, another system prompt): answered in 2.0 s.
- C, the 304K prompt again: unparked=True with prefix_n=303,851 — the entire parked sequence was
  found again and reused, prompt_n=1, answered in 0.4 s.
requests_failed=0 and error=None throughout; finish=length is the 64-token cap, expected. GTT stayed
at the resident host-side baseline (≈ 12.4 GB, ±20 MB across idle samples — host-tier KV plus the
n-gram table), so no growth from the test. With the sizing half (all three windows at or below the
131072 level, GTT +0, loads accepted), LW2's bar is met and the box is [x].

Next on the recommended list: S5(c) — per-stage trunk_wait profile on long vs reason, the last
workload under 300.

## Addendum 2026-12-21 05:25 — watchdog autostart: survives logout without sudo

`tools/route-watchdog-up.sh` (new): idempotent starter for the watchdog screen session (exits 0
when `mad-watchdog` is already listed — tested against the live session). Installed as
`~/.config/autostart/mad-route-watchdog.desktop` (XFCE/XDG autostart, 5 s delay), so the watchdog
comes back at every login; the host-side .desktop file is not part of the repo. The remaining gap
is a reboot without login: `loginctl enable-linger <user>` (needs the user's password) would keep
user services — and with them a systemd unit — alive across reboots; until then the route comes
back at the first login after a reboot, automatically.

## Addendum 2026-12-21 05:27 — fourth web-pass session: twenty-sixth pass + the expert-bytes server-log consumer

A web survey for the 600 tok/s goal after the twenty-fifth pass's sources (window ≈03:25→04:25 UTC
12-21), plus the one host-only tool the survey left on the table. The engine never ran with a model;
the card was not touched (the serving route stayed up the whole session).

### What shipped

- **`tools/expert-bytes.py` now reads the serving server's `--expert-windows` log** — the session's
  only code change, safe by construction (host-only Python, reads a file, touches no engine code).
  The tool already fit the bytes-over-bandwidth model on the bench harness's `experts.*.per_window`
  dump; it now also auto-detects the per-window JSONL that `crates/server/src/rounds.rs::write_experts`
  writes for `--expert-windows FILE` (top-level `distinct` / `round_ms` / `cols` / `prompt_n`), so the
  fit that answers O2's pre-question ("is the round expert-byte-bound?") runs on a serving-length
  `--expert-windows` capture without a bench re-run. This is the `heat-report.py` pattern — the
  consumer a log never had — applied to O2's per-window log. Verified against synthetic ground truth
  on **both** formats: it recovers the fixed term and the 500 GB/s implied bandwidth exactly
  (r = 1.000), split by window width; `py_compile` clean; the existing bench path is unchanged.
- **Twenty-sixth web pass** (`docs/IDEAS.md`, items 150–155): window ≈03:25→04:25 UTC 12-21.
  #34598 (`qwen4exp -sm tensor` falls to ~10 t/s after #34164 — the Meta backend lacks
  `conv_2d_dw_direct`, PLE conv lands on the CPU; n/a, MAD is one card, no tensor-split, hand-written
  PLE conv), the in-window residency/ggml batch (#34961 Apple speculative-page double-count, #35356
  `--moe-cache-fit` mmproj OOM, #35357 `conv_2d_dw` stride bug, #34866/#34899/#35250 — residency
  family and wrong-ISA/ggml, swept), **EVICT** (EMNLP 2026 Findings: lossless adaptive tree
  truncation with an offline-profiled verification cost — the cost-model-side pricing of the
  R3/S5(c) family and the **seventh** statement of the unique-experts-per-window premise), the
  **Cohere** MoE-SD sweet-spot post (arithmetic intensity AI = T(k+S)/(N+S); the BS=1
  fixed-overhead-amortization finding prices MAD's batch-1 round shape), and the **Carnelian /
  Arcan** XTX kernel surfaces read in full (Carnelian's tuned-Strata band 301.9–351.4 tok/s on
  `IQ3_S` is level with MAD's measured 310–340 on `IQ4_XS`; Arcan's hybrid Scalar(`cnt≤4`) + WMMA
  (`cnt≥5`) verify — MAD's 1–4-column window is entirely in the scalar range). Nulls as usual:
  Strata / stew675 / `qwen4exp` / IdioticRemi / sinference all quiet in-window. This pass did **not**
  run the arXiv API or HF papers (item 148's note stands — DDG plus the direct pages was the net).
  **Net effect: no new shippable engine lever — the plan stands unchanged (R3 tree → S5(c)).**

### Gates

The change is a host-only Python tool plus docs — no crate code, so the Rust build is untouched
(`cargo check --workspace` green, as before). The tool was exercised on synthetic server- and
bench-format files before the commit (both fits exact). `./check.sh --quick` was not re-run because
nothing in the workspace changed; the engine binary is byte-identical to the last committed build.

### Not done / next

- The 600 plan is unchanged: **R3 tree gates → S5(c)** (the per-stage `trunk_wait` profile on long
  vs reason — the last workload under 300); I2 parked pending its A/B; item 96's QSA short-prefix
  bypass ahead of R3 only if S5(c) shows the short-context indexer share. The extended
  `expert-bytes.py` is ready to consume an O2/R3 serving-length `--expert-windows` capture the next
  time the card is cycled for a measurement run.
- Untracked local artifacts left exactly as they were: `heat.json` (modified by an earlier profiling
  run) and the `bench/results/card-cycle-20261221-*` / `smoke-*` / `LW2-*` / `RK1-*` directories —
  none of it is part of this session's work, and none of it is staged.

## Addendum 2026-12-21 05:40 — S5 bar measured on the current build: long resolved (318.8), copy straddles 300

The faster of the two remaining items turned out to be a measurement, not the (c) profile: the box
already carries a (c) profile run (2026-12-11, `bench/results/S5-20261211-041106/`) whose verdict is
that the ~6.5 ms round is fixed per-round work and attention's depth growth (~250 µs) is too small to
recover the old 284.6 → 300 gap — the mechanism space ((a) static + causal sweep, (b) draft quality,
(c) per-stage profile) is exhausted. What was missing is a fresh bar measurement on the current build:
two five-seed B7-sampling runs (05:30/05:31, bench-endpoint against the live ctx-307200 serving route,
512 tokens, temp 1.0, cache_prompt false) agree within 0.3 tok/s:

| workload | median run 1 / run 2 | min | max |
| --- | --- | --- | --- |
| long | 318.8 / 318.5 | 305.5 / 305.3 | 338.7 / 338.6 |
| reason | 310.6 / 310.6 | 275.0 / 274.6 | 323.8 / 323.7 |
| copy | 298.0 / 297.9 | 281.6 / 282.6 | 314.1 / 314.1 |

`long` — the box's target — is resolved (+12% over the 284.6 verdict; every seed ≥ 305 in both runs),
reason clears, copy is the only clause missed (−2.0/−2.1, while three-seed smokes the same day showed
311.2–313.4 — it straddles 300). The S5 box stays open on the copy clause alone; the TODO record says
there is nothing new to build for it (the sweeps exhaust the mechanisms) and the only open path is a
run whose five copy seeds land ≥ 300. No engine code changed, no card cycle, no q91b gate needed.

## Addendum 2026-12-21 06:16 — QM5's second hang instance, the saver is live, LW3 retries under it

The LW3 upward profiling run (cycle 055934) profiled depth 307200 on the main Qwen4 model — both
widths (2 col: 8403 µs/round wall, window 7671; 3 col: 9767/8722) — then died in the prefill toward
524288: `ring comp_1.3.1 timeout` (seq 100049/100050), ring reset succeeded, "device wedged, but no
recovery needed", VK_ERROR_DEVICE_LOST. Same load-bound class as QM5's 01:08 bisect verdict (the
hang follows ~100–500 s of sustained near-max load, not depth; this one is the main model, so the
class is not q35-only; it died later than the bisect's 100–140 s, so the threshold has spread).
Card and route recovered by themselves; the cycle's restore served in ~20 s; no VRAM loss; desktop
survived. The kernel created a devcoredump but the manual sudo capture missed it by about a minute
(the 4th dump lost this way). The user installed `devcoredump-saver.service` (enabled, active
06:14:35, output `bench/results/devcoredump/`); the unit's paths were corrected in-repo first
(`/home/user/AMD-Engine` → the real repo, owner `sn:sn`). Consequence for the LW section: a 1M
prefill is ~700 s of sustained load — inside the hang class — so the LW3 retry (depths
307200/524288/1047424 at ctx 1048576, upward + ablation) is a dangerous run by the QM5 rule: it
starts with the perf smoke, runs under the saver, and any hang now captures itself. The 1047424
tail depth is the fix for the earlier `chunk beyond the context` panic: the prefill rounds its last
chunk up to a multiple of 64, so a depth equal to ctx overshoots by up to 63 tokens.

---

# Addendum 2026-12-21 (late): AR0 + AR1 — AREX-2 (`qwen35` dense) port started

Handoff for the next session (user request 2026-12-21: run BAAI/AREX-2 at 100–200 tok/s;
spec `research/14-arex2-spec.md`, boxes AR0–AR4 in `docs/TODO.md`).

- **Done and committed** (master, unpushed): `4b3c372` AR0 — `Arch::Qwen35Dense` parses
  `qwen35`; `mad-engine info` reads both local files. `65f930d` AR1 — CPU reference
  (`reference::qwen35dense`) with llama.cpp parity passed first run: abc KL 1.70e-3, cjk
  KL 1.83e-3 (gate 2.5e-2), top-1 agrees; `./check.sh` ALL OK.
- **Local files**: `~/ai-models/arex2/` — bartowski IQ4_XS target (15.24 GB, env
  `MAD_ENGINE_AREX2`), tieubaoca teacher MTP sidecar (2.17 GB, trained on AREX-2), plus a
  dropped `pi-3epoch-shared` sidecar (no embd/head, cannot load as `--model-draft`).
- **Measured baseline** (llama.cpp Vulkan via `tools/arex2-baseline.sh`,
  `bench/results/card-cycle-20261221-074102/`): plain 21.7–22.4 tok/s (34 % of bandwidth —
  overhead-bound, the engine's room); teacher MTP n-max 2 at acceptance 0.56–0.90, mean len
  2.1–2.8. In-engine budget: ~30 tok/s plain, ~75–105 tok/s with depth-2 MTP (AR3); 200 is
  below the dense bandwidth floor and stays off the table.
- **Next: AR2** (GPU decode + prefill). Integration points: the qwen35moe path's ~15 engine
  files (`weights.rs` `DeviceWeights`, `q35.rs`, `gdn.rs`, `dense.rs`, `decode/record35.rs`,
  `decode/prefill/run35.rs`, `attn35` branches). Known risks: GDN kernel grid baked (4,32) for
  rank-32 vs AREX-2's rank-48 / inner-6144; dense FFN 17408×5120 matvec; card runs only through
  `tools/card-cycle.sh`. Tooling ready: `tools/q35-test.sh {host,card,bisect,regress}` pattern,
  parity tool `tools/tensor-dump/tensor-dump-rdna3`, reference `Q35DReference` for bisection.
- **Card hygiene this session**: three `arex2-baseline.sh` cycles ran clean; the route
  (`mad-engine-server`, ctx 307200, spec 2) was restored after each. Disk: ~31 GB free after
  the cargo-target cleanup (19 GB freed from `MAD-Engine/target/debug`, `MAD-MiniCPM`,
  `MAD-Orchestra`, `Crimson` targets).

---

# Addendum 2026-12-21 (noon): AR2 decode — GPU gates green for AREX-2

Commits `19d1334` (the q35d decode path) + `4e59dd3` (the gate fixes), master unpushed.

- **The all-NaN bug**: `GdnKernels::record` projected the GDN z gate with `qkvz_ty` — Q6_K
  (`attn_qkv`) — although `attn_gate.weight` is Q8_0. The Q6_K decoder over Q8_0 bytes decoded
  garbage f16 scales: ±1e9 logits, 61 % NaN rows in the gate, all-NaN trunk. Fix: `GdnW::z_ty`
  from the tensor itself (`q35.rs`, both paths). Bisected with three new isolated card tests:
  `arex2_embed` (embed+norm+head finite), `arex2_gdn` (layer-0 step per region + device-vs-file
  weight integrity), `arex2_mv` (synthetic Q8_0 K5120×6144 skeleton — named the upload innocent).
- **Card results** (XTX, all through `tools/card-cycle.sh`): `arex2_bisect` prefixes
  DEC_LAYERS 1…64 agree with `Q35DReference::logits_upto` on argmax, KL ≤ 6.1e-4 (5.9e-5 at 64);
  `arex2_e2e` greedy fact 32/32, ru 31/32 (one near-tie, margin 0.06), **46 tok/s** — 2× the
  llama.cpp baseline. Free-running KL drifts monotonically (2.7e-2 → 6.8e-2 at step 29 on ru):
  rounding compounding in the GDN state and f16 KV; the e2e asserts the greedy agreement (QM3
  precedent) plus drift gates (KL 0.25, rel-L2 0.15). The strict one-step 2.5e-2 parity lives in
  AR1 + the bisect prefixes. qwen4exp regress green (69 suites), `./check.sh` ALL OK.
- **Also fixed**: `embed_iq4_xs` nibble mapping (was permuting rows), `DEC_LAYERS=0` now a real
  0-layer prefix (`dec_layers` honoured an explicit 0; the loop starts at 1).
- **Next: AR2 prefill** (`Prefill35d`): sizing for d 5120 / 64 layers, `pf_gdn35d`/`pf_attn35d`/
  `pf_ffn`, the `run.rs` q35d dispatch; `W_BYTES` must grow for the 17408-row IQ4_XS gate/up
  (~50 MB per matrix). AR3 (MTP sidecar) and AR4 (PROTOCOL sweep) follow.

---

# Addendum 2026-12-21 11:25 — the twenty-seventh web pass: the depth question closes from upstream, one drafter lead opens, the 600 target is priced

The user asked for the repository's state, a web search for what could push Qwen4-35B-A3B toward
600 tok/s on this engine, the ideas written down, the safe ones implemented, and the work committed.
The window is ≈04:25→10:25 UTC 12-21. **This pass changed no crate code, ran no engine with a model
and touched no card** — the serving route stayed up (93 % VRAM at the start and at the end of the
pass) and no `tools/card-cycle.sh` cycle was needed: nothing in the window is a lever that can be
measured without one, and the one code change is a host-only Python tool. (The card *was* cycled by
the concurrent AR2 session described at the end of this addendum — not by this pass.)

## What shipped

- **`tools/draft-table.py --verify-cost MS,MS,…`** (the session's only code change, host-only). The
  depth table's weak term was its fitted `verify = v0 + vc × width` — the tool's own docstring warns
  that the linear term underestimates deep windows (HybridSpec's +71 % from length 4 to 16 on a
  GDN+MoE hybrid). The new flag takes the **measured** per-width verify cost (the `window_ab` /
  `round_profile` widths, e.g. `5.70,6.85,7.70,9.40`), prints it in the header with the caveat that
  it is another run's curve, marks every row's cost as measured or fitted, falls back to the fit past
  the last width, warns on a non-monotone curve instead of failing, marks the predicted best depth and
  prints item 69's transfer rule with it. This is jukofyork's `BATCH_PP` cost-table selector from
  llama.cpp #27210 (IDEAS item 156) fed from MAD's own widths instead of a batched bench.
  Verified on `bench-local-rounds.jsonl` (1,236 MTP rounds, 30 % margin-censored): with the fit the
  best depth is 2 at 291.0 tok/s, with the measured curve it is 2 at 301.4 tok/s; the error paths
  (`--verify-cost x`, a non-monotone curve, `--verify-cost` under `MEASURED`) were exercised.
  `./check.sh --quick` green before the commit (file-length + fmt + clippy + quick tests).
- **`docs/IDEAS.md`, the twenty-seventh pass, items 156–163** — the window's findings, each checked
  against the records and, where it touches a kernel, against the tree.
- **`docs/TODO.md`, a note under DF8** — DF3's reopen condition ("new drafter weights … for this
  model") is met on paper by two published drafters; **no box opened**, the note says what the cheap
  first step is and leaves the decision to the user.

## What the window held

- **Item 156 — the adaptive-depth question closes from the upstream side.** llama.cpp #27210
  (`--spec-type draft-mtp-adaptive`, stew675) is a climb/drop-pressure state machine, and its author
  says on this exact model: *"I do not recommend using adaptive MTP with Qwen4-35B-A3B … works best
  with a fixed MTP with a maximum depth of just 2."* MAD measured the same conclusion on the card and
  closed I1 on 2026-12-16 (`--spec-adaptive` never fired, tokens bit-identical, +0.25 % noise), and
  serves `--spec 2 --margins 0.5,1`. The thread's other half — jukofyork's offline per-width cost
  table — is what `tools/draft-table.py` has been since the twelfth pass, now fed measured costs.
- **Item 158 — one real lead: Tencent's `Qwen4-35B-A3B-DSpine2-b8`** (0.6B, apache-2.0, HF, 12-18).
  Its card table puts native MTP at 2.50 mean accepted tokens per verification step and DSpine2 at
  4.02 (5.12 at 64–128K; code editing 4.82, tool calling 4.73) — and MAD's own native-MTP measurement
  (2.29–2.40 committed tokens per round) is within 4 % of that MTP column, so the table is calibrated
  against this engine. Priced with today's round costs (2.48 tokens in 7.79 ms = 318 tok/s on `long`,
  a DFlash2-class draft step +1.6 ms, MAD's 4-column window capping an 8-block prefix at ≈3.4):
  **362–425 tok/s, +14–33 %, not 600**. The counterweight is recorded too: MAD replayed the previous
  generation (DFlash2, claimed 3.07–3.22) on its own generated texts and measured 0.84–1.99 leading
  proposals confirmed of 7, and on the GPU it lost on all four workloads. The cheap first step is
  therefore DF3's instrument, not a build — a CPU reference replayed through `examples/dflash_taps` /
  `examples/dflash_replay`; and no DSpine2 GGUF exists yet (safetensors, MLX, NVFP4 only).
- **Item 162 — the answer to the 600 target.** 600 tok/s is 1.67 ms per token; MAD's round is 7.79 ms
  with 2.48 committed tokens, so 600 needs ≈4.7 committed tokens in the same round. The kernel theme
  is closed (`trunk_wait` ≈90 %, the K-series exhausted the mechanism space), R3's tree is worth
  +3.5 % committed tokens and depth 3 pays −6 % on `long`. Every ≥600 number for this model in the
  window is one of three shapes MAD does not have: a much faster card at batch 1 (ninfer's RTX 5090,
  1,288.6 tok/s at C = 1 with a K = 7 DFlash2), concurrency (Backboard's 114,662 tok/s aggregate), or
  expert caching on a small card (Junie's 167 tok/s on a 12 GB 4070 SUPER).
- **Items 159–161 — pricing and four closed classes.** RDNA-FAST (a new same-card-class RDNA3 engine,
  pushed in-window) answers this model at 90–94 tok/s against MAD's 310–340 and its own negative
  result — drafting a MoE cost the target 6 % because *the drafter's head competes for the same
  experts* — is the eighth statement of the unique-experts premise. Strata-rdna3 #46's four projects
  (Engine Tuning Kit, RDNA-FAST, rocWMMA, T0-GPU) are MAD's workflow already: `window_ab` interleaves
  configs in one process and `tools/shaderstats.sh` screens VGPRs/spills without the card, and
  `research/11` puts the host stall at 0.1–0.3 % of a round, so T0-GPU's dispatch edge has no share.
  Four llama.cpp bug classes were cross-checked against the tree as **already satisfied by
  construction**: the mapped/pinned-KV family (MAD is VRAM-resident), the f32 softmax normalizer
  (#35382 — MAD's sampler is an exact u64-key top-k with no vocab-wide normalizer), Vulkan
  infinities needing strict handling (#35044 — MAD's kernels carry none), and large-angle RoPE trig
  (#35234 — `kernels/inc/rope.glsl` reduces the angle in double and matches the reference bit for
  bit, which is why MAD's needles pass to 250K where an f32-trig Vulkan backend breaks past 103K).
  #33992's `kv_rows` and #33993's indexer tile price mechanisms MAD already ships (`attn_sparse`,
  `attn_score_win`).
- **Nulls:** Strata (12-20 23:42), stew675 (the Quark merge), IdioticRemi (docs-only), sinference
  (nothing past #62), rdna3-qwen4-opt (unchanged since 12-07), arXiv (empty), HF daily papers (no
  hit), three DDG sweeps (standing hits only).

## Not done / next

- The plan is unchanged: **R3 tree gates → S5(c)**, with item 96's QSA short-prefix bypass ahead of R3
  only if S5(c) shows the short-context indexer share. Both need the card.
- **The DSpine2 decision is the user's** (IDEAS item 158, the DF8 note): if the section reopens, the
  first step is the CPU replay of the drafter on recorded positions, then a GGUF conversion.
- **The 600 target has no lever on this card in the records or in this window** (item 162). The
  records' own stop rule applies: when optimisation stops moving the endpoint number, measure the next
  bottleneck rather than chase the number.
- **A concurrent session is working in this repository.** While this pass ran it committed the AREX-2
  decode gates (`4e59dd3`, `f366a1f` — the `GdnW::z_ty` fix, 46 tok/s, greedy 32/32 + 31/32) and is
  mid-flight on the AR2 prefill (`Prefill35d`: `crates/engine/src/decode/prefill{.rs,/gdn.rs,/args.rs}`,
  `kernels/pf_gdn_{conv,delta}35.comp`, `kernels/inc/{pf_gdn_delta35,gdn_gnorm}.glsl`, all uncommitted
  at 11:33). This session **staged and committed only its own four files** (`PROGRESS.md`,
  `docs/IDEAS.md`, `docs/TODO.md`, `tools/draft-table.py`); none of the AR2 files, the local
  `heat.json`, `tools/run-qwen4-online-300k.sh` or the `bench/results/card-cycle-*` artifacts were
  touched, staged or reverted. `./check.sh --quick` was run twice — green on the tree as found and
  green with this session's tool change.

---

# Addendum 2026-12-21 (evening): AR2 complete — chunked prefill for AREX-2

Commit `f86a621` (master, unpushed), on top of the decode gates (`4e59dd3`).

- **`prefill35d`**: q35 prompts now route to a dedicated chunked trunk (64-padded) instead of
  falling back to quiet decode steps. New engine files (`prefill/{args,layout35d,prod35d,gdn35d,
  attn35d,ffn35d,run35d,build35d}.rs`), new parameterized kernels (`pf_gdn_conv35`,
  `pf_gdn_delta35` — rank 48 / 48 value heads; `gdn_gnorm` gains the o/y column stride, old paths
  bit-identical). The 17408-row IQ4_XS gate/up decode in row chunks of the shared w35 scratch
  (~142.6 MB) behind per-product barriers — `W_BYTES` stays.
- **Two engine bugs caught by the card gates**: the conv stride (16384 fused, not 10240 — conv
  read the wrong tokens' projections) and a shared-scratch race (the row-split products serialise
  behind a barrier after each dec/mul pair; QM3 gives every product its own scratch). Also the
  40-layer snapshot buffer OOB (q35d writes 64 layers).
- **Gates** (XTX, `tools/arex2-test.sh prefill`): prefill-vs-steps 16/16 argmax, mean KL 3.6e-7,
  worst 4.4e-6 over chunks 64/256/512 (16 score positions, 512-token prompt); vs the CPU
  reference KL 3.6e-5; per-layer residual median 1.0e-4. 512-token prefill: 1.17 s (chunk 512) /
  2.84 s (8×64). Decode e2e unchanged (32/32, max KL 1.4e-2, 45 tok/s). `./check.sh` ALL OK.
- **Remaining on AR2**: the server (`crates/server/src/q35.rs`) matches only `qwen35moe` — the
  dense file does not go through the server yet. Then AR3 (MTP sidecar) and AR4 (PROTOCOL sweep).
