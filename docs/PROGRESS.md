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

# PROGRESS — 2026-12-21 session: twenty-third web pass (the wide pass), no engine code changed

The user asked for a big run; the card is 96 % full (24.7 of 25.7 GiB used, ~1 GiB free, desktop
processes on it), so a GPU run stays out of the question and the big run went into the web survey:
the twenty-second pass's window (~00:25→01:30 UTC 12-21) re-swept over an **extended source set** —
the HF daily-papers API, the Strata upstream commit API, two new arXiv query pairs, a full read of
PolyStrata's `docs/models/qwen4.md`, and two extra DDG sweeps. Findings past the twenty-second
pass's items 132–136 are written to `docs/IDEAS.md` as the twenty-third pass (items 137–140); the
previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **Strata upstream in-window (0.2.36 / 0.1.88)** — the reference engine is mid-flight on
  NemoChonk/Ling (pp-pool prefill staging), not Qwen4; nothing transfers. Item 137.
- **#31495 (draft-mtp cuts HIP prefill ~80 %, Vulkan unaffected)** — evidence only; MAD's MTP is
  built, measured and Vulkan. Item 138.
- **The model-ecosystem documentation surface** — SGLang's BF16 state-dtype default corroborates
  item 134's KL-gated line; PolyStrata's expert tiering is the item-62 residency family as a
  shipped feature, and its `--draft-vocab 65536` acceptance collapse is a **second pricing of
  item 103's curation lesson**. Item 139.
- **Nulls and fragments** — HF papers (nothing relevant), two more empty arXiv queries, #33815 /
  #35143 / #35349 one-liners, stew675 pre-window from either repo. Item 140.

Nothing in the extended set was safe to write into the tree: no new shippable lever, the plan
stands unchanged (**R3 tree → S5(c)**), and no risky idea needed a new `patches/` file. No GPU
touched, the engine never ran with a model.

Build/gate note: this commit is docs-only. The working tree carries a concurrent session's
in-progress engine edits (`crates/engine/src/moe.rs`, `crates/model/src/load.rs`, `crates/model/src/lib.rs`
plus the WD1 web-dashboard files) — those were left untouched and stay out of this commit, as does
the uncommitted `heat.json` and the card-cycle result dirs.
# PROGRESS — 2026-12-21 session: twenty-second web pass, no engine code changed

A web survey for the 600 tok/s goal after the twenty-first pass's sources (~00:25 UTC 12-21):
the in-window llama.cpp issue and PR list, the stew675 release API and commit list (still r578,
last commit 12-20 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window
push), the sinference repo state (nothing past #62), two arXiv queries (both empty), four DDG
sweeps and one re-check of IdioticRemi/qwen-rdna3-exp. Findings are written to `docs/IDEAS.md`
as the twenty-second pass (items 132–136); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35346 (Vulkan graph-optimizer fix pinning ADD→RMS_NORM adjacency)** — the upstream fix for
  #35330, closing item 120's loop: the fusion-adjacency break was real enough to ship a fix for,
  and MAD's static command-buffer construction carries the same invariant by design. Item 132.
- **#35301 (MoE-cache warmup at load)** — the item-62 residency-triage family once more (fifth
  member); MAD is fully VRAM-resident, there is no expert cache to warm. Item 133.
- **#35344 (`-cts` recurrent-state quantization extended to Nemotron-H)** — state-cache
  quantization on another arch's ggml kernels; MAD's GDN state is hand-written and KL-gated.
  Item 134.
- **#35343 (CUDA `--moe-cache-fit` + `--mmproj` OOM) plus the in-window batch** (#35347 op guard,
  #35341 RISC-V, the 01:01–01:03 mass-update of ~20 old issues) — residency family, wrong ISAs,
  ggml/host layers; swept in one line. Item 135.
- **The pre-window sweep hits** (SpecMoE/SP-MoE offload-prefetch papers, the AGI Hunt batch-1
  HBM-bandwidth post, the ramgpt Gemma-4 fusion article) — ecosystem pricing of the residency
  rule, the bandwidth-bound ceiling and Vulkan fusion MAD already ships. Item 136.

The window's nulls: stew675 still r578, sinference nothing past #62, no `qwen4exp` repo push
in-window, arXiv empty for both queries, both RDNA3-targeted DDG sweeps returned nothing new, and
qwen-rdna3-exp's top commit is unchanged (docs-only, 12-20 14:45 UTC) — item 42 stands.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit. The tree's pre-existing uncommitted work (the WD1 web dashboard and the card-cycle
results) was left untouched and stays out of this commit, as does the uncommitted `heat.json`.
# PROGRESS — 2026-12-21 session: twenty-first web pass, no engine code changed

A web survey for the 600 tok/s goal after the twentieth pass's sources (~2026-12-20 22:30 UTC):
the in-window llama.cpp issue and PR list, the stew675 release API and commit list (still r578,
last commit 13:02 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push),
the sinference PR list (nothing past #62), two arXiv queries (both empty) and two DDG sweeps — the
second of which surfaced the pre-window items (#35145, #28777) and the ecosystem hits (Strata
#9006, tintero #37, rdna-boosts #440), closed out here. Findings are written to `docs/IDEAS.md`
as the twenty-first pass (items 126–131); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35145 (coopmat2 f32-acc large-tile VGPR spill → intermittent device-lost on NV drivers)** —
  the same failure class MAD's `tools/shaderstats.sh` static-ISA audit gates against
  (`VGPR_SPILLS = 0`); external pricing of a gate MAD already runs, on MAD's side of the
  device-class line (gfx1100/RADV, hand-written kernels). Item 126.
- **#33817 (Vulkan MoE cache above the device buffer-size limit)** — the item-62 residency-triage
  family once more; MAD is fully VRAM-resident (21,306 MiB load, 657 MiB spare) with a measured
  load-time buffer plan. Item 127.
- **#28777 (DFlash2 draft × `--split-mode tensor` assert)** — multi-GPU CUDA server speculation;
  MAD is one sequence on one card with its own in-process MTP draft. Item 128.
- **#35340 (Olmicro, GDN value heads 2× key heads)** — a second-arch generalisation; MAD ships
  exactly one model. Item 129.
- **Strata #9006 (stock-engine adapt settings +12–20 % decode at 125K–250K on XTX)** — Strata's
  PCIe expert-admission knobs, the residency family on the reference engine; MAD has no PCIe
  expert path at 131072, and the report's negatives echo MAD's K9/N3/B4 closures. Item 130.
- **The in-window batch plus the pre-window sweep hits** (tintero #37 grouped-verify pricing,
  rdna-boosts #440 slab interaction, #28843 generic-tile tuning) — swept in one line, item 131.

One re-check with no delta: IdioticRemi/qwen-rdna3-exp's 12-20 14:45 UTC push is docs-only
(Vulkan limits note); item 42 stands.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit. The tree's pre-existing uncommitted work (the WD1 web dashboard and the card-cycle
results) was left untouched and stays out of this commit, as does the uncommitted `heat.json`.
# PROGRESS — 2026-12-20 late-night session: twentieth web pass, no engine code changed

A web survey for the 600 tok/s goal after the nineteenth pass's sources (~2026-12-20 21:30 UTC):
the in-window llama.cpp issue and PR list, the stew675 release and commit APIs (still r578, last
commit 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push), the
sinference PR list (nothing past #62), two arXiv queries (both empty) and four DDG sweeps — the
last surfacing the Apple router-coactivation news, closed out here. Findings are written to
`docs/IDEAS.md` as the twentieth pass (items 120–125); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35330 (Vulkan graph optimizer breaks ADD→RMS_NORM fusion adjacency)** — MAD's graph is a
  fixed command-buffer set with no optimizer pass; the adjacency rule joins the bit-identity
  family. Item 120.
- **#35300 (coopmat1 FA small-GQA tile fold)** — the small-batch kernel-selection family of
  #27332/#35326; one-sequence hand-written decode has no folded GQA batch, and the author's own
  one-GPU caveat is item 31's shape-invariance line. Item 121.
- **#34174 (QSA KV mmap host tier)** — the item-62 residency family once more; MAD is
  VRAM-resident with no miss path. Noted beside item 96's QSA patch, which stays gated on S5(c).
  Item 122.
- **#33871 (CUDA `-fa` prefill crash on Qwen4-35B-A3B)** — external evidence on the model-class
  FA surface, CUDA-only, no MAD path. Item 123.
- **The in-window host/RPC/chat/CI batch plus CUDA/HIP PRs** — swept in one line, item 124.
- **Apple's router-coactivation news (+ 2610.34440 resurfacing)** — the sixth pricing of the
  R3/O2 unique-experts premise; training-side and out of reach on the protected file. Item 125.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit, the uncommitted `heat.json` stays out of the commit.

# PROGRESS — 2026-12-20 night session: nineteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the eighteenth pass's sources (~2026-12-20 20:25 UTC):
the in-window llama.cpp issue and PR list, the stew675 release and commit APIs (still r578, last
commit 12:57 UTC pre-window), the `qwen4exp` repo search by push date (no in-window push), the
sinference PR list (nothing past #62), two arXiv queries (both empty) and two DDG sweeps — the
latter surfacing #27332 and arXiv 2610.34440, closed out here. Findings are written to
`docs/IDEAS.md` as the nineteenth pass (items 114–119); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, evidence or ecosystem:

- **#35306 (Tier-2 host-RAM expert block cache)** — the item-62 residency-triage family once more;
  MAD is fully VRAM-resident, there is no miss path to cache. Item 114.
- **#35267 (E8G2, a 2.0625 bpw CPU-only 8D vector-quant type)** — no MAD path (IQ4_XS is the
  protected file, read through hand-written Vulkan kernels); joins the parked quantization
  evidence beside item 94's IQ4_NL-KV line, weight-side this time. Item 115.
- **The in-window host/ggml/chat batch** (#35270 mask-fill, #35312, #35329, #34285, the vocab and
  parser PRs, #35268, #34991, #30183) — llama.cpp host-side graph fill, ggml guards, chat/server
  layers and the Adreno GDN-fusion family MAD closed with three measured negatives. Swept in one
  line, item 116.
- **#27332 (density gate for the MUL_MAT_ID MMV cutoff, +36 % at B=9 on RADV)** — a batched-decode
  kernel-selection cliff; MAD decodes one sequence at a time with its own routed kernels, the B=9..64
  shape has no analog. The density-gate *form* is noted against item 31's shape-invariance rule.
  Item 117.
- **arXiv 2610.34440 (deduplicating MoE spec verify)** — the fifth independent statement of the
  unique-experts-per-window premise R3 and O2 gate on; evidence line only. Item 118.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model;
`cargo check --workspace` green (docs-only change), `./check.sh` not needed for a docs-only
commit, the uncommitted `heat.json` stays out of the commit.
# PROGRESS — 2026-12-20 night session: eighteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the seventeenth pass's sources (~2026-12-20 19:20 UTC):
in-window llama.cpp issue and PR updates, the `qwen4exp` repo search by push date (one push,
urakozz's B60/B70 merge), the stew675 release and commit APIs (still r578, last commit pre-window),
sinference (nothing past #62), two arXiv queries (empty) and three DDG sweeps — the last of which
surfaced three older gfx1100 hits that were not in the records. Findings are written to
`docs/IDEAS.md` as the eighteenth pass (items 108–113); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

Everything in the window is n/a, rule-confirmation or ecosystem pricing:

- **#35219 (Turnip 8-bit-storage capability check)** — pre-A7xx mobile class; MAD ships gfx1100
  and its hand-written kernels have no such device gate. Rule confirmation of the items 100/104
  class, item 108.
- **#35292 (SWA live-state reuse)** — llama.cpp server slot scheduling whose own text exempts
  recurrent/hybrid models; MAD is a one-sequence custom decoder. n/a, item 109.
- **The in-window PR batch** is OpenCL/Adreno mobile, POWER10 MMA and item 101's tensor-split
  family — swept in one line, item 110.
- **urakozz's 19:54 UTC push** is B60/B70 Intel support; items 93/94's n/a verdicts stand,
  item 111.
- The DDG sweeps closed three older gfx1100 hits new to the records (beellama.cpp #218, Avalon
  #150, qze1ov's notes): external-engine version/config pricing on MAD's own card class, none
  bisected to a transferable lever, item 112. The NeurIPS concavity/expert-saturation poster is
  the fourth statement of the R3/O2 unique-experts gate premise, item 113.

Nothing in the window was safe to write into the tree today. The plan stands: R3 tree → S5(c),
I2 parked, item 96's bypass gated on S5(c). No GPU touched, the engine never ran with a model,
`./check.sh` deliberately not run (zero code changes; `cargo fmt --all --check` clean), the
uncommitted `heat.json` stays out of the commit.

---

# PROGRESS — 2026-12-20 late-evening session: seventeenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the sixteenth pass's read (~2026-12-20 16:17 UTC):
the stew675 release list (no delta past r578), a `qwen4exp` repo search (one new repo,
radpaca.cpp), in-window llama.cpp issue updates, two arXiv queries (empty) and DDG sweeps.
Findings are written to `docs/IDEAS.md` as the seventeenth pass (items 103–107); the previous
session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

The window's one draft-side idea is already built stronger on MAD's side:

- **FlashHead (grouped-vocabulary draft scoring, +11 % over MTP on Strix Halo)** — MAD's draft
  step already reads only the shortlist rows of the head (0.140 GB/step vs the full 0.417 GB
  head; B8's byte table), and the hierarchical-head generalisation (E2) was declined on E1's
  measured geometry. External confirmation, item 103.
- **#35078 (Vulkan BK=32 indexer tile for 32 KB/no-fp16 devices)** — pre-RDNA2 class; MAD's
  XTX keeps its BK=64/hand-written path. n/a, item 104.
- **#35321 (hadamard op batch-size flip)** — a ggml-scheduler invariant; MAD has no ggml
  scheduler, and shape-invariance is item 31's gate-note class. Rule confirmation, item 105.
- **radpaca.cpp** — other models, RDNA4/ROCm; prefill- and expert-cache-family levers already
  triaged. Ecosystem context, item 106.

Every in-window item is confirmation, n/a or ecosystem; nothing was safe to write into the tree
today. The plan stands: R3 tree → S5(c), I2 parked, item 96's bypass gated on S5(c).
No GPU touched, the engine never ran with a model, `./check.sh` deliberately not run, the
uncommitted `heat.json` stays out of the commit.

---

# PROGRESS — 2026-12-20 evening session: sixteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the fifteenth pass's read (~2026-12-20 11:39 UTC):
stew675 releases (no delta past r578), the sinference PR list (nothing past #62), a `qwen4exp`
repo search by push date (no new push), a fresh `ggml-org/llama.cpp` issue sweep (#33673 and
#34753 updated in-window), the 2026-12-20 infrastructure digests, and two arXiv queries (empty).
Findings are written to `docs/IDEAS.md` as the sixteenth pass (items 99–102); the previous
session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

The quietest window of the series — no new shippable lever:

- **#33673 (CUDA MTP-replay IMA at depth ≥ 2, two slots)** is the recurrent-state replay class —
  R3's territory. Different backend and a trigger MAD's one-sequence decoder does not have, but
  it prices the R3 gates as load-bearing; appended as an evidence line to
  `patches/draft-tree-r3.md`'s risks. Recorded, item 99.
- **#34753 (unguarded `dequant_cache`, RDNA1 prefill −5…−9 %)** confirms the "a path over the
  limits is not a default" rule MAD already obeys; the mechanism has no MAD analog. Item 100.
- The digest round-up (ecosystem support, SGLang gfx1100 upstreaming, Windows expert-lock
  workaround, #34598 tensor-split) is external engines / non-gfx1100 backends — item 101.
- arXiv: no delta — item 102.

Every decode-path idea in the window is kernel work that needs the card and the parity gates;
nothing was safe to write into the tree today. The plan stands: R3 tree → S5(c), I2 parked.
No GPU touched, the engine never ran with a model, `./check.sh` deliberately not run, the
uncommitted `heat.json` stays out of the commit.

---

# PROGRESS — 2026-12-20 session: fifteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the fourteenth pass's read
(~2026-12-19 17:30 UTC): stew675 r576–r578 worklogs in full, the sinference PR
list (nothing new after #62), a `qwen4exp` repo search by push date, and a
fresh `ggml-org/llama.cpp` issue sweep. Findings are written to
`docs/IDEAS.md` as the fifteenth pass (items 94–98); the previous session's
report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

None of the five new items is a shippable lever today:

- **#34187 (Vulkan hc-mix + delta-net fusion, +16 % on RX 7600 XT)** is the
  dispatch-count class MAD already priced (items 41, P: dispatch 0.52–0.80 µs;
  the GDN fusion theme closed with three measured negatives). External
  confirmation only — recorded, item 95.
- **#34959 (prompt K/V row-group 8→2)** is prefill-side, lever 3's story, and
  the round shape is untouched — recorded, item 97.
- **#34015 (deferred PLE gather)** is n/a: MAD's PLE table is VRAM-resident —
  recorded, item 98. **r576/r578** (CUDA expert-pool race; ggml-alloc draft
  re-reserve) are engines MAD does not share — filed as triage notes, item 94.
- **r577's IQ4_NL-KV numbers** (34 % lower KLD than Q4_1 at 4.5 bpw) join the
  parked X box's evidence line — recorded, not reopened.

The one decode-class candidate, **#33873's QSA short-prefix indexer bypass**
(lossless upstream, +26 % on a CPU/UMA card), is kernel/dispatch work that
cannot be verified without the card — so it went to `patches/` as a design note
(`patches/qsa-shortprefix-bypass.md`, line added to `patches/README.md`), gated
on the S5(c) short-context `trunk_wait` profile showing the indexer share is
worth a path at all. IDEAS item 96.

## Gates

No engine, agent or kernel file touched — only `docs/IDEAS.md`,
`docs/PROGRESS.md`, this file, `patches/README.md` and the new design note.
`cargo check --workspace` green (markdown-only change; nothing to break,
verified anyway per the session instruction). No GPU touched, the engine never
ran with a model, `./check.sh` not run (no code changed to check). The
uncommitted `heat.json` stays out of the commit, per the previous session's
note. Committed and pushed to `origin` master.

The 600 plan is unchanged: **R3 tree → S5(c)**, with I2's length-threshold depth
flag parked pending its A/B, and the new #33873 bypass joining the card-session
list behind the S5(c) premise check. Previous session (line-budget split) moved
to `docs/PROGRESS.md`.

---

# PROGRESS — 2026-12-20 session: line-budget split, route.rs and record.rs

`tools/lint-lines.sh` was red on the two files the last commits grew:
`crates/agent/src/route.rs` (534, TR12's `catalog_note` + wide `ranked` pass) and
`crates/gpu/src/record.rs` (406, 502eaf3's `DebugFlags` + poison-safe locks). Split
by the c95ac0c precedent — code moved, not rewritten, behaviour byte-identical.

## What moved and why

- `crates/agent/src/route.rs` → 358 lines:
  - `catalog_note` and `ranked` (plus the `WIDE_K` const) → `route/search.rs`.
    `search.rs` is the `tool_search` module; `catalog_note` is the `tool_search`
    description itself and `ranked` is the host-side select pass it ranks with,
    so both sit with the tool they serve. Now `pub(super)` methods.
  - The inline `mod tests` (108 lines) → `route/tests.rs`, declared with
    `#[cfg(test)] mod tests;` beside the other submodules. Test files are outside
    the line lint (`/tests\.rs$`), and the tests are untouched (`use super::*`
    still resolves through `route`).
- `crates/gpu/src/record.rs` → 315 lines:
  - The MAD_KTRACE helpers (`Timespec`, `clock_gettime`, `kmono`, `DebugFlags`,
    `DEBUG`, `debug`, `trace_dispatch`, `trace_copy`, `push_recent`, `RECENT`,
    `recent_dispatches`) → `record/trace.rs`, the submodule-of-record pattern
    `route/` already uses (a flat `gpu/trace.rs` was rejected: `lib.rs` is at
    its own 403-line baseline). `record.rs` keeps `mod trace;` +
    `pub use trace::recent_dispatches;`, so `error.rs`'s
    `super::record::recent_dispatches()` path is unchanged.

## Gates

`tools/lint-lines.sh`, `tools/lint-mods.sh`, `tools/lint-server-flags.py`,
`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`
all green; `cargo test -p agent -p gpu -p cli --release`: 208 passed, 0 failed
(GPU/model tests ignored as usual). No GPU touched, `./check.sh` deliberately not
run, the engine never ran with a model. The uncommitted `heat.json` stays out of
the commit. Committed on master without pushing, per the session instruction.

Previous session (H20 findings triage) moved to `docs/PROGRESS.md`.
---

# PROGRESS — 2026-12-20 session: H20 findings triage, host-side, no card

Task from `docs/TODO.md` (Harness follow-ups H13–H33): triage the five open H20
findings (`todo/2026-12-16-h20.md`) and the deferred H16–H19 quality fixes
(`todo/2026-12-15-harness.md`), close what is pure host-side code, and mark the
rest ready for the card run. No GPU, the engine was never run with a model,
`./check.sh` deliberately not run, no model loads at any time.

## Result: no crate code changed, by design

Every finding was read in full and classified. None of the open items can be
closed by a safe host-side code edit today, so no engine or agent code was
touched and no invented numbers were written anywhere.

- **H20c (routing validation)** is the one item with a concrete product code
  gap: `Driver::receive` and `live::adds_work` hardcode `merge_target = false`
  (finding F18), so the 60 frozen context pairs test a value the product never
  sets. Wiring a plan-derived `merge_target` flips live push/release sentences
  from Clarify to Append, and the follow-up layer refuses those anyway until
  H20e parts 2–4 exist; the finding's own gate (frozen dev/calibration/held-out
  sets, ≥97% held-out accuracy) has no data. The fix is therefore written as a
  design draft with draft code and test plan at
  [patches/h20c-merge-target.md](patches/h20c-merge-target.md), not in the tree
  (patches/ = not built, not tested, not gated).
- **H20a (Main slowdown)**, **H20b (blocked-tool latency)** and **H20d (paired
  matrix, 315/3,710 rows)** need card profiling and hardware runs; the tools
  (`h20_cost.py`, `h20_gpu.py --cell 131072-tool-btw`, `h20_matrix.py`) are
  already in the tree. Marked ready for the card run.
- **H20e parts 2–5** depend on H00 build state B (step 16 still open) and are
  the first actions that can leave the machine; kept open with a note. Part 1
  (honest refusal) landed 2026-12-17.
- **Deferred H16–H19 fixes**: all four are investigations that need model or
  card reruns (H16 quick/local, H17 paired reliability gate, H18 local/gym
  remeasurement, H19 4K sweep vs the 10% budget). The H16 zero-test discovery
  already has its host-side guard (`scope_seen` in `crates/agent/src/check.rs`),
  so no code gap remained. Marked ready for the card run.

## Docs updated

- `todo/2026-12-16-h20.md`: a *Host side, 2026-12-20* note per finding (H20a,
  H20b, H20c, H20d, H20e) with the ready-for-card-run pointer each.
- `todo/2026-12-15-harness.md`: triage note above the deferred H16–H19 boxes.
- `docs/TODO.md`: harness row extended with the 2026-12-20 triage sentence.
- `PROGRESS.md`: previous session (tool routing TR11+TR12) moved to
  `docs/PROGRESS.md`.

## Gates

No crate source changed, so the build state is the last committed one
(`0371279`, green at its own gates). `cargo fmt --all --check` re-run and
green. The uncommitted `heat.json` stays out of the commit. Committed on master
without pushing, per the session instruction.

# PROGRESS — 2026-12-20 session: tool routing TR11 + TR12, host-side

Open findings of `todo/2026-12-15-tool-routing.md`: TR11 (unmeasured refusal handling
for the K3 handles) and TR12 (missed searches for hidden tools), host-side only. No
GPU, the engine was never run with a model, `./check.sh` deliberately not run.
Gated by `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D
warnings`, `cargo check --workspace --all-targets` (all green), `cargo test -p agent
-p routing` (174 + 14 passed, 0 failed; GPU/model tests ignored as usual) and the
model-free suite `./tools/tool-routing/run test --suite all` (44 tests, 0 failed;
the 2 BLOCKED — `test_t01` reference client and `test_m25` Blink assets — are
environmental and pre-existing).

## What TR11 and TR12 are

- **TR11** (`card`): the K3 handle fix — refusals naming the usable handles — is
  tested only with a scripted model; the two card runs (`manual-limit`, seed 11)
  ended in the round limit after six refused calls. The bar (no trial ends in the
  round limit because of refusals, K3 solves as many as E with schemas) needs the
  card run and stays open.
- **TR12** (`card`): the model did not look for a tool it cannot see — three of the
  four lost trials with shown schemas had no search at all, and one BFCL answer
  claimed a missing capability that a hidden tool would have shown. Both host-side
  items of its *Do* are implemented below; the bar (no answer claims that something
  does not exist while a hidden tool covers it, no more needless calls) needs the
  card run.

## TR11 — refusal handling (`crates/agent/src/route/search.rs`)

The refusal fix itself (a refused `invoke_tool` and a spent search name the handles
that work, `usable_handles` / `offers`) was already in and model-free tested
(`test_a_refused_handle_is_not_a_dead_end`, `test_t15_t17_handles`); the finding's
measurement is the open card part. One dead end remained and is closed here: a
search refused while **no** handle is open (the searches found nothing, or handles
were withdrawn mid-turn) printed "Call one of these handles …: {}" — an empty map,
pointing at handles that do not exist. That case now says "No handle is open" and
points at the visible tools. New process test
`test_a_spent_search_without_handles_names_no_dead_end` drives the spent-limit case
through the release binary with queries that match nothing. The *Do*'s "accept a
tool name in place of the handle" stays a decision for after the card data: it
would change what the gate admits, so no code was added for it.

## TR12 — hidden tools (`crates/agent/src/route.rs`, `route/native.rs`)

1. **The tool block says tools are hidden and from which sources.**
   `Router::catalog_note` (replaces `summary`) builds the `tool_search` description:
   in every mode that selects (`core`, `bm25`, `blink`, `hybrid`, …) it reads
   "The catalog holds N tools (source (n), …); not all of them are shown here.
   Search before you conclude that a tool is missing." `all` and the fixed block
   keep the earlier text byte for byte, so the measured `all` arm (24/24) and the
   shadow runs are untouched. The text is deterministic — registry counts and source
   names only, no score, revision or clock — per the prompt rules.
2. **One search by the host when the ranking is unclear.** `ranked()` makes a second
   `select` pass with twice the tools (bounded by `WIDE_K = 64` and the same token
   budget) when the first pass comes out `unclear`, and keeps it only when it shows
   strictly more tools. The `tool_route` event records the new `widened` field. The
   shadow observer is not widened — it keeps recording what the candidate would have
   shown unchanged. K3 never re-selects, so its "one tool block" invariant is
   untouched; routing off is untouched (bar 2).

Tests: Rust `an_unclear_selection_gets_one_wider_host_side_pass` (two tied tools in
a rules ranking: k=1 widens to both, k=5 does not) and
`the_tool_block_says_when_tools_are_hidden` (the 92-tool catalog: selecting modes
declare count and sources, `all` does not); process test
`test_t12_the_tool_block_names_the_hidden_tools_and_sources` (bm25 declares, `all`
keeps its text). `test_t19_shadow_changes_nothing_the_model_sees` and the K2/K3/mixed
block tests still pass unchanged.

## Docs

- `docs/tool-routing-contract.md`: `--tool-k` row (the wider pass), failures table
  (spent search without handles), event table (`widened`), prompt rules (the
  hidden-tools declaration).
- `todo/2026-12-15-tool-routing.md`: the TR11 and TR12 boxes stay open (`card`
  bars), each with a "Host side, 2026-12-20" note and what the card run owes. No
  number was invented; the boxes are marked ready for the card run.
- `docs/TODO.md`: the tool routing row notes the host-side work.

## Left for the card run

- TR11: the eight catalog tasks with K3 and five seeds, then read the
  `refused_calls`; the name-for-handle decision follows that data.
- TR12: the twelve tasks and the BFCL pool against the bar. The selecting arms'
  tool block text changed, so their card numbers do not carry over to a new run.

## Commit

One commit on master (not pushed): TR11/TR12 host-side + tests + docs + this log;
previous session log moved to `docs/PROGRESS.md`. The uncommitted `heat.json`
change stays out of the commit.

# PROGRESS — 2026-12-20 session: second review pass, limit-literal drift and CLI stdin dedup

Second code-review pass after `502eaf3`. Scope: `agent`/`server`/`cli` only; no
engine (Vulkan) code touched, no GPU workload, the engine was never run with a
model, `./check.sh` deliberately not run. Gated by `cargo fmt --all --check`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo check --workspace --all-targets` (all green) and
`cargo test -p agent -p cli` (172+12+2+2 passed, 0 failed; GPU/model tests
ignored as usual).

## What the pass found

The workspace is in good shape after the two previous commits: clippy is clean
with `-D warnings`, no `pub fn` in agent/server/cli is unreferenced, and the
streaming paths (server SSE head-merge, `TextStream`, `ChatSink`) are already
allocation-conscious. Three concrete, behaviour-preserving items remained.

## 1) Settings limits no longer carry stale literals (`crates/agent`)

Commit `9c87fa5` moved the tool-round cap into `budget::MAX_ROUNDS` and the
context sizes into `budget::WINDOWS_KI`, but two display/schema sites still
hardcoded the old numbers:

- `route/native.rs` — the `engine_configure` tool schema pinned
  `thinking_tokens.maximum: 262143` while the sibling `output_tokens` row
  already used `budget::MAX_OUTPUT`. Now `budget::MAX_OUTPUT - 1` (identical
  value today, 262143; the schema follows the constant if `MAX_OUTPUT` moves).
- `ui/settings.rs` — the settings menu row printed `"1..1024 tool calls"`.
  Now generated from `budget::MAX_ROUNDS` (`format!("1..{} tool calls", …)`),
  byte-identical output at the current 1024.

The temperature bound (`0..2`) also appears in three places
(`control.rs` validation, `control/native.rs` capabilities, `route/native.rs`
schema) but was **left alone**: folding it into a constant would require an
`f64` where the capabilities JSON currently serialises the integer `2`
(`json!([0, 2.0])` would print `[0,2.0]`), i.e. a user-visible output change
for no drift the current values justify.

## 2) CLI stdin read deduplicated (`crates/cli/src/main.rs`)

`tokenize` (no TEXT) and `render` each carried their own copy of the
stdin-read + `fail("read stdin: …")` block. Extracted `fn read_stdin() ->
String` next to `print_config` (same dedup precedent as `502eaf3`); both call
sites now one line, same error text and exit code.

## 3) Left alone deliberately

- **Server `.lock().unwrap()` sites** (`api/health.rs`, `api/slots.rs`,
  `api.rs`, `engine_worker*`): the `502eaf3` poison-tolerance changes were
  selective (capability facts, fault ring). Blanket poison-tolerance here would
  mask real panics in server state; no single site showed the "state survives
  poisoning" argument the earlier ones had.
- **`ApiError::from(Failure::Internal(e.to_string()))`** repeated 3x
  (`chat.rs`, `tokenize.rs` x2) — a helper would save one token per site; not
  worth churn.
- **`crates/loopguard` `#[allow(dead_code)] HASH_MOD`** — kept: it is the
  documented 1:1 port constant of the Ada original (the comment cites
  `Hash_Mod`), dead by design.
- **Engine/GPU crates** — untouched per the standing rule (mature, benchmark-
  gated code); nothing in this pass justified touching them.
- **heat.json** — the uncommitted local change stays out of this commit.

## Commit

One commit on master (not pushed): agent limit-literal drift + cli stdin
dedup + this log; previous session log moved to `docs/PROGRESS.md`.
# PROGRESS — 2026-12-20 session: code-hygiene pass from the model's own suggestions

Lint/robustness follow-ups proposed by the model in a `./target/release/mad-engine`
chat, implemented after the user allowed lint + basic `cargo` compilation.
**No GPU workload** (the card is in use by other tasks); the engine was never run
with a model. Gated by `cargo fmt --all --check`, `cargo clippy --workspace
--all-targets -- -D warnings`, `cargo check --workspace --all-targets`, and unit
tests of the touched crates (`cargo test -p agent -p gpu -p cli`: 172+12+2+2+18
passed, 0 failed; the model-dependent and GPU tests stayed ignored). Full
`./check.sh` deliberately NOT run.

## 1) CLI panics -> clean errors (`crates/cli/src/main.rs`)

`tokenize`/`render` used bare `unwrap()`/`expect("request JSON")` on stdin reads,
`Tokenizer::from_gguf`, `ChatTemplate::from_gguf` and the request JSON parse. All
now route through the existing `fail()` helper (`mad-engine: <msg>`, exit code 2,
unchanged): `read stdin: {e}`, `request JSON: {e}`, the `String` errors of
`from_gguf` passed through, and the two ad-hoc `eprintln! + exit(2)` sites
(`Effort::parse`, template render) replaced by `fail(&m)` /
`fail("template error: {e}")` with the same exit code. Checked `crates/cli/tests/`
first: `commands.rs`/`ngram.rs`/`agent.rs` only assert non-success and the
"n-gram"/"mad-engine-server" substrings from untouched paths — no conflicts.

## 2) `info` output deduplicated (`crates/cli/src/main.rs`)

The qwen35moe and qwen4exp `info` branches printed nearly identical
`layers`/`embd` lines; the shared lines moved into `print_config(c, mtp)` with
the `+ MTP` suffix as a parameter. Printed output is byte-identical (qwen35moe
passes `" + MTP"`/`""` from `has_mtp()`, qwen4exp passes `" + MTP"`; the
arch-specific `model`/`arch`/`name`/`context`/`subs`/census lines stay in their
branches).

## 3) `Push<N>` Args safety documented (`crates/engine/tests/rdna3.rs`)

`unsafe impl<const N: usize> gpu::Args for Push<N>` keeps the unsafe impl (the
trait is unsafe) but now carries: a const assert pinning the transparent layout
(`size_of::<Push<0>>() == 0 && size_of::<Push<4>>() == 32`, no padding) and a
SAFETY comment stating the invariant (plain `[u64; N]` data, no pointers) and
that the 256 B push limit is enforced per dispatch by `Recorder::dispatch`,
with all probes using a small N. No API change for the other `Args` impls.

## 4) Poison-tolerant locks

- `crates/agent/src/backend/capabilities/output.rs` (2 read + 1 write):
  `.read()/.write().unwrap()` -> `.unwrap_or_else(|e| e.into_inner())`. The
  JSON-mode decision is a capability fact, not something to crash the agent
  over; a poisoned guard still holds the last state.
- `crates/gpu/src/record.rs` (`RECENT` trace ring, both sites): same treatment.
  The ring is a fault-postmortem buffer; a poisoned lock must not hide the
  last traced dispatches.
- The chat pointed at `capabilities.rs ~243`, but that `json.read().unwrap()`
  has since moved into `output.rs` — the only occurrence left is the one fixed
  above.

## 5) Small cleanups

- `crates/cli/src/main.rs`: the stray nested `{ ... }` block around the
  qwen35moe `info` printout removed.
- `crates/gpu/src/record.rs`: the three independent `OnceLock<bool>` env flags
  (`MAD_KTRACE` x2, `MAD_SYNC`) merged into one `struct DebugFlags { ktrace,
  sync }` behind a single `static DEBUG: OnceLock<DebugFlags>` with a `debug()`
  accessor — one env parse per process instead of three.

## 6) Left alone deliberately

`std::process::exit` in `crates/engine/examples/bench.rs` (3 sites) is NOT
converted: it is a standalone example binary that prints its diagnostics and
exits with the conventional code 2; routing through a `fail`-style helper would
add nothing and touch a file outside the agreed scope.

## Gates

`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D
warnings`, `cargo check --workspace --all-targets` — green. `cargo test -p agent
-p gpu -p cli` — all passed (GPU/model tests ignored as usual). `./check.sh` not
run (shared machine); the previous session log moved to `docs/PROGRESS.md`.
# PROGRESS — 2026-12-20 session: tool-round limit setting + large context sizes

Two user-reported CLI problems fixed in `crates/agent` (the `mad-engine agent`
harness; the server crate has no tool-round concept — the limit lives in the
agent runtime). No GPU workload; gated by `./check.sh --quick` (lints + fmt +
clippy + full workspace tests). The engine was never run with a model.

## 1) `tool round limit` now configurable, default raised 3x

The error came from `runtime.rs` (`ensure!(round < opt.rounds, "tool round
limit")`), driven by `Options.rounds`, default 32 (`invocation.rs`).

- **Default raised 32 -> 96** (`invocation.rs` `defaults()`), within the
  requested 2-3x. Help text updated (`help.txt`: `--rounds 96`).
- **New session setting `rounds`** (`control/values.rs`):
  - `Settings.rounds: Option<u64>` (flattened into `Values`, so the UI sees it);
  - `/engine plan rounds=N` (and `rounds=auto`) parsed in `Values::edit()`,
    validated 1..=`budget::MAX_ROUNDS` (new const, 1024);
  - applied in `Values::set()` (`o.rounds = rounds`), so it survives into the
    next request and swarm role-budget split.
- **Settings menu** (`ui/settings.rs`, General tab): new row
  `Set rounds · <current> · 1..1024 tool calls` -> `/engine rounds=` opens the
  numeric panel and submits `/engine plan rounds=N`. Placed after
  temperature/thinking/output so existing menu row order (and its tests) hold.
- **Model tool route**: `engine_configure` schema gained
  `rounds: {1..MAX_ROUNDS}` (`route/native.rs`), mapped in `route/run.rs`
  `fields()`; advertised in `control/native.rs` `capabilities()`.
- Startup validation still caps `--rounds` at `budget::MAX_ROUNDS` (1024).

## 2) Context sizes: 256k/512k/1M now offered and verified end-to-end

The server already accepted the big sizes (`--ctx` whitelist in
`server/src/startup/options.rs`: 262144, 524288, 1048576; engine range check
`4096..=1048576`; prefill layout test covers every size). The gap was
client-side: `budget::WINDOWS_KI` stopped at 256 and the plan error message
listed only up to 256k.

- **`budget::WINDOWS_KI` extended**: `[16, 32, 64, 128, 256, 512, 1024]` Ki.
  This automatically widens the session context menu (General tab), the
  `engine_configure` `context_ki` enum, and `capabilities()` output.
- **Plan error message** (`control.rs`) is now generated from
  `budget::windows()`: "choose 16k, 32k, 64k, 128k, 256k, 512k, 1m".
- **Verification without a GPU**: the UI only lists a size when
  `size * 1024 <= capacity` (worker `seq_ctx`), and `Settings::limit()`
  rejects a session window above backend capacity — so 512k/1M appear exactly
  when the worker was started with `--ctx 524288`/`--ctx 1048576`. The engine
  prefill planner test (`decode/prefill/layout.rs`) proves plans exist for
  262144/524288/1048576 without touching the card.

## Gates

`tools/lint-lines.sh`, `tools/lint-mods.sh`, `lint-server-flags.py`,
`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -D
warnings`, `./check.sh --quick` — all green (172 agent tests, full workspace
release tests).

# PROGRESS — 2026-12-19 session: upstream MAD-Engine merge (27 commits)

What was taken from https://github.com/Maggus407/MAD-Engine (Maggus407/MAD-Engine,
`mad-engine/master` = 25f1136) into the fork, and the decisions that need the
owner's eye. No GPU workload — the merge was gated by `cargo check`,
`check.sh` lints, clippy and the quick test suite only; the engine was never
run with a model (no room on the card).

## Done

1. **Full merge, both sides kept** (merge commit `3d1cea4`): 27 upstream
   commits vs 311 local ones, 77 overlapping files, 38 conflicts resolved by
   hand. Everything the fork had keeps working on paper: qwen35moe/QM3 path,
   LoRA (`--lora`), MAD-FWSP (`--fwsp`), HUD (`--hud`), expert-heat, mtp-q4k,
   spec-adaptive, stream-whole, model-id, AQ tensors, MAD_VERIFY, the large
   ctx sizes, the Pending arena, the DC9 `sys_end` checkpoint.
2. **Upstream features taken**: the experimental coding harness (`crates/agent`
   + `mad-engine agent`), `startup.rs` (flags/profile/placement/snapshot/uma/
   probe4), the new server flags (`--offline`, `--diagnostics`, `--print-plan`,
   `--heap-snapshot`, `--vram-cap-mib`, `--spill-order`, `--auto-host-experts`,
   `--test-token-log`, `--host-expert-layers`), prompt progress
   (`return_progress` / `Msg::Progress`), RDNA3 expert placement,
   `discard_resident_pages`, Prefetch warm-up, READ_LANES parallel reads,
   `gpu::window_prefill()`.
3. **Gates green**: lint-lines / lint-mods / lint-server-flags, `cargo fmt`,
   `cargo clippy --workspace --all-targets -D warnings`, `./check.sh --quick`
   (all tests incl. the 46 upstream http tests and the profile startup tests).
4. **Scripts renamed with the binaries**: `tools/*.sh` now call
   `target/release/mad-engine` / `mad-engine-server` (upstream renamed
   `mad-engine`/`mad-engine-server`), `lint-server-flags.py` follows.
5. **Fixed along the way**: `lint-mods.sh` skipped the first line of every
   file (a `mod` on line 1 was invisible — `startup.rs` tripped it); the
   q35 dispatch resolved the model by exact name only, now it uses
   `model::resolve_model` with directory discovery as upstream (the upstream
   `profile.rs` startup test caught it).

## Decisions the owner should re-check (merge-time calls, reversible)

- **Binary rename accepted**: `mad-engine` / `mad-engine-server`. Release tarballs
  keep the upstream `mad-engine-*` naming (upstream's own ci.yml). The model
  ID string `mad-engine` used by `tools/needle.py`, `tools/vision/ask.py` and
  friends was NOT touched (it is a request field, unrelated to the binary).
- **Video support removed** (upstream deleted it wholesale: `vision::video`,
  `crates/reference/tests/video.rs`, `tools/vision/refs-video.sh` are gone).
- **`stream_options.include_timings` opt-in dropped**: upstream always puts
  `timings` (≈1.2 KB) on the stream's last chunk; the local band-saving gate
  failed the upstream progress tests, so upstream behaviour won. Say the word
  and the gate comes back (one `if` in `api/chat/sse.rs`).
- **`api/cont.rs` deleted** in favour of upstream's inline continuation with
  `Part::Auto`/`Content`/`Reasoning` (`continue_final_message`).
- **README kept local** (the fork's own benchmark page); upstream's
   MAD-Engine-branded README was not taken.
- **lint-lines baseline regenerated** for the merged tree (30 entries) — both
  sides passed their own lints; the union grew some files past their baselines.
- **Version skew**: `Cargo.toml` says 0.3.1 (local) while the merged
  CHANGELOG's latest release section is upstream's 0.2.0 — reconcile at the
  next release.

## Not done (deliberately)

- No engine run, no benchmark, no GPU test — none authorized/possible here.
- The coding harness is a new feature branch of the product: it compiles and
  its tests pass, but it has never run against a live server from this fork.

# PROGRESS — 2026-12-19 session: the 600 tok/s survey

What was done in this session, and what was deliberately not done.

## Done

1. **Repository state read first**: `TODO.md` (all sections incl. I/O/R/Z),
   `research/00` (targets and the ceiling), `research/12` §3c (the GDN fusion
   recipe), the 2026-12-14 session note (open levers), `CLAUDE.md` rules.
   No GPU workload — the card was not touched, no model was run.
2. **Web survey** (Brave; DuckDuckGo was bot-walled): Qwen3-Next inference
   write-ups, EAGLE-3 tree drafting, flash-linear-attention / WY delta scans,
   MoE routing-locality papers (arXiv:2610.38981), spec-decoding pipeline
   tutorials, vLLM/SGLang ROCm threads. Everything found was checked against
   the records before it was written down — most of it is already built,
   closed by measurement, or an open box. Result: **`IDEAS.md`**, with the
   arithmetic of 600 (round ≈ 5 ms at today's tokens/round *and* better
   acceptance — no single remaining lever is worth more than ≈ +5–10 %).
3. **Safe idea written into code**: **`tools/heat-report.py`** — the missing
   consumer of `--expert-heat`. Host-only, reads the profile JSON, touches no
   engine code. Run on the local `heat.json` (2,694 sampled windows):
   - routing is moderately concentrated: mean effective experts 135.8 of 256
     per layer; a resident top-32 per layer covers 47.2 % of all picks;
   - **neighbour-layer hot sets barely overlap (Jaccard 0.016–0.123)** — a
     warming dispatch cannot guess the next layer's experts from this one's;
     it would have to read the router. This lowers O2's expected value (the
     box stays open, its card measurement is unchanged);
   - the aggregate profile cannot answer round-to-round repeats (O2's real
     question) nor the per-window unique-expert count (the arXiv paper's own
     open step) — both need one card server run with a per-window log.
4. **Risky ideas kept out of the tree**: **`patches/`** created with
   `README.md`, `gdn-fusion-strata-0007.md` (the GDN fusion set — the largest
   kernel share left at ≤ 20K, 38–42 % of `trunk_wait`; bit-exact-first design,
   four pieces in build order, gates named) and `draft-tree-r3.md` (the +3.5 %
   O1 headroom; first steps are log analysis, not mechanism). Neither is
   built; nothing in `patches/` is referenced by the engine.
5. **Build verified**: `cargo build --workspace` green (`BUILD_EXIT=0`). No
   Rust source was changed this session, so the engine binary is untouched.

## Not done, on purpose

- No engine or kernel code change: every speed lever left in the records needs
  a card measurement first (the repo's stop rule and measurement-first culture
  say so, and the card has no room this session).
- `TODO.md` untouched — the survey's conclusions live in `IDEAS.md`; folding
  them into boxes is the maintainer's call.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  left as they were and are not part of this session's commit.

## Next, if picked up

The order in `IDEAS.md`: per-window expert log (few lines beside
`decode/experts.rs`'s heat booking) → O2's card run → the GDN fusion set
(`patches/gdn-fusion-strata-0007.md`) → R3's log analysis
(`patches/draft-tree-r3.md`).
## Addendum, 2026-12-19 (re-check pass)

- **Second web sweep** (DuckDuckGo; Yahoo/DDG endpoints flaked, retried):
  found three items the first pass missed — MoE-Spec (arXiv:2602.16052),
  MoE-SpAc (NeurIPS 2026), self-speculative on-device MoE (ACM 2026-04).
  All three recorded in `IDEAS.md` §"Re-check pass":
  - MoE-Spec drops the expert tail → changes the target distribution →
    violates the engine's exactness rule; not built. Its diagnostic (trees
    raise unique-expert count) is folded into R3's gate and O2's per-window
    log, which must now record **unique experts per window per layer**.
  - MoE-SpAc is the router-reading warming variant item 8 implied; same data
    gap as O2, no code change possible yet.
  - Self-speculative on-device MoE is already absorbed (MTP dense drafter +
    `--spec-adaptive`, closed by S3).
- **No engine code change this pass** — nothing shippable found; the 600 plan
  (O2 → GDN fusion → R3 → I2/S5(c)) is unchanged, with one added measurement
  column in the O2 log.
- **Build re-verified**: `cargo check --workspace` exit 0 on this tree.

## Addendum, 2026-12-19 (third pass — the technique-corpus harvest)

- **Third web sweep** went past papers into the `lxe/inference-optimization`
  technique corpus (~900 harvested engine techniques with measured deltas and
  negative results). Five candidate ideas checked against the records and the
  live kernels; all recorded in `IDEAS.md` §"Third pass":
  - GDN decode micro-techniques (item 17): the engine already has wave-local
    reductions (`subgroupAdd` in `gdn_delta_win.glsl`) and lazy commit (one
    state read/write per layer-round — stronger than the corpus's snapshot
    schemes). Two genuinely open pieces — the gate-scalar hoist (with a
    redundancy check first) and a non-temporal state-store check — were
    appended to `patches/gdn-fusion-strata-0007.md` as candidate pieces 5–6
    with sources and gates. F16 state storage excluded (lossy → exactness
    rule).
  - Verify-pass expert GEMV tuning (item 18): `MVR_DEDUP` already covers the
    grouping half; the two new knobs (zero-in-grouping fuse, one k-unit per
    wave occupancy cap) are card-gated retunes, recorded for the card session,
    no code.
  - ReAnchor (item 19): reuse rejected-row projections to re-anchor extra
    draft blocks — a new open box, R3-adjacent, exactness-preserving by
    construction; not built, needs a code + card question answered first.
  - Predictive expert prefetch + project-maya's negative result (item 20):
    independent evidence for O2's measure-first bar; no code.
  - Router bias / tail skip (item 21): change the output distribution →
    rejected on the exactness rule, same class as MoE-Spec.
- **No engine code change this pass** — as in the previous two passes, every
  open lever needs a card measurement (repo stop rule; the card was not
  touched, no model was run).
- **Build re-verified**: `cargo check --workspace` on this tree (see commit).

## Addendum, 2026-12-19 (fourth pass — model literature, contest GDN, one safe code change)

- **Fourth web sweep**: the deployment study of this exact model (arXiv:2612.17856,
  H100 NVL), the MLSys 2026 FlashInfer Contest GDN report (arXiv:2607.16831, MSInfer),
  the GSQ-RCO mixed-precision GGUF family for Qwen4-35B-A3B (HF, arXiv:2604.18556 /
  2605.00649), TokenSpeed's spec-decoding roadmap, and L2-residency APIs. All recorded
  in `IDEAS.md` §"Fourth pass" (items 22–26). The H100 paper confirms the engine's
  existing config choices (MTP depth 2, KV quant minor, single-user focus); no new
  engine lever from it.
- **Safe code change (bench example only, no engine-library or kernel change)**:
  `expert_json` in `crates/engine/examples/bench.rs` now emits a `per_window`
  array — per sampled window: `taken`, `trunk_us`, `round_us`, and the 40-layer
  distinct-expert vector, in round order. This is the O2 / R3 gate data
  (unique experts per window per layer) that the previous passes' plan needed;
  the machinery (`ExpertRound.distinct`, `--expert-every`) already existed, only
  the dump was missing. Additive JSON key; nothing changes unless `--expert-every`
  is set. Record correction: the third pass had written O2's per-window log as
  new code to write — it was a dump to add, and it is added.
- **Risky idea kept out of the tree**: `patches/gdn-prescale-form.md` — the
  MSInfer pre-scale output form `out = qᵀ(gS) + δ(qᵀk)`. The engine's window
  kernel computes the output from the updated state, so the form is new here,
  but it re-associates float additions → it breaks the `window_vs_steps`
  bit-identity referee and needs the f64 oracle + KL gate instead. Design only,
  with the build order and gates; `patches/README.md` table updated.
- **Not done, on purpose**: no kernel or engine-library change (the repo's
  measure-first rule; the card was not touched, no model was run). The server
  still writes only the aggregate heat profile; a server-side per-window dump
  is now optional (the bench endpoint covers the O2 run). TODO.md untouched.
- **Build verified**: `cargo build --workspace` green (BUILD_EXIT=0), including
  the modified `bench` example.

## Addendum, 2026-12-19 (fifth pass — RDNA geometry, Graft, FlashQLA, sglang prefill)

- **Fifth web sweep**: vLLM PR #60400 (GDN autotune/warps on RDNA, gfx1201),
  Graft hybrid-tree speculation (arXiv:2605.20104), the FlashQLA GDN kernel
  write-up (gate-decay truncation, SFU-lean algebra, warp specialization, via
  netra.sh), and sglang issue #19196 (fused QKV+ZBA split/reshape for GDN
  prefill on MI300X). All recorded in `IDEAS.md` §"Fifth pass" (items 27–30).
- **Findings**: one RDNA-specific geometry lesson (the register-resident GDN
  state tile is the VGPR occupancy cliff on RDNA — vLLM's 2–4-warp candidates
  spilled past 256 VGPRs), one new R3-adjacent speculation candidate (Graft:
  prune-then-graft retrieval, lossless by construction, composes with R3 and
  ReAnchor), and two prefill-side notes that ride lever 3 (FlashQLA's
  decay-truncation segment split — lossy, KL-gated; sglang's fused QKV+ZBA —
  TTFT-only). FlashQLA's "gate scalars once" half confirms the fusion patch's
  piece 5; its warp-specialization shape has no gfx1100 counterpart.
- **No engine code change this pass** — consistent with passes 1–3 and the
  repo's measure-first rule: every candidate is card-gated (geometry sweep,
  tree/graft mechanism) or prefill-side (lever 3), and the card was not
  touched, no model was run. The safe artifacts of this pass are the two
  patch-doc addenda below.
- **Patch docs updated (design only, nothing built)**:
  `patches/gdn-fusion-strata-0007.md` gains a geometry addendum — run the
  `TUNE_DELTA`/`window_ab` sweep with VGPR/spill counts recorded per config
  *before* fusion piece 1, so the pieces are measured against a non-spilling
  base; `patches/draft-tree-r3.md` gains the Graft prior-art note and its
  shared first move (O1 positional log analysis, no card needed).
- **Build verified**: `cargo build --workspace` on this tree (see commit); no
  Rust source was changed this session.

## Addendum, 2026-12-19 (sixth pass — batch invariance on gfx1100, AMD Vulkan spec decode, two MoE papers)

- **Sixth web sweep** (DuckDuckGo flaked mid-session; finished via direct
  GitHub/arXiv API pulls): Kintsugi-27B issue #43 (a six-patch RDNA3 series on
  a llama.cpp-based 35B-A3B engine, and the batch-invariance bug it exposed on
  the RX 7900 XTX — released-build verify batches switched kernel path past 16
  rows, 35/49 identity cells failed), llama.cpp PR #25666 (MMVQ on AMD
  spec-decode steps: +12.9 % TG and acceptance 72–75 % → 83–85 % from treating
  the spec step as decode), the upstream batch-invariance track record (#32081,
  #28109, #25618), ExpertFetch (arXiv:2612.27039) and NuXS (arXiv:2612.27681).
  All recorded in `IDEAS.md` §"Sixth pass" (items 31–34).
- **Findings**: no new decode-side lever. The batch-invariance record is
  external validation of MAD's gate class (`window_vs_steps`,
  `spec_equals_plain`, `mv_cols`/`moe_cols`, `tier_equals_plain`); NuXS
  rejected on exactness/model-change grounds (a null router row moves the
  distribution, same class as MoE-Spec); ExpertFetch joins the O2 per-window
  log's consumer list; PR #25666 is external evidence for item 18's card knobs
  (f16-dot shape beats quantised batch at small n on AMD Vulkan).
- **Safe thing done (host-only, no engine code)**: `tools/tree-position.py` —
  R3's step 1 / Graft's shared first move: the positional split of MTP
  rejections (position 1 vs position 2), the O1 conversion where the log
  carries `alt1`/`rej1`, and the draft-2 margin proxy where it cannot yet.
  Verified on the local pre-O1 log (1,236 MTP rounds: 22.3 % / 7.8 % /
  51.7 % both-accepted) and on a synthetic O1-format log (conversion arithmetic
  reproduces the +3.5 % scale). Touches no engine code; the card was not
  touched, no model was run.
- **Patch doc updated (design only)**: `patches/draft-tree-r3.md` gains the
  batch-invariance gate note — R3's tree must keep the verify dispatch
  bit-identical across column counts (the >16-row path switch is the
  counterexample) — and points at the new tool for step 1.
- **Build verified**: `cargo build --workspace` green; no Rust source changed
  this pass, so the engine binary is untouched.

## Addendum, 2026-12-19 (seventh pass — the same-model RDNA3 repos, verify-length theory, the expert-bytes model)

- **Seventh web sweep**: the two public same-model/same-card optimization
  suites for Qwen4-35B-A3B on gfx1100 (Theblackcat98/rdna3-qwen4-opt — six-patch
  llama.cpp Vulkan series + bespoke HIP engine, 136–194 tok/s; IdioticRemi/
  qwen-rdna3-exp — 34-patch llama.cpp profiling workspace with a static-ISA
  audit discipline), and the December 2026 MoE-spec theory papers (HybridSpec
  arXiv:2611.04055, expert-bytes step-time model arXiv:2610.34440, LuckySpec
  arXiv:2612.19204, RIVET arXiv:2612.01990, LoopSeer arXiv:2612.10513,
  TableTune arXiv:2610.38968). All recorded in `IDEAS.md` §"Seventh pass"
  (items 35–42). The two repos sit 2–3× below MAD's measured 285–456 tok/s —
  they optimise llama.cpp's dispatch structure, which MAD never had — and serve
  as external confirmation of the stack choice, the window shape, and the gate
  discipline; no lever transfers from them.
- **Safe code change (host-only tool, no engine code)**: `tools/expert-bytes.py`
  — the arXiv:2610.34440 step-time model over the bench `per_window` dump (the
  fourth pass's O2/R3 gate data): per cols series, least-squares fit of
  `round_us = fixed + Σ distinct × MB/expert / BW`, reporting implied effective
  bandwidth vs the 960 GB/s ceiling, the fixed per-round term, Pearson r and the
  byte share. This answers O2's pre-question on the host before the card run
  (expert-load-bound vs fixed-term-bound). Default expert size 1.704 MB from
  `research/00` (17.448 GB / 40 / 256), `--mb-expert` override; clean error for
  pre-fourth-pass logs. Verified on a synthetic log (recovers the injected
  3000 µs fixed term and 480 GB/s within noise). One unit bug caught and fixed
  during verification (MB/µs = 1000 GB/s, not 1). Touches no engine code; the
  card was not touched, no model was run.
- **Patch docs updated (design only)**: `patches/gdn-fusion-strata-0007.md`
  gains the evidence addendum — HybridSpec's 71 % length-4→16 verify growth in
  GDN+MoE as the external growth law behind the fusion premise, and the
  qwen-rdna3-exp pre-op fusion (q/k norms + β sigmoid inside the scan) as a
  piece-5 extension with the same redundancy-check-first rule;
  `patches/draft-tree-r3.md` gains the LoopSeer expert-budget-lock precedent
  (tree width bounded by measured expert-load cost) and the expert-bytes
  staircase as the shape of R3's cost model step 2, read by the new tool.
- **Rejections on the exactness rule**: LuckySpec (prune + renormalise +
  relaxed acceptance moves the distribution; same class as MoE-Spec, router
  bias, NuXS). RIVET/LoopSeer/TableTune recorded as non-applicable (self-
  drafter / looped-model / batch-indexed classes MAD does not have).
- **Build verified**: `cargo check --workspace` green on this tree; no Rust
  source changed this pass, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  again left as they were and are not part of this pass's commit.

## Addendum, 2026-12-19 (eighth pass — the two Strata-lineage RDNA3 ledgers, the speculation-bound theory)

- **Eighth web sweep** (DDG flaked again; finished via direct arXiv-API and
  GitHub raw pulls): the two public optimization ledgers on the exact same GPU
  and engine lineage as MAD — xyzzing/qwen-rdna3-optimization-ledger (~129
  experiments on an RX 7900 XTX, Strata HIP fork; ~85 paired negatives) and
  ddk103/strata-ddkRDNA3 (Strata 0.1.49.1 gfx1100 fork with a measured switch
  record) — plus arXiv:2609.22156 (speculation bounds in MoE), arXiv:
  2609.22471 (expert coactivation), arXiv:2612.28739 (FastRebase), arXiv:
  2612.19754 (TRIDENT), PreGate, arXiv:2612.29156, arXiv:2612.24012. All
  recorded in `IDEAS.md` §"Eighth pass" (items 43–50).
- **Findings**: no new decode-side lever — the second consecutive empty
  hands-down column, this time including the two engines closest to MAD in the
  world. The ledger's biggest decode win (ROUTE_TAIL_SKIP, +14–19 %) is
  **premise-absent in MAD by construction** (verified in code: the router picks
  8 distinct experts per column, `crates/engine/src/decode/experts.rs`, and the
  window reads exactly the routed set — there is no superset to prune). Their
  Sequoia tree closure (rescue 0/10, all topologies 1.0000× linear) is the
  external counterweight to R3's optimism; their stacking lesson ("re-pair
  every old knob against the new stack") produces the one concrete action: the
  `MVR_DEDUP` A/B (K6, 2026-12-08) predates wave64-in-4-column-windows
  (`8e79e2a`) and the router-parity fix (`33151a4`), so the knob gets re-paired
  first in the verify-MoE card session — it is one env var, no code change.
- **Safe work done (documentation only — no engine code, no host tool this
  pass, following the fifth pass's precedent when nothing was shippable)**:
  `IDEAS.md` eighth-pass section + fifth card-session amendment;
  `patches/draft-tree-r3.md` gains the marginal-cost/progress theory reference
  (arXiv:2609.22156) and the Sequoia counterweight with the decision-procedure
  rule; `patches/gdn-fusion-strata-0007.md` gains the isolated-vs-endpoint rule,
  the phantom-writes costing rule, and the FastRebase exactness reject.
- **Rejections on the exactness/model-change rule**: expert coactivation
  (training-time router change), FastRebase (lossy state compression, "closely
  matching" is not bit-identical). Recorded, not built.
- **Build verified**: `cargo check --workspace` green on this tree; no Rust
  source changed this pass, so the engine binary is untouched. The card was
  not touched, no model was run.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  again left as they were and are not part of this pass's commit.

## Addendum, 2026-12-19 (ninth pass — the stew675 RDNA-boosts delta, r465 → r567)

- **What was done**: a targeted web pass instead of a broad one. `research/04`
  §B12 had read `stew675/llama-cpp-rdna-boosts` at its 2026-12-09 state; the repo
  has moved eleven releases since (layer-block restructure at r383, the
  correctness-audit series A1–A8, gfx1100 default-on work through r567). Read
  this pass: `README.md`, `patches/README.md` (amendment history + block index),
  `COMMUNITY-CONFIG.md`, `benchmarks/2026-12-15-pr534-gdn-verify.md`,
  `benchmarks/2026-12-01-r400-mtp-4axis.md`. Two DuckDuckGo sweeps alongside
  (Vulkan/RDNA3 spec-decode landscape; MoE decode papers — the hits were the
  offload/multi-GPU class MAD does not have, closed in one line in `IDEAS.md`).
- **Recorded in `IDEAS.md` §"Ninth pass"** (items 51–55): the GDN MTP verify-step
  launch folds (PR #534, bit-identical, per-fold kill switches, +3.5 %
  reproduced / +4–6 % claimed on gfx1100) — the fusion patch's strongest external
  validation; the exact INT8-WMMA routed+dense path default-on on gfx1100
  (+7.2/+7.5 % pp, KLD ≈ 0) — retires N3's open question; the audit rule "a path
  over the limits is not a default" with the `MOE_KQ_F16` revert on Qwen4 itself
  — exactness rejects #5–7; `hc_gate_mix` on gfx1100 (+1.7 % pp, text identical)
  — confirmation for K5; the rest swept in one line. Third consecutive pass with
  an empty hands-down column.
- **Verified n/a by grep, not assumption**: the Q8_1 block-sum correction class
  (`d * sum(q)`, their audit A-series) does not apply to MAD — `grep q8_1` over
  `crates/` and `kernels/` hits only `crates/gguf/src/types.rs` (the type
  definition); MAD writes no Q8_1, and the Q8_0 row sums in `rows_q8_0.glsl`
  already run under `precise`.
- **Risky ideas kept out of the tree, as always**: the fold list, the two new
  candidate pieces (tail-store-into-cache-row, replay-row gather elision) and
  the census + kill-switch + non-vacuity gate shape were filed into
  `patches/gdn-fusion-strata-0007.md` (ninth-pass evidence addendum). Nothing in
  `patches/` is referenced by the engine; no kernel or Rust source changed.
- **No engine code change this pass** — same stop rule as the eighth: every
  remaining lever needs a card measurement, and the card was not touched, no
  model was run. The 600 plan is unchanged: O2 per-window run → GDN fusion set →
  R3 tree → I2/S5(c), with N3 step 1 (the s8 rate probe) promoted beside the
  verify-MoE session's list (sixth amendment in `IDEAS.md`).
- **Build verified**: `cargo build --workspace` green this pass (see commit); no
  Rust source was changed, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  again left as they were and are not part of this pass's commit.

## Addendum, 2026-12-19 (tenth pass — the third Strata-lineage ledger and the occupancy prior art)

- **What was done**: a fresh web pass after DDG flaked again (startpage/mojeek
  timeouts) — ran via direct pulls: arXiv API over MoE-speculative and
  GDN/linear-attention queries, and a GitHub search over gfx1100 inference
  repos by push date. Found the third public Strata-lineage ledger on the same
  model and chip (`abddba1313-art/qwen4-7900xt-strata-tuning`, RX 7900 XT,
  updated 2026-12-19), two more bespoke same-model engines (`scoria`,
  `seppia-hip`, both 7900 XTX), and six MoE-spec papers not in the records.
  Read the ledger's README in full (its 20 sections, upstream-issue trail, and
  the 2026-12-19 occupancy-scan doc summary).
- **Recorded in `IDEAS.md` §"Tenth pass"** (items 56–64): the launch_bounds
  occupancy-hint scan — default 108 VGPR / 0 spills is optimal, a forced-
  occupancy arm wins only by spilling 18 registers (+1.61 %, not adopted) —
  direct prior art on the verify-MoE session's occupancy retune, now carrying a
  spill-first reading rule; the ATTN_LANECELL spill root-cause (a "+17–29 %"
  that was a 584-spill build artifact) — confirmation of the shaderstats gate;
  the hipBLASLt per-shape tuning table (+30–60 % prefill upstream) — n/a to
  MAD's Vulkan hand-written-kernel hot path (verified against `crates/gpu`),
  method-shape confirmation for lever 3; the DFlash2 content split and
  Cyber-Frost retrained weights (+4–7 %) — DF stays closed at MAD's measured
  ~40 % deficit, weights recorded as an exactness-safe drop-in should DF ever
  reopen; the external verifier profile (verify 12.7 ms/window; trunk 5.2, hc
  2.38, experts 2.26) with a +3–4 % whole-verify fusion remainder — the fusion
  patch's third independent validation; the Q4_OPT negative (narrowed routing
  0.47 ms/window *slower* on RDNA3) — standing warning against router
  micro-optimisation before O2; the elastic-KV 5 tok/s cliff — offload class,
  n/a, kept as a triage rule; `scoria`/`seppia-hip` at 93–209 tok/s — the
  standing same-model confirmation, with scoria's 967 GB/s lm_head GEMV pinning
  MAD's ceiling from another engine; and the six-paper sweep (AcceptMoE,
  DraftExpert, CCAMoE, SpecFit, S2-MoE, SpecZip) — offload/exactness/training
  classes, n/a, with the union-growth premise at its fifth citation.
- **Patch doc**: `patches/gdn-fusion-strata-0007.md` gains the tenth-pass
  evidence addendum (the external verifier profile and the +3–4 % remainder
  estimate). Design and gates unchanged; nothing in `patches/` is referenced by
  the engine.
- **No engine code change this pass** — the same stop rule as the eighth and
  ninth: the one concrete card-session refinement (spill-first reading for the
  occupancy retune) is prior art, not code, and every remaining lever needs a
  card measurement. The card was not touched, no model was run. The 600 plan is
  unchanged: O2 per-window run → GDN fusion set → R3 tree → I2/S5(c).
- **Build verified**: `cargo check --workspace` green this pass; no Rust source
  was changed, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  again left as they were and are not part of this pass's commit.

## Addendum, 2026-12-19 (eleventh pass — the Carnelian delta, the VBIOS triage rule, and the head-parity check)

- **What was done**: a web pass (DDG on the first query — it flaked on the second, as in
  passes eight and ten — plus direct pulls: the Carnelian commit log since the 12-07 read,
  Carnelian issue #16 in full, the caminus 0.4.0 checklist, the stew675 r566–r568 delta, and
  the arXiv API over MoE-speculative queries; the http arXiv export endpoint went silent this
  pass, https worked).
- **Recorded in `IDEAS.md` §"Eleventh pass"** (items 65–70): the Carnelian decode delta
  checked against MAD's own head profile first — **MAD's output head is already at ≈ 81.5 %
  of spec bandwidth (533 µs / 0.417 GB), at or above Carnelian's tuned 80.6 %**, which retires
  the head as a suspicion (item 65); the **RX 7900 XTX VBIOS auto-boost root cause** (stock
  `OD_SCLK` 2935 MHz above boost, `dpm=auto` to 3117–3121 MHz → silent corruption /
  `device lost` on short bursts) as a card-level triage rule for MAD's Vulkan stack too, plus
  the register-budget-before-toolchain-bump gate (item 66); the caminus physical-limit
  acceptance bar as methodology confirmation (item 67); **LuckySpec** — the sixth citation of
  the union-growth premise, an exactness reject as a lever, but its zero-cost window-core
  reuse is external validation of MVR_DEDUP's first place on the card list (item 68); the
  sibling-architecture **transfer rule** — step-time gains can vanish at the trajectory level,
  so the free-running bench at unchanged acceptance is the only referee (item 69); and the
  stew675 A6 delta in one line (item 70).
- **Patch doc**: `patches/gdn-fusion-strata-0007.md` gains the eleventh-pass evidence addendum
  (the transfer rule; the head-parity check keeping the head out of the fusion remainder).
  Design and gates unchanged; nothing in `patches/` is referenced by the engine.
- **No engine code change this pass** — the same stop rule as the eighth through tenth: no new
  lever survived triage, and every remaining item on the card-session list needs a card
  measurement. The card was not touched, no model was run. The 600 plan is unchanged:
  O2 per-window run → GDN fusion set → R3 tree → I2/S5(c).
- **Build verified**: `cargo check --workspace` green this pass; no Rust source was changed,
  so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked `tools/run-qwen4-*`
  scripts and `tools/tensor-dump/tensor-dump-rdna3`) were again left as they were and are not
  part of this pass's commit.

## Addendum, 2026-12-19 (twelfth pass — the GDN-MoE verify-length literature, and the first tool of the series)

- **What was done**: a web pass (DDG flaked on both queries — yahoo/startpage timeouts, as in
  passes eight through eleven — so the sweep ran via direct pulls: the arXiv API over
  MoE-speculative queries by submission date, a GitHub search over `qwen4exp` repos by push
  date, and the sinference README plus the abddba ledger's commit log). The pass found the
  first paper on MAD's exact architecture class to make the verification *length* the central
  knob (**HybridSpec**, arXiv:2611.04055 — hybrid GDN+MoE 35B-A3B sibling: verify time +71 %
  from length 4→16, almost all of it in the GDN and MoE layers) and the measured-table
  discipline that goes with it (**TableTune**, arXiv:2610.38968).
- **Recorded in `IDEAS.md` §"Twelfth pass"** (items 71–77): HybridSpec's three halves split —
  the GPU-side length selection is the knob class and feeds the new tool, the mid-window routing
  correction is the **ninth exactness reject**, and its block-parallel GDN kernels are a fourth
  external confirmation of MAD's `gdn_delta_win` shape; **`tools/draft-table.py`** (item 72 —
  see below); the routing-predictability decay curve (90 % one token ahead, 17 % at 64 steps —
  arXiv:2612.13265) as a horizon bound that supports R3's short chain; the L2-absorption
  counterweight to the expert-byte model (arXiv:2610.38981 — co-routed re-reads absorbed by
  cache mean MVR_DEDUP's saving can be smaller than the distinct-count delta implies); RIVET
  (draft-side expert tailoring — rejected on value: MTP's expert share is 0.058 GB of a ~2.7 GB
  round, and its verifier-skip half is an exactness reject); `sasasin/sinference` on R9700
  (confirmation: third engine to converge on the draft-vocab shortlist — MAD's 40,960 + 8,192
  ring is wider than theirs; expert hotness profile is offload class, n/a); and the abddba
  ledger's memory-quality commits (swept, nothing new).
- **Safe code, as the task allows — shipped this pass**: **`tools/draft-table.py`** (new,
  244 lines, host-only). Two modes over existing JSONL files: `PREDICT` rebuilds the
  draft-length table from a free-run round log (`spec::RoundLog` fields — per-round `accepted`,
  `draft_ms`, `verify_ms`), reconstructing acceptance as min(accepted, D)+1 per round with a
  chain model past the observed width and the margin-gate censoring reported, over a fitted
  round-time model (draft step, verify = v0 + vc × width, host residual); `MEASURED` aggregates
  the per-depth endpoint sweeps (`bench/results/*/spec{0..3}.jsonl`) per prompt × depth and
  marks the best. Verified on the repo's own data: depth-2 prediction 291 tok/s against 300
  measured over the same `bench-local-rounds.jsonl` rounds, and the B7 sweep's `reason` prompt
  shows a depth-3 preference (360.8 vs 346.2) the fixed serving depth flattens. The tool reads
  files only, is referenced by no crate, and touches no kernel — the sixth consecutive pass
  without an engine-code change, but the first of the IDEAS series to land code at all (the
  shape set by `tree-position.py` and `expert-bytes.py`).
- **Risky ideas**: none new this pass — item 71's routing correction was rejected on the
  standing exactness rule and recorded only; nothing needed a `patches/` entry, and
  `patches/gdn-fusion-strata-0007.md` is unchanged (its eleventh-pass addendum stands).
- The card was not touched, no model was run. The 600 plan is unchanged:
  **O2 per-window run → GDN fusion set → R3 tree → I2/S5(c)** — O2 now carries the L2
  reading rule (item 74) and the card session's first move stays MVR_DEDUP.
- **Build verified**: `cargo check --workspace` green this pass; `tools/lint-lines.sh` green;
  no Rust source was changed, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked `tools/run-qwen4-*`
  scripts and `tools/tensor-dump/tensor-dump-rdna3`) were again left as they were and are not
  part of this pass's commit.

## Addendum, 2026-12-19 (thirteenth pass — the FLA fused-GDN trick, the GDN-2 family, and two more route-prior negatives)

- **What was done**: a web pass (DDG worked on the GDN query and flaked on the rest, as
  in passes eight through twelve — the rest ran via direct pulls: the arXiv API over
  MoE-speculative queries by submission date, a GitHub repo search over `qwen4exp` by
  push date, the Speedy changelog, and the sinference commit log for PRs #54–56 merged
  12-19 13:36 UTC after the twelfth pass read).
- **Recorded in `IDEAS.md` §"Thirteenth pass"** (items 78–82): the GDN-2/Flash-GDN2
  family (model change — n/a as a lever; two shape confirmations: 0-spill T=1 GDN on
  Blackwell and Light-First DFS tree verification for R3); **the FLA "fusemaxxed" +
  similarity-transform trick** (item 79 — `N = G M G⁻¹` collapses the chunked coupling
  solve's `BT²` per-element exps to `2·BT`, and the single-kernel form keeps the solved
  matrix in registers; checked against MAD's code: not a decode lever — `gdn_delta_win`
  never solves a coupling matrix — but a direct hit on the F21 experiment
  `xp_gdn_chunk`, whose lines 149/163/183 compute the same `exp(al[t]−al[i])` pattern;
  filed there as a design note with the arithmetic gate, NOT BUILT); Speedy 0.7.4 (the
  second engine to reverse an accuracy-for-speed route-prior trade — the no-exactness-
  trade rule now has three engine citations; the bit-identical Strata-port expert
  kernels confirm MAD's merge discipline); the post-twelfth-pass sinference delta
  (swept; "0-spill GDN T=1" is the spill-budget discipline at the draft step from a
  third silicon); Nemotron 3.5 (sibling-class model report, swept).
- **Patch doc**: `patches/gdn-fusion-strata-0007.md` gains the thirteenth-pass evidence
  addendum — the register-resident fusion thesis stated outside the Strata lineage
  ("fusemaxxed": zero HBM traffic for the intermediate, 1.26–1.40× at short T on H100),
  and the T=1 spill-budget premise of piece 3 now carrying three same-week citations.
  The exp-saving trick is explicitly *not* part of the fusion patch (it belongs to F21,
  where it would stack a second arithmetic change on the experiment's number-format
  change — one referee at a time). Design, piece list and gates unchanged; nothing in
  `patches/` is referenced by the engine.
- **No engine code change this pass** — the seventh consecutive pass without one: every
  candidate was confirmation, offload/prefill class, or arithmetic-changing, and the
  two that touched design landed as patch-doc evidence. The card was not touched, no
  model was run. The 600 plan is unchanged: O2 per-window run → GDN fusion set → R3
  tree → I2/S5(c).
- **Build verified**: `cargo check --workspace` green this pass; no Rust source was
  changed, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were again
  left as they were and are not part of this pass's commit.

## Addendum, 2026-12-19 (fourteenth pass — the stew675 audit campaign past r568, the post-read sinference delta, and the baseline's own qwen4exp month)

- **What was done**: a web pass (DDG flaked on two of three queries — startpage
  timeouts, as in passes eight through thirteen — so the sweep ran via direct pulls:
  the stew675 commit log r561–r570 and the r569 resolution commit in full, the new
  HIGH-SPEED.md, the sinference commit log and PR #58's body (merged 16:23 UTC, after
  the thirteenth pass's read), a GitHub repo search over `qwen4exp` by push date, a
  commit search over the baseline engine's own `qwen4exp` history, and the arXiv API
  over MoE-speculative queries by submission date).
- **Recorded in `IDEAS.md` §"Fourteenth pass"** (items 83–88): the stew675
  correctness-audit campaign past the eleventh pass's r566–r568 read — A5 resolved with
  the exact F32 seqpar gather wire default ON on the Qwen4-35B-A3B matrix, the per-site
  BF16 wire explored and declined at KLD 0.0127 against their 0.005 delivery limit, and
  the new HIGH-SPEED.md lossy catalogue carrying the very switch families MAD already
  reverted (`MOE_KQ_F16`, `MMB_HC16`) — the no-exactness-trade rule's fourth engine
  citation, plus a gate-calibration pair (MAD's release mean-KL 2e-2 in `tests/kvq8.rs`
  is looser than their delivery bar; recorded as a note, not changed); r570 (RDNA2
  staging, one line); sinference PRs #57–58 post the thirteenth-pass read (#58's
  OpSDot QSA scorer is RDNA4-only and MAD's indexer geometry is already audited with
  Q8_0 keys — the selection-overlap ≥ 99.41 % acceptance metric joins the reading rules;
  the VRAM-promotion half is tier class); the baseline engine's own post-pin `qwen4exp`
  delta swept in one item (#33710 hc_post re-fusion, #34421 Vulkan top-k-rows, #33007
  QSA row-list attention, #34164 PLE dw-conv, the #33695 Dflash2 fix landing on MAD's
  closed door — direction confirmation, no lever); three new repos (hawk-llm — the first
  Rust qwen4exp engine, offload-class 780M UMA, recorded as confirmation; an empty
  scaffold; an RDNA4 patch set); and the arXiv/record one-liners (interconnect boundness
  — cluster class; TableTune v2 checked against the twelfth pass's read,
  `draft-table.py` unchanged; abddba record-keeping; Speedy quiet).
- **Patch doc**: `patches/gdn-fusion-strata-0007.md` gains the fourteenth-pass evidence
  addendum — the spill-budget premise's fourth same-week citation, now from a different
  kernel family (the QSA decode scorer's stated VGPR=72/Spill=0/0-LDS/0-barrier budget).
  Design, piece list and gates unchanged; nothing in `patches/` is referenced by the
  engine.
- **No engine code change this pass** — the eighth consecutive pass without one: every
  surviving item was confirmation, offload/prefill/tier class, wrong-instruction-set
  (RDNA4), or gate behaviour that gets its own box. The card was not touched, no model
  was run. The 600 plan is unchanged: O2 per-window run → GDN fusion set → R3 tree →
  I2/S5(c).
- **Build verified**: `cargo check --workspace` green this pass; no Rust source was
  changed, so the engine binary is untouched.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were again
  left as they were and are not part of this pass's commit.
## Addendum, 2026-12-19 (fifteenth pass — the post-read sinference decode delta, and the O2 per-window log writer: the first engine-side change of this series)

- **What was done**: a web pass (the arXiv API returned empty feeds on every query this pass —
  recorded as a source failure, as passes eight through fourteen recorded their DDG flakiness;
  no paper verdicts claimed for today) over the stew675 release log, the sinference commit log
  and PR bodies #59–#62 (merged 16:32–17:22 UTC, after the fourteenth pass read), a commit
  search over the baseline engine's `qwen4exp` history, and a repo search over `qwen4exp` by
  push date.
- **Recorded in `IDEAS.md` §"Fifteenth pass"** (items 89–93): stew675 r571 (the audit campaign's
  infrastructure tail, one line); sinference PR #59 — the first exactness-verified decode-attention
  kernel from a sibling engine this week (12:1 GQA-grouped Split-KV QSA, cooperative one-load-per-
  KV-head-group into LDS, 0-ULP, `Spill=0`, 4.90× at T=1 on their R9700) — recorded as a reading
  rule for any future `attn_topk*`/`attn_sparse` retune (the shape is an audit question for MAD's
  8:1 GQA sparse decode, priced with the fourteenth pass's selection-overlap metric, not a lever);
  PRs #60–#62 swept (tier/long-context, prefill/offload, correctness classes); the baseline's own
  `qwen4exp` delta (#34647 Hadamard-folded GGUF loader acceptance — baseline loader class, n/a;
  #34896 warnings) keeps the item-86 direction confirmation standing; the repo search is quiet
  (hawk-llm's later push is the recorded repo; the new hits are wrong-silicon/wrong-engine class).
- **Built — the safe half of the O2 item** (the first engine-side change since the series began;
  eight passes had gone by without one): `--expert-windows FILE`. The engine already sampled every
  8th window's routed experts (the `--expert-heat` machinery) and already counted the unique
  experts per layer of each sampled window (`ExpertIds::distinct`, booked into `Stats::experts`
  as `ExpertRound { cols, taken, distinct, trunk_s, round_s }`) — but nothing serialized the
  per-window samples; only the aggregate profile left the process. The writer adds:
  - `crates/server/src/rounds.rs::write_experts` — one JSON line per sampled window (`pos`,
    `cols`, `taken`, `distinct[40]`, `trunk_ms`, `round_ms`), appended per request, errors
    reported not fatal; unit test covers the append semantics, the field shape and the
    empty-sample no-op (and caught a units bug in the ms helper on the way).
  - `crates/engine/src/spec/stats.rs` / `machine/round.rs` — `ExpertRound.pos`, the window's
    first-column position, the join key with `RoundLog::pos`; the one engine-crate field, on the
    telemetry struct only, no arithmetic or kernel path touched.
  - `crates/server/src/{args.rs,known_options.rs,lib.rs,engine_worker.rs,engine_worker/options.rs,
    startup.rs,startup/options.rs,startup/report.rs}` — the flag, its parsing, the startup report
    lines, and the sampling enablement (`--expert-windows` alone turns on the every-8th-window
    recording; `--expert-heat` keeps its profile behaviour; both together run side by side).
    With both flags off: nothing allocated, sampled or written; no generation change.
  - The line-count lint forced the option lists out of `args.rs` (446 lines) into the new
    `known_options.rs` (baseline files may shrink, never grow): `args.rs` is now 384 lines and
    off the baseline; `tools/lint-server-flags.py` reads the lists from their new home; the
    baseline entry for `engine_worker.rs` moves 473 → 474 for the one added line.
- **The card was not touched, no model was run** (the rules and the VRAM state). The O2
  measurement half still needs the card session; what this pass removed is the code half of its
  blocker — when it runs, `--expert-windows` beside `--expert-heat` produces exactly the
  per-window log O2's bar and R3's gate were written to need. The 600 plan is unchanged:
  O2 per-window run → GDN fusion set → R3 tree → I2/S5(c).
- **Build verified**: `cargo check --workspace --all-targets`, `cargo clippy -p server -p engine
  --all-targets -- -D warnings`, `cargo fmt --all --check`, the three repo lints and the
  `rounds`/`args` unit tests all green.
- **Working-tree note**: a concurrent crimson → mad-engine rename WIP (not part of this session,
  uncommitted, ~400 files) landed in the tree mid-pass, overlapping six of the files above. This
  pass's commit was separated from it (HEAD + only this pass's changes); the rename WIP was
  preserved uncommitted in the tree, and the pre-existing `heat.json` / `tools/run-qwen4-*` /
  `tools/tensor-dump` changes were again left as they were.
## Addendum, 2026-12-19 (post-merge session — the large-context regression the merge introduced, and the fix)

- **Reported by the owner**: after the upstream merge the server 503s ("invalid context, KV ring,
  seats, prefill or shortlist geometry") even at `--ctx 307200`, where the fork served up to
  1048576 before the merge.
- **Cause**: the merge brought in upstream's new VRAM admission (`crates/engine/src/budget.rs`,
  `Runtime::cost()`), which validated `ctx` against `4096..=262144` — upstream never had the
  fork's larger contexts (307200/524288/1048576), so the cap silently regressed the fork's own
  feature (merge rule 4: our improvements stay). The engine internals were never the problem:
  `attn/room.rs` is byte-identical to the pre-merge fork (`git diff 4e76986 HEAD` empty), the
  tiered-ring/host-KV arithmetic and the `memory.rs`/`layout.rs` tests all still cover the large
  sizes, and the startup parser (`startup/options.rs`) still accepts the full fork ctx set. Only
  the admission validation gate rejected them.
- **Fix (safe, no arithmetic touched)**:
  - `crates/engine/src/budget.rs`: the ctx validation cap 262144 → 1048576 (the fork's served
    maximum).
  - `crates/engine/tests/budget.rs`: `decoder_geometry` now also exercises 307200/524288/
    1048576; above 262144 the loop is single-seat, matching the fork's long-standing shape (the
    pre-merge `memory.rs` ring values 106496/90112/59392 were all seqs=1, and the tiered-ring
    seat split in `attn/room.rs` cannot fit two seats above 262144 — that was true before the
    merge too).
  - `crates/server/src/startup/options.rs`: `--seqs 2` above `--ctx 262144` now dies with a clear
    message at startup instead of tripping the `attn/room.rs` ring assertion inside the worker.
- **Verified**: `cargo test -p engine --test budget` (10 passed, including the large-ctx sizes),
  `cargo fmt`, `./check.sh --quick` ALL OK. No GPU workload, no model run.

## Addendum, 2026-12-19 (card session — group 1 of the ideas plan ran: O2, the MVR_DEDUP re-pair, I2)

Results in `~/card-20261219/` (owner's run, `tools/card-20261219/step{1,2,3}-*.sh`; build =
current master after the upstream merge, XTX, clocks pinned, `binaries.sha256` recorded).

### Step 2 — the MVR_DEDUP re-pair: no win, the box closes where K6 left it

`window_ab AB_SET=k6` on the current stack (wave64 defaults + router-parity fix): `shared`
(`MVR_DEDUP=1`) vs base — 1 col +3 µs, 2 col −41 µs (−0.65 %), 3 col +41 µs (+0.6 %), 4 col −5 µs.
All inside the round-to-round noise band; the 2026-12-08 K6 verdict (dedup loses at 3–4 columns)
stands on the new stack. `mv_shapes` passes: the dedup kernel's bits are base's. Dedup stays off;
no endpoint A/B needed. The run's ablation also fed O2 (below): routed family cost is 990–2071 µs
of a 5031–7986 µs window, gdn+attn+mixers ≈ 2.5–3.8K µs — the fusion set's mass, not the router's.

### Step 1 — O2: sized, and the warming dispatch is not worth building

287 sampled windows over long / long80k / qwen-patch at 131072 (spec-2 serving config).

- `heat-report.py`: mean effective experts 99.7 of 256 per layer (the 2694-window profile said
  135.8 — these workloads concentrate more); resident top-32 covers 59.1 % of picks;
  neighbour-layer Jaccard 0.016–0.143 — cross-layer warming targets are not predictable from the
  previous layer's router at this concentration.
- `expert-bytes.py` fit on the per-window log (`windows.jsonl`, converted to the bench
  `per_window` shape): bytes/round 865–1194 MB → 0.9–1.24 ms at the 960 GB/s ceiling, but the
  byte term explains only 6.8–15.1 % of the round (fit r 0.46–0.75, implied BW above ceiling on
  the weak series): the round is a ~6.4–7.0 ms fixed term (GDN/attention/mixers) with ~1 ms of
  expert load riding on it. O2's bar (≥ 1 ms of routed load waits per window) is met at the edge —
  but hiding that ~1 ms entirely is worth ≤ ~12–15 % of a round, F25's `PF_EXP_AHEAD` already
  takes the in-kernel share, and the neighbour-Jaccard says a dispatch cannot name its targets.
  **Verdict: close O2 without a warming dispatch**; the plan's next step (the GDN fusion set)
  targets the mass that actually dominates. Per-window distinct counts are stable between
  neighbours (Jaccard on counts 0.64–0.81); ID-level cross-round reuse is not in the log shape —
  recorded in case a future log wants it.
- The run doubled as the current build's spec-2 reference on long / long80k / qwen-patch.

### Step 3 — I2: depth 3 wins the long code prose, loses the patch replies; margins are moot

`--spec 3` with and without margins on long80k / long128k / qwen-patch, rounds logged; the two
runs are identical within noise (acceptance equal to the token) — **the static margin family adds
nothing on these workloads**, the s5_replay margin sweep has nothing to sweep.

Same-build comparison (the step-1 run is the spec-2 reference on the same build):

| workload | spec 2 (current build) | spec 3 | Δ |
| --- | --- | --- | --- |
| long80k | 325.0 | 343.3 | **+5.6 %** (acceptance 81.7→79.2 %, more tokens/round) |
| qwen-patch | 329.7 | 316.0 | **−4.1 %** (acceptance 81.0→66.1 %) |
| long128k | not run on this build | 303.3 | unknown — needs the same-build spec-2 filler run |

Against the 12-10 baseline the pooled code number reads +6.3 %, but that decomposes: the merge
itself moved spec-2 long80k from 308.7 to 325.0 (**+5.3 % build delta — the upstream merge's
engine work is measurable on decode**), and depth 3 adds +5.6 % on top. I2's bar (≥ +2 % pooled
on the code workloads) is met on long80k same-build; the pooled verdict needs the long128k
filler run. Direction that the data supports: **per-request-class depth** — long-form code prose
at depth 3, the short patch/tool-call replies at depth 2 (−4.1 % there is the acceptance
collapse at width 3, the same regime S2 closed). One small run closes it: the current build at
`--spec 2` on long128k (and `long` for the prose side).

### Housekeeping

- The step scripts (`tools/card-20261219/`) export `MAD_ENGINE_MODEL` and passed their own
  card checks; the session ran clean on the first try after that fix.
- No engine code changed this session; the merge-rule gate list ran green earlier the same day.

### Step 4 (filler) — I2 closes: the pooled bar is met on the code workloads

The current build at the serving config (`--spec 2 --margins 0.5,1`) on long128k and long
(`fill-spec2.*`), completing the same-build table:

| workload | spec 2 | spec 3 | Δ same-build | acceptance |
| --- | --- | --- | --- | --- |
| long80k | 325.0 | 343.3 | **+5.6 %** | 88.5 → 79.2 % |
| long128k | 291.5 | 303.3 | **+4.0 %** | 83.2 → 72.2 % |
| qwen-patch | 329.7 | 316.0 | **−4.1 %** | 79.7 → 66.1 % |

Pooled over the three code workloads: 312.2 → 325.1 tok/s, **+4.1 %**; long-form code only
(long80k + long128k): **+4.9 %**. I2's bar (≥ +2 % pooled on the code workloads) is met — depth 3
is a candidate for a per-request-class policy, and the losing class is the short agent
patch/tool-call replies (the width-3 acceptance collapse S2 saw), which stay at depth 2.

Two request-time signals separate the classes cleanly on this data:
- **prompt length**: long80k/long128k are 65K/128K tokens, qwen-patch 12.5K — a
  `--depth-long N` flag (0 = off, the default; prompts over N tokens run depth 3) leaves the
  untested short-prose class (reason, long — no spec-3 run on this build) at depth 2;
- **tools present**: agent requests keep depth 2 outside calls (matching the existing
  `--call-margins` behaviour inside them) — but it would also promote every plain short prompt,
  a class depth 3 has not been measured on since the MTP block update (S2's −4…−5 % predates it).

Recommendation: the length-threshold flag, default off, gated by an A/B re-run of the three
workloads plus a default-unchanged test. The tokens cannot move (the acceptance rule is depth-
independent — `spec_equals_plain` covers depths 1–3), so the risk is policy shape, not output.
Until then the serving default stays depth 2 and I2's box closes with the numbers above.

### The GDN fusion set, piece 1 built: the MV_COLZ column grid (bit-neutral by construction)

The design's first piece (Strata-0007's a/b shape): the skeleton mat-vec gains a `COLZ`
specialization — grid Z selects the column with `NCOL = 1` and no unrolled form, so every workgroup
owns one (row block, column) pair instead of one row block for all columns. The 64-row beta/alpha
product (Q8_0, k 2048 — the skeleton path, not the dense-rows kernels) went from
rows/2 = 32 workgroups to 32 × cols (up to 128) on the 96-CU card; each column runs the
single-column pipeline's exact arithmetic, so the bits are the NCOL form's bit for bit, and the
weights are read once per column (≈ 0.4 µs of extra traffic at four columns — negligible).

- `kernels/inc/matvec.glsl`: `COLZ` at specialization constant 5; `unit_aq.glsl`'s `AQ_BITS` moves
  to 6 (the one call site builds the spec vectors in order).
- `crates/engine/src/matvec.rs`: `MV_COLZ=1` (default off, the design's switch rule) selects the
  grid for non-unrolled multi-column calls; the variant key carries the flag; `MV_NARROW` is skipped
  under it (the column grid removes the register pressure it exists for).
- Gates that run without the card are green (`cargo check --workspace`, `check.sh --quick`, lints,
  the matvec baseline moved 432 → 459). The bit gates that need the card — `mv_cols` and
  `window_vs_steps` with the switch on — and the design's measurement (`round_profile` at 19000 and
  262144, off vs on) are scripted as `tools/card-20261219/step5-colz.sh`. The engine was not run
  with a model this session.

### Step 5 verdict (card): the bits hold, the column grid as built is a regression — gated, re-measurement scripted

- **Bit gates green with `MV_COLZ=1`**: `mv_cols` (all seven skeleton shape families × 2/3/4 columns
  bit-identical to the single-column calls) and `window_vs_steps` (1423 windows, 3633 columns, 0
  positions differing from plain decoding). The construction claim held.
- **The measurement did not**: the round regressed +7.5 % / +12.7 % at 18000 (2/3 columns) and
  +5.7 % / +9.1 % at 240000. The per-dispatch table localised it at once: `mv_q6_k` — the
  multi-column Q6_K head product, one dispatch — went 496 → 952 µs (2 col) and 536 → 1405 µs
  (3 col), and the head family with it (465 → 911, 518 → 1358 µs). The column grid re-reads the
  head's weights once per column; at its size that is hundreds of MB of extra traffic. The design's
  target — the 64-row beta/alpha — showed **no** gain underneath: the gdn family stayed flat
  (1352 → 1366, 1393 → 1389 µs). MAD's ba product is ≈ 15 µs per layer on a 32-workgroup grid that
  was never the bottleneck; Strata's 4.5× on their a/b did not transfer.
- **Response**: `COLZ` is gated to small-rows products (`COLZ_MAX_ROWS = 256` — the beta/alpha and
  its neighbours; the head product can no longer take it). The gate is committed (`8ec35e8`) with
  `step5b-colz2.sh`: the bit gates again, the ≤20K off/on re-measurement, and 240K on-only (must be
  back at step5's base). If the gated measurement shows no ba gain — the expectation from the flat
  gdn family — the piece closes as measured-no-lever and the fusion set moves to piece 2 (the
  conv + a/b fusion into one launch, which removes a barrier and a device-memory round trip rather
  than re-shaping a grid).
- Side observation from `mv_cols` (unchanged by this): the dense-rows kernels (`mvd_q5_k`,
  `mvd_q8_0`) beat the skeleton at every column count on the GDN shapes (qkvz 27.3 vs 70.5 µs at
  4 columns) — the skeleton is the right fallback, the rows kernels carry the serving path.

### Step 5b verdict: piece 1 closes as measured-no-lever; the gated switch stays in the tree, off

The row-gated re-measurement: 20K 2 col 6768 → 6821 µs (+0.8 %, inside the run-to-run band — the
two base runs of the day were 6777 and 6768), 3 col 8000 → 8000 (0.0 %); the gdn family itself
stayed flat (1352 → 1394, 1376 → 1393 µs — the column grid did not even help ba). 240K with the
switch on is back at step5's base (7823 / 9089 vs 7867 / 9221 µs): the regression is gone. The
bit gates stayed green, and the gated `mv_cols` confirms the gate's shape — the LM head product is
back at 479 µs (2 col) where the ungated grid had it at 930, and the Q5_K qkvz skeleton at 28.4
where it had been 37.7.

**Verdict: the 64-row beta/alpha's 32-workgroup grid was never the bottleneck** — MAD's ba product
is ≈ 15 µs per layer and the round's mass is elsewhere (routed 22.7 %, gdn 20.0 %, attn 17.5 %,
mixers 12.8 % of the wall at 18000/2col). Strata's 4.5× on their a/b did not transfer because
their a/b was a real share of their window and ours is not. The piece closes the way O2 did:
measured, no lever. `MV_COLZ` stays in the tree off by default, gated to ≤ 256-row products and
bit-tested (`mv_cols`, `window_vs_steps`), the same standing as `MVR_DEDUP`.

The fusion set's remaining pieces target the mass that is actually there: piece 2 (conv + a/b in
one launch — one barrier and one device-memory round trip fewer per GDN layer), piece 3 (split-rec
in `gdn_delta_win`, −2 barriers per token), piece 4 (128-thread out-norm). The gdn family is
1352–1393 µs of a 6768 µs round at 18000 — the fusion set's whole ceiling is ≈ 20 % of the round,
and pieces 2–3 attack its barrier and round-trip structure rather than its grids.

### Piece 2 verdict: the conv+a/b fold is bit-exact but measures flat — the fusion set's launch premise does not transfer

`GDN_CONV_BA` (commit `55a7c8d`): `gdn_conv_ba.comp` runs the `gdn_conv_win` body verbatim in
workgroups 0..63 of a `(80, 1, 1)` grid and, in 64..79, the 64-row Q8_0 beta/alpha product with the
skeleton's lane arithmetic — the same unit decoder (included, not rewritten), the same `0.0`
accumulator start, the same xor-shuffle tree, `NCOL` as the skeleton's spec constant — so the
`gdn_ba` mat-vec dispatch goes away and only the writer of `s.ba` / `s.qkv` changes. Off by
default; `shaderstats`: 96 VGPRs, 0 spills at 1–4 columns, the same budget as `gdn_conv_win`.

The bit gates held: `window_vs_steps` with the switch on, F16 and Q8_0 K/V — 1423 windows, 3633
columns, 1406 rejected, **0 positions differing from plain decoding** in both configurations. The
census was exact: `gdn_ba` ×60 gone, `gdn_conv_ba` ×60 (30 layers × 2 widths), dispatches −30 per
window (945→915, 949→919 at 20K; 965→935, 969→939 at 240K), barriers unchanged (629 / 649) — the
fold did exactly what it was designed to do at dispatch granularity.

The round did not move. Wall per round, base → fused: 6766→6843 (+1.14 %) and 7979→8002 (+0.29 %)
at 20K (2 / 3 col), 7931→7987 (+0.70 %) and 9215→9087 (−1.39 %) at 240K — mixed signs, every cell
inside the run-to-run band; the window GPU span moved the same way (+1.29 / +0.49 / −0.97 / −1.48 %).
The gdn-family ablation stayed flat (1358→1358, 1420→1359, 429→488, −132→−144 µs). The fused launch
against the pair it replaces: 251.4 vs 250.3, 279.5 vs 247.5, 250.0 vs 258.5, 262.8 vs 280.4 µs per
round — the noise decides nothing and nothing is won.

**Verdict: measured-no-lever; the design's own stop rule fires** (the ≤20K round did not move). Two
reasons, both recorded before the build: the a/b product is 11.5 µs of a ≈ 6.8–9.2 ms round (0.17 %
— piece 1's lesson again, from the other side), and the −30 dispatches bought nothing because MAD's
window is a pre-recorded command buffer whose replay already pays little per dispatch — Strata's
−30 graph nodes at ≈ 2.4 µs each have no counterpart here. The ninth-pass rule that judged this
piece ("launch-boundary moves; piece-level µs are for ordering, never for shipping; the endpoint is
the referee") worked exactly as intended: a bit-exact, census-clean fold, correctly rejected at the
endpoint. `GDN_CONV_BA` stays in the tree off by default, bit-tested and census-checked, the same
standing as `MV_COLZ`. Maintenance note: the fused kernel's conv body is a verbatim copy of
`gdn_conv_win`'s — a future `conv_win` edit (the store-copy pieces 7/8) must mirror it or share an
include.

The set closes here. Pieces 3–4 fail their premise checks against MAD's own kernels, no card time
needed: `gdn_delta_win` has no block barriers to split (its reductions are `subgroupAdd` only — no
`barrier()`, no shared memory), so split-rec's "−2 barriers per token" has no counterpart;
`gdn_gnorm` already runs 128 threads per row (32 workgroups × 128, one head each) with no idle
threads, so Strata's "−384 idle threads, 4× occupancy" is Strata's, not MAD's — and MAD already
carries gnorm-shape trials (`norm256/512/1024`) behind `GDN_WIN`. The fusion set's premise — graph-
node overhead, barrier count, idle threads — does not transfer to MAD's pre-recorded window replay;
two measured negatives and two premise failures close it. What remains of the GDN mass is in the
kernel bodies themselves (labels per round at 18K/2col: qkvz 1384, out 1152, delta 1063, gnorm 571,
conv 239, ba 11.5 µs; the family ablation's share is ≈ 20 % of the round wall), which is
`tools/tune/` geometry territory — `TUNE_DELTA` / `TUNE_GNORM` with the `window_ab` referee and the
VGPR/spill census the geometry addendum asked for — not launch fusion.

### Geometry-sweep verdict: 256x2 is bit-exact and genuinely faster in the window, flat at the endpoint — the GDN theme closes

The last lever before closing the theme (piece 2's verdict pointed here: kernel-body geometry,
`tools/tune/`, the VGPR/spill census). Ran the full harness on 2026-12-19
(`bench/results/KT-20261219`): screen of 480 specializations, two `window_ab` processes
(`AB_SET=delta`, paired rounds, four widths), then the auto-gates on the fastest qualifying shape.

The cardless census first (`tools/shaderstats.sh`, RADV null winsys): all 22 GDN window configs —
the shipped `gdn_delta_win`/`gdn_gnorm`, `preload`, 16 `xp_gdn_delta_win` shapes, 3 `xp_gdn_gnorm`
shapes — compile to 96 VGPRs, 0 spills, 16 waves per SIMD. Nothing spills, occupancy is identical
everywhere, so the sweep tests pure scheduling shape, and the geometry addendum's "faster-but-
spilling is a false win on RDNA" cannot fire here.

Bit-exactness held everywhere: `check_delta` in both processes reproduced every output bit (7
windows, 19 columns of logits and residuals each, 4,873,728 values per shape) for all 19 shapes.
The pass rule (3-column saving ≥ 0.5 % and 1-column delta nonpositive in each process) qualified
`32x2`, `32x8`, `128x2` and `256x2`; `64x2` had the best 3-column saving (1.46 / 1.43 %) but was
vetoed by its 1-column delta (+4 / +6 µs) — the veto working as designed. The `norm` shapes were
all vetoed by their 1-column deltas; the gnorm geometry stands as shipped. The `128x8` control
(duplicate of the default) measured −0.28 / −0.25 % — the noise floor of the referee.

`256x2` (256 threads per workgroup, 2 rows per wave, grid `[8, 32, 1]` instead of `[4, 32, 1]` ×
128) was the fastest qualifying shape and passed its auto-gates: `mv_cols` with `GDN_WIN=256x2`
and `window_vs_steps` at Q8_0 K/V — 0 differing positions. In the window it is real: −90 / −96 µs
at 3 columns (−1.26 / −1.34 %), −67 / −75 µs at 4, −25 / −24 µs at 1, +21 / +17 µs at 2.

The endpoint did not take it. Step 7 (`round_profile`, both arms from the same kernel-tuning
build): `gdn_delta_win` improved consistently — −2.96 / −4.79 / −3.10 / −4.45 % (1057→1026,
1103→1050, 1058→1025, 1101→1052 µs per round at 20K 2/3 col and 240K 2/3 col) — but
`gdn_gnorm` regressed by the same order in all four cells (+5.21 / +10.08 / +5.24 / +9.04 %,
574→604, 513→564, 572→602, 518→564 µs), a kernel whose shape did not change; the mechanism is
unresolved (scheduling interaction behind the barrier, or timing attribution under overlap). The
round wall came out mixed inside its band: +0.74 / −0.20 / −0.30 / −0.63 %, the window GPU span
+0.63 / −0.17 / −0.26 / −0.50 %, and untouched kernels (`mvr_iq4_xs`, `mvr_q4_k`) swung ±1.2–1.4 %
in both directions across the same cells.

**Verdict: the window-level 1.3 % does not survive the endpoint; the GDN theme closes.** The stop
rule is the same one that rejected pieces 1–2 — the endpoint is the referee, and the round did not
move. `256x2` stays a benchmark-only shape behind `kernel-tuning` (it already is); the shipped
geometry — 128 threads × 8 rows × grid `[4, 32, 1]` — is kept, and with the norm veto the whole
`GDN_WIN` trial space has now been measured end to end. Third measured negative of the session
(MV_COLZ, GDN_CONV_BA, 256x2), each bit-exact and each rejected at the same referee. The GDN mass
(qkvz 1380, out 1150, delta 1055, gnorm 570 µs per round at 18K/2col; ≈ 20 % of the round wall at
≤20K, ≈ 6 % at 240K) does not yield to launch fusion or workgroup geometry; what is left for it is
kernel-body work with a different premise (e.g. the qkvz/out mat-vec shapes), not this theme.

### The mvd8 retune ships: the shapes sweep's GDN-pair winner survives two endpoint pairs — the session's first measured win

The GDN theme's close pointed at the two mat-vec bodies; the premise priced them (step 8): `gdn_out`
(`mvd_q8_0`, 2048×4096 Q8_0) ran at 49–57 % of the round's effective read rate — half the rate —
while `gdn_qkvz` (`mvd_q5_k`) was read-bound at 81–93 %. The shapes-family sweep answered the same
evening (`bench/results/MVD-20261219`): **no eligible shape for qkvz** (verdict `keep`; the best
available, wave64:rpg64 at +3.3 %, fails the pair rule — a read-bound kernel has no geometry left),
and a **`test-window` winner for the `ssm_out` + `attn_output` pair**: `mvd_q8_0` at
wave64:wg128:rpg8, +11.02 % warm at 3 columns in both processes. (`attn_q`'s +9.87 % was excluded
by policy — `reduction-changed`, a q91b project; `exp_down`'s +3.85 % is a separate routed theme.)

The gates: `mv_cols` with the knobs set — the rows kernel consistent across widths, `ssm_out` max
|d| 3.58e-7 against the skeleton, same as the shipped shape's; `window_vs_steps` at F16 and Q8_0
K/V — **0 positions differing from plain decoding**. wave64 does not move the per-row arithmetic,
as the kernel's design says.

The endpoint, two independent round_profile pairs (step 10, step 11 — the second written before
either result was known, per the noise discipline):

| cell | round wall (pair 1 / pair 2) | `gdn_out` | pair (`gdn_out`+`mvd_q8_0`) |
| --- | --- | --- | --- |
| 20K 2col | +0.03 / −0.01 % | −19.2 / −19.1 µs | −20.4 / −21.1 µs |
| 20K 3col | −0.79 / −0.54 % | −40.3 / −37.1 µs | −52.4 / −49.7 µs |
| 240K 2col | −0.52 / −0.11 % | −8.5 / −14.1 µs | −4.9 / −12.2 µs |
| 240K 3col | −1.98 / −0.71 % | −38.8 / −38.7 µs | −51.6 / −46.3 µs |

`gdn_out` improved in **all eight cells**, the pair in all eight, and the round wall never went
worse than +0.03 % (seven of eight negative). The 2-col cells are flat because the mechanism's
share (−20 µs ≈ −0.3 %) sits under the round's noise floor; the 3-col cells carry it (≈ −50 µs ≈
−0.6 %). The warm-vs-cold gap step 8 flagged did not eat the gain: the cold-streaming kernel kept
≈ half of the warm +11 %.

**The retune ships**: `Shapes::DEFAULT` moves `mvd8` from (16, 256) to (8, 128) and
`mvd_wave[1]` to `Some(64)` — a free change with no arithmetic movement, the same standing as the
K6 historical joint decision it replaces; `tools/tune/metrics.py`'s ROWS baseline follows. This is
the session's first candidate whose target kernel and endpoint both moved — against three measured
negatives (MV_COLZ, GDN_CONV_BA, 256x2), which is what the endpoint referee is for. The knob
remembers the old shape: `MVD8_RPG=16 MVD8_WG=256 MVD8_WAVE=32` restores it.

### The routed-expert knob retune is rejected at the endpoint — exp_down closes as a measured negative

The shapes sweep's `exp_down` winner (`mvr_q4_k` dedup:wave64:wg256:rpg128, +3.85 % warm at 3
columns, verdict `test-window`) got its own gate-and-endpoint run (step 13), with two candidates
because the winner rides two changes: **A** as swept (`MVR_DEDUP=1 MVR_RPG_Q4K=128 MV_WAVE=64` —
the global wave also moves the skeleton mat-vecs and `gdn_qkvz`), **B** the decomposition probe
(same dedup + rpg, no global wave). The bit gates were green with A: `mv_cols` rows kernels
consistent, `ssm_out` max |d| 3.58e-7, `window_vs_steps` F16 and Q8_0 — 0 differing positions.

The endpoint rejected both:

| cell | round wall (A / B) | `mvr_q4_k` (A / B) | `mv_q8_0` (A / B) |
| --- | --- | --- | --- |
| 20K 2col | +1.45 / −0.45 % | −27 / −23 µs | +129 / −8 µs |
| 20K 3col | +3.49 / +0.74 % | +26 / +31 µs | +109 / −77 µs |
| 240K 2col | +0.49 / −1.07 % | −26 / −18 µs | +129 / −5 µs |
| 240K 3col | +2.96 / +0.30 % | +45 / +46 µs | +132 / −42 µs |

A is worse in **all four cells**. The target kernel `mvr_q4_k` is mixed (±23…+46 µs, sign flips
with column count — the sweep's +3.85 % was warm-screening, and cold streaming did not keep it),
and A's real damage is the ride-along: `mv_q8_0` (the skeleton family on the global wave64)
regressed +109…+132 µs/round, dwarfing anything the dedup gave back. B isolates that: without the
wave, `mv_q8_0` is flat (±8…−77 µs) and the round wall is mixed (−0.45/+0.74/−1.07/+0.30 %) — no
consistent lever in either direction. The `moe_combine`/`swiglu` label spans shifted hugely under
both arms (998→681/445 µs); scheduling/attribution artifacts of the round wall moving, not real
family wins — the round wall is the truth, and it says no.

**Verdict: exp_down closes as a measured negative.** The routed-family knob space is exhausted at
this depth: dedup+rpg128 bit-exact but no endpoint lever, and the wave64 ride-along actively costs.
Against the shipped `slots, wg256, rpg64, wave32`. Fourth measured negative of the session (MV_COLZ,
GDN_CONV_BA, 256x2, exp_down) and one shipped win (the mvd8 retune) — the endpoint referee earned
its keep. Step 12 also confirmed the retune's default wiring end-to-end without any env: GDN-out
rows 11.24/11.56/11.95 µs (1–3 col), `window_vs_steps` 0 differing at F16 and Q8_0.

### R3 step 1 + 2 ran the same evening (host-only): the tree's headroom re-measured, its cost priced, and the `alt2` log shipped

The day's spec-2 round logs re-measured O1's conversion on the current build (`tree-position.py`,
four workload classes): 46.6 % / 56.1 % of position-1 rejections land on the head's own second
candidate → **+2.15 % / +3.09 % committed tokens/round** for a `[id, d1, d1', d2]` window — the
O1 shape, and Sequoia's 0/10 rescue failure mode is absent on this drafter. Position 2 is a second
pool (5–6 % of rounds, draft-2 margin weaker than draft 1's in ~75 % of them) but was unpriceable:
the log carried no `alt2`. **The host half shipped**: `alt2`/`rej2` round-log fields (the head
kernel already computed the second candidate at every position — only position 1 was booked),
`check_log` rules, and the tool reports the pos-2 conversion on new logs. Full numbers and the
cost model in `patches/draft-tree-r3.md`.

Step 2 priced the width from the O2 per-window log and I2's endpoint table: unique experts grow
≈ +33 % per column (510 → 677 → 934, expert bytes 0.9 → 1.2 → 1.65 ms at the ceiling — LoopSeer's
budget lock satisfied at 4 columns), but the wall marginal per column (+680 / +1600 µs) is
compute, not bytes; and I2 already measured the 4-column chain's endpoint price (+5.6 / +4.0 %
long-form, **−4.1 % on patch replies** via acceptance collapse). The tree's `d1'` column is the
shape that avoids the collapse — it converts without d2/d3 acceptance, at the same width.
Decision shape: GO for a 4-column tree gated per class, long-form code first; TreeWY + per-branch
GDN commit is the build, gated by `spec_equals_plain` + `window_vs_steps` at every shipped width.

### R3 step 14: O1 reproduced to the unit, the wide tree priced out — the 4-column tree is the build

The O1-shaped run on the `alt2` build (step 14, `~/card-20261219/r3.*`) reproduced O1's number
exactly — 3508 rounds, 699 position-1 rejections (19.9 %), 303 conversions (43.3 %) → **+3.54 %**
committed tokens/round — card-verifying the `alt1`/`rej1` fields and the log-only change (no hash
mismatches, `check_log` green, tok/s inside the baseline band). The new `alt2`/`rej2` fields
priced position 2 for the first time: 308 pos-2 rounds (8.8 %), 120 conversions (39.0 %) →
**+1.40 %** more tokens/round for the wide `[id, d1, d1', d2, d2']` tree. The wide tree is
**priced out** — +1.40 % of tokens does not buy one more column at the +0.7…+1.6 ms wall
marginal. **The build target is the 4-column tree `[id, d1, d1', d2]`**, per-class gated (I2's
depth-3 table prices the width: +5.6/+4.0 % long-form, −4.1 % patch replies), long-form code
first; TreeWY + per-branch GDN commit behind `--spec-tree`, default off. Full record in
`patches/draft-tree-r3.md`.

# PROGRESS — 2026-12-21 session: twenty-eighth web pass, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The twenty-eighth pass ran after the
twenty-seventh pass's sources (~10:25 UTC 12-21): the llama.cpp issue and PR lists updated
in-window, the Strata / stew675 / IdioticRemi / sinference commit APIs, the `qwen4exp` repo search,
the HF model searches (DSpine2 and Qwen4-35B-A3B), two arXiv queries (both empty), the HF
daily-papers API (no hit), four DDG sweeps and two full reads (the GB10 runtime note and the
in-window llama.cpp bodies). Findings are written to `docs/IDEAS.md` as the twenty-eighth pass
(items 164–169); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **PR #35400** (HIP kv_rows flash attention on RDNA3/4, the #33992 follow-up) — the sparse-row
  gather is MAD's own `attn_sparse.comp` / `xp_attn_topk` path and selection is the only path, not a
  rejected optimization; wrong backend, nothing transfers. Item 164.
- **PR #34869** (`MADV_POPULATE_READ` for the mmap load, Qwen4-35B-A3B load 10 → 3 min on a 24 GB
  system) — a memory-constrained load-path fix; MAD is VRAM-resident and load time is not the goal.
  Item 165.
- **The 11:04 UTC close batch** — #33885 (PLE history across M-RoPE ubatches) and #33886 (indexer
  Q/K rotation vs context-shifted quantized K) cross-checked against the tree this session: MAD's
  `pf_ple` advances the PLE conv history in place per chunk and packs from the real token sequence
  (no cache-reconstructed history path), the indexer rotation is contracted into the projections
  (TODO J2/J3), the indexer keys are F16 at every `--kv`, and MAD does not context-shift (it parks).
  Both bug classes are already absent. Item 166 — the session's code cross-check.
- **IS #31509** (all-NaN logits on a 680M, gone with the integer dot product disabled) — the IDP-NaN
  class on RADV joins the `nan_check.comp` triage notes; different GPU generation and model.
  Item 167.
- **The GB10 runtime note** (full read) — vLLM FP8 on GB10 at 52.5 tok/s single request; its
  DFlash2 row (+29/+42 % code/structured, −9 to −18 % structured-vs-one-token-MTP) is the **second
  independent confirmation** that DFlash2's gains are card-specific and MAD's replay verdict
  (`bench/DFLASH2-FINDINGS.md`) stands, and the **ninth** statement of the drafter-contention
  premise. Item 168.
- **Nulls** — every standing item stands (items 42, 94, 111, 137, 152, 158, 159's families);
  **DSpine2 still has no GGUF** (only the tencent original, an MLX and an NVFP4 conversion), so
  item 158's lead remains un-buildable until a conversion exists. Item 169.

Nothing in the window was safe to write into the engine: no new shippable lever, the plan stands
unchanged (**R3 tree → S5(c)**), and no risky idea needed a new `patches/` file. No GPU touched,
the serving route stayed up, the engine never ran with a model (the card cycles inside the window
belong to the concurrent AR2/AR3 session).

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are
the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked
`bench/results/card-cycle-*` dirs and `heat.json`. The one red gate is `cargo fmt --check` on the
concurrent session's untracked `crates/engine/tests/arex2_mtp.rs` (one diff at line 213) — left
untouched, it is that session's to format before its own commit. The push carries the pre-existing
local commit `1d5795c` (AR2 server integration, its own `./check.sh ALL OK` record) alongside.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; I2 parked pending its A/B; item 96's QSA short-prefix
  bypass ahead of R3 only if S5(c) shows the short-context indexer share.
- Item 158 (DSpine2) keeps its cheap first step: a CPU reference of `Qwen4DSpine2DraftModel`
  replayed through `examples/dflash_taps` / `examples/dflash_replay` — but no GGUF exists yet, so
  the GPU path stays conversion-first.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.# PROGRESS — 2026-12-21 session: twenty-ninth web pass, the arXiv API reopens, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The twenty-ninth pass ran after the
twenty-eighth pass's sources (~12:25 UTC 12-21): the llama.cpp PR list (updated 13:22 UTC), the
standing commit/PR APIs (Niko1221/Strata, stew675, IdioticRemi, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search, the HF `DSpine2`
model search, the arXiv API, two DDG sweeps and two full reads (the Junie local post, the 8 GB
RTX 2060 post). Findings are written to `docs/IDEAS.md` as the twenty-ninth pass (items 170–178);
the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **LuckySpec** (arXiv 2612.19204) — window-aware expert pruning for spec decoding on sparse MoE.
  Cross-checked against the tree: its zero-marginal-cost reuse half is **already built in MAD**
  (`MVR_DEDUP` in `matvec/rows.rs`, distinct-experts booking in `decode/experts.rs`,
  `spec/stats.rs`), and its prune half (renormalized logits, relaxed acceptance) violates the
  exactness rule like item 14's MoE-Spec. Its L4 gains are PCIe-miss-driven; MAD is VRAM-resident.
  The **tenth** statement of the unique-experts-per-window premise and the first on this exact
  model — R3's gate must count unique experts per window, not just tokens/round. Item 170.
- **MappedAttention** (arXiv 2612.30315) — virtual-page router; the router scan is 32.3 % of a
  decode step at 1M tokens *at batch 32*, premises MAD does not share at BS=1/128K. Recorded as
  the candidate follow-up design for S5(c) if the 128K indexer share shows up. Item 171.
- **The H100 deployment analysis** (arXiv 2612.17856) — three independent confirmations of standing
  decisions: depth 2 over depth 3 ("three draft tokens not faster than two in any cell"), q8-class
  KV over finer KV quantisation, and the MTP-drafter value MAD banks. Item 172.
- **llama.cpp PR #35200** (ngram-tree/suffix/skipgram model-free drafters) — the PR's own
  measurements show no gain over `ngram-simple`; MAD's `--suffix auto` (Z6) is the stronger form
  beside the MTP drafter. Item 173. **PR #34174** (`--kv-offload-dir`) — the tiered-cache family
  MAD already ships (T2). Item 174. **PR #35403** (Vulkan TOP_K misalignment fallback) — a
  multi-backend-scheduler correctness class with no surface in MAD's single-backend design. Item 175.
- **The two DDG full reads** (Junie expert-cache post, 8 GB RTX 2060 post) — the under-VRAM
  residency family priced from the NVIDIA side; every trick buys expert residency MAD already has
  in full; the `--v turbo4` class is the X-parked int4-KV family. Items 176–177.
- **The arXiv API's three-pass empty run is broken** — `all:"Qwen4-35B-A3B"` returned five
  on-model entries this pass; item 148's miss-rate note is retired and the query goes back on the
  standing source list. Nulls on every standing repo (items 137/94/42/111/158 stand); DSpine2
  still has no GGUF. Item 178.

Nothing in the window was safe to write into the engine: the one idea with MAD-shaped halves
(LuckySpec) is half already built and half exactness-forbidden, so no `patches/` file was added
either. The plan stands unchanged (**R3 tree → S5(c)**), sharpened by items 170–171. No GPU
touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only (`docs/IDEAS.md`,
`docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are the concurrent
AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked `bench/results/card-cycle-*`
dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; R3's gate now explicitly counts unique experts per
  window (item 170); S5(c)'s follow-up candidate is MappedAttention-style virtual pages (item 171).
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.
# PROGRESS — 2026-12-21 session: thirtieth web pass — SoloSpec's LoRA self-drafter priced, the expert-ids hardening class closes against MAD's own router, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirtieth pass ran after the
twenty-ninth pass's sources (~13:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35411–#35420, #35316, #35005, #35223, #35043 and the rest of the in-window batch), the standing
commit/PR APIs (Niko1221/Strata, stew675, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt,
cennac/Strata-rdna3), the `qwen4exp` repo search, the HF `DSpine2` model search, the arXiv API,
the HF daily papers, three DDG sweeps and two full reads (the SoloSpec PR + arXiv abstract, the
RTX 3060 post). Findings are written to `docs/IDEAS.md` as the thirtieth pass (items 179–185);
the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **SoloSpec** (llama.cpp PR #35316 + arXiv 2612.23239, NVIDIA) — a frozen AR model as its own
  drafter via an attention LoRA; one-pass bidirectional block drafting, causal verification
  preserves the distribution; 1.60× aggregate on Muse Glimmer 1.5-30B (53.5 → 85.8 tok/s), best
  depth 4–5, 224 MiB adapter vs DFlash2's 2,822 MiB. MAD's in-file MTP block is **already the
  shipped form of self-drafting** (same weights file, verified before output — the exactness rule
  SoloSpec's paper states is MAD's standing rule). The adapter is the blocker: none exists for
  Qwen4-35B-A3B (the PR's is Glimmer-only), and the VRAM-saving framing is n/a for a
  VRAM-resident engine. Item 179.
- **The ggml hardening batch** (IS #35412–#35420) — the one idea with surface adjacency is #35415
  (`ggml_mul_mat_id` does not bound-check expert ids). Cross-checked against the tree: expert ids
  cannot leave 0..255 in MAD — they are produced by MAD's own router (`moe_route.glsl`, thread
  *i* = expert *i*, top-8 by thread-index selection over 256 logits), the `MAD_MOE_K` sentinel is
  checked before `collect_slots`, and the host helpers skip out-of-range ids
  (`decode/experts.rs`). **The class is already closed by construction.** Item 180.
- **PR #35005** (SYCL chunked GDN prefill, +5–8 % PP on a B60, decode flat, F32→F16 downgrade
  flagged WIP) — the mechanism is MAD's own (`pf_gdn_conv`/`pf_gdn_delta` over the 64-padded
  chunked trunk), the backend is wrong, prefill is not the 600 bottleneck, and the F16 downgrade
  is what MAD's KL gates forbid. Item 181.
- **IS #35411** (`lcp` checkpoint eviction for agentic sessions, −5 to −24.5 % processed prompt
  tokens) — the cache-reuse/capacity family MAD's prompt cache + DC-section + T2 tiered K/V
  already covers; prefill-side, not a decode-round lever. Item 182. **IS #35043** keeps the
  kv_rows fallback failure mode alive upstream — a mode MAD has no surface for (the selection
  path is the only path); item 183 is the third pricing of the mechanism MAD ships.
- **The DDG pricing pair** — the RTX 3060 hit-rate post (decode = expert-cache hit-rate number,
  MTP +25.7 % "costs no quality, because drafted tokens are verified" — MAD's exactness rule from
  the ecosystem side) and the AMD day-0 Ryzen AI Max article price the residency family from
  below/aside; MAD is VRAM-resident and has no hit-rate cliff. Item 184.
- **Nulls**: every standing item stands (137/94/42/111/158/162); the arXiv API is empty again
  after its one-pass reopening (item 178's note becomes "flaky", the query stays on the list);
  **DSpine2 still has no GGUF** (the NVFP4-Infernix conversion updated in-window 05:46 but is
  still NVFP4). Item 185.

Nothing in the window was safe to write into the engine: the one idea with a drafter shape
(SoloSpec) needs a trained adapter that does not exist for this model, the one idea with a
correctness shape (#35415) is already closed by MAD's own router, and the one idea with a prefill
shape (#35005) is MAD's own mechanism on the wrong backend. No `patches/` file was needed either.
**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round; nothing in this window reaches that band on this card) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are
the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked
`bench/results/card-cycle-*` dirs, `heat.json` and the zip files.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; item 170's unique-experts-per-window gate counts
  stay with R3; item 171's virtual-page design stays S5(c)'s follow-up candidate.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet. Item 179 (SoloSpec) would need
  a trained Qwen4 adapter before it could even be replayed through the DF3 instrument.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.

# PROGRESS — 2026-12-21 session: thirty-first web pass — the hot/cold expert-precision request prices the conversion-side quant family, #34261's idle-group mat-vec fix names this exact model and cross-checks as MAD's own skeleton, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-first pass ran after the
thirtieth pass's sources (~14:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35424, #35423, #35422, #35421, #35406, #35384, #35383, #35371, #35358, #35284, #28777 and the
rest of the in-window batch), the full read of PR #34261 (merged 12-16, surfaced by the 12-17
beyondthe.news dossier), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo
search, the HF `DSpine2` model search, the arXiv API (0 bytes — flaky again), the HF daily papers
(50 entries) and three DDG sweeps (one empty). Findings are written to `docs/IDEAS.md` as the
thirty-first pass (items 186–190); the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **IS #35422** (in-window 14:32) — a mixed-precision **hot/cold MoE expert quantization pool**:
  split `ffn_*_exps` into hot and cold parts, keep fired experts at higher precision, compress the
  rest, run both pools concurrently. Conversion-side against the **protected UD-IQ4_XS file**
  (QM01's protect rule is the only re-quant route), a KL-gate class like the X box's int4-KV line,
  and a size/quality lever rather than a decode-round lever — MAD is VRAM-resident, so there is no
  miss path that would reward compressing cold experts. Item 186.
- **PR #34261** (merged 12-16, full read) — the Vulkan idle-thread-group fix for small-K K-quant
  mat-vec, and it **names this exact model**: Qwen4-35B-A3B's expert down projection at K = 512 and
  its hyper-connection projections at K = 256. Cross-checked against the tree: MAD's matvec
  skeleton (`kernels/inc/matvec.glsl`) inverts the geometry — LPR lanes cooperate on one row and
  are chosen ≤ units per row, VLPR virtual lanes (K5) and the COLZ column grid cover the
  small-row/small-K shapes, and the host picks the parameters per matrix (`matvec.rs`). The
  idle-thread class is **addressed by construction** — the same verdict shape as item 161's
  #33992/#33993. Item 187.
- **The in-window batch** — #35371 (DFlash2 copies), #35383/#35384 (mapped/pinned K/V), #35406/
  #35421 (ggml-alloc reuse), the UI pair, #28777, #35284 and the CPU-quant cluster — four more
  pricings of families the ledger already closed (DFlash2, residency, ggml-hardening, CPU-quant).
  Item 188.
- **The DDG trio** — the item-184 pair re-priced with no new numbers, the edenai per-token-vs-task
  post as cloud-side pricing, and **Apex-Qwen4-35B-A3B** (a BF16 post-training with a re-aligned
  DFlash 2 drafter) as the second independent DFlash2 attempt after the GB10 note — MAD's replay
  verdict stands without a new run. Item 189.
- **Nulls**: every standing item stands (137/94/42/111/158); the arXiv API returned 0 bytes (the
  flakiness note of item 185 stands, the query stays on the list); **DSpine2 still has no GGUF**
  (item 158's conversion-first note stands). Item 190.

Nothing in the window was safe to write into the engine: the one idea with a quant shape (#35422)
is conversion-side against a protected file, the one idea with a kernel shape (#34261) is MAD's
own parameterized skeleton, and the rest is closed-family pricing. No `patches/` file was needed —
there is no design to draft for a mechanism MAD already carries. **The 600 goal's arithmetic stands
as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent
AR3 session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth pass did). The
commit is docs-only (`docs/IDEAS.md`,
`docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are the concurrent
AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked `bench/results/*` dirs and
`heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.
# PROGRESS — 2026-12-21 session: thirty-second web pass — the RDNA4 MMVQ batch cap and the RDNA-HIP moe-cache ops price the cross-arch and residency families from the gfx1201 side, the closed adaptive-MTP-depth PR corroborates MAD's depth-2 config, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-second pass ran after the
thirty-first pass's sources (~15:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35430, #35432, #35431, #35429, #35428, #35427, #35426, #35244, #35354, #33402, #35063, #35189,
#35331, #35424, #35423 and the rest of the in-window batch), four full reads (the bodies of #35430,
#35432, #35189 and #27210), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo
search, the HF `DSpine2` model search, the arXiv API (0 bytes — third consecutive flake), the HF
daily papers (50 entries) and five DDG sweeps (three empty, two with hits). Findings are written to
`docs/IDEAS.md` as the thirty-second pass (items 191–196); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **PR #35430** (open, in-window) — the RDNA4 **MMVQ dense batch cap** (columns 5..8 faster on MMQ
  than MMVQ at batch > 4 on gfx1201, +9.6 % on a 6-slot aggregate): MAD has **no MMVQ surface**
  (crate-wide grep this pass) and is gfx1100; the batch-crossover class is a knob MAD's host already
  picks per matrix by measurement (`matvec.rs`'s LPR/VLPR/COLZ, item 187's skeleton). Item 191.
- **PR #35432** (open, in-window) — **moe-cache in-graph ops on RDNA HIP** (gfx1201): the
  moe-cache family exists because a 16 GiB card pays misses; MAD is VRAM-resident by design — there
  is no victim/prefetch decision to make in-graph. Item 192.
- **PR #35189** (open, in-window) — **DFlash draft-context fitting**, naming this exact model's
  drafter-OOM on an RTX 4090: two closed families in one PR (DFlash2 — MAD's replay verdict stands,
  items 154/179/189; fit/residency — MAD has no partial-offload path to measure). MAD's drafter is
  the in-file MTP block and cannot OOM beside the trunk. Item 193.
- **PR #27210** (closed unmerged, in-window) — the **adaptive MTP draft-depth** state machine: the
  class MAD built and closed by measurement (`--spec-adaptive`, I1; S3 — oracle headroom is not
  predictable from decision-time signals), and its own "depth 2–3 is close to optimal" finding
  corroborates MAD's shipped depth-2 config from the upstream side. Item 194.
- **The pricing pair** — the llamaperf 7900 XT user benchmark of Qwen4-35B-A3B (6,187.78 prefill /
  125.83 decode) and the Unsloth card's cached XTX title (2.5k / 86–147, embedding table in DDR4;
  the live page says its benchmark table is "being finalized", flagged as a snippet) — vanilla
  llama.cpp on this card class from below, the same spread items 159/184 started; MAD's lead is the
  engine work the records already account for. Item 195.
- **Nulls**: the arXiv API returned 0 bytes a third time (the flakiness note stands), three of five
  DDG sweeps empty, every standing repo unchanged (137/94/42/111), **DSpine2 still has no GGUF**
  (item 158's conversion-first note stands), the HF papers' 50 entries carry no relevant hit, and
  the batch sweeps (#35431 CUDA, #35429 loader UX, #35244 CI, #35354 converter, the UI/chat/Metal/
  CANN/RPC/CPU clusters) transfer nothing. Item 196.

Nothing in the window was safe to write into the engine: the two RDNA-side PRs price families MAD
does not have (MMVQ, moe-cache), the DFlash-fit PR re-prices a family MAD's replay closed, the
adaptive-MTP PR corroborates a closure MAD already measured, and the pricing pair is ecosystem
evidence. No `patches/` file was needed — there is no design to draft for a mechanism MAD already
carries or a family it does not need. **The 600 goal's arithmetic stands as item 162 priced it**
(≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**).
No GPU touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent AR3
session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth and thirty-first passes
did). The commit is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's
uncommitted engine edits are the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do
the untracked `bench/results/*` dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the third 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's; its
  gates and commit are not part of this session.

# PROGRESS — 2026-12-21 session: thirty-third web pass — the qwen4exp hc/delta-net fusion FR (#34187) prices the fusion family against MAD's own fused hc and GDN kernels from the RDNA3 side (+11–16 % tg128 externally), the LiteTree series (#35096) lands an external per-branch recurrent-state commit shape for the R3 plan, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-third pass ran after the
thirty-second pass's sources (~16:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#34187, #35096, #33745, #35442, #35443, #35434, the OpenCL view cluster, #35147, #35039, #34425,
#26291, #35440, #34309, #35433, #35438, #35428, #35283, #27428, #33871, #33743, #34862, #35389 and
the rest of the in-window batch), the full read of #34187 including all eight comments (the RX 580
reproduction, the sigmaSd power-profile note, the 780M KLD check, the one-token-per-step KLD table,
the 12-13 re-measure, the 12-20 `fast`-branch roll-up and the in-window Intel iGPU comment), the
#35096 and #33745 bodies, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3), the `qwen4exp` repo search,
the HF `DSpine2` model search, the arXiv API (0 bytes — fourth consecutive flake), the HF daily
papers (50 entries) and two DDG sweeps (one with hits, one empty). Findings are written to
`docs/IDEAS.md` as the thirty-third pass (items 197–201); the previous session's report moved to
`docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **IS #34187** (updated in-window 17:01, full thread read) — fuse the qwen4exp hyper-connection
  mix and the delta-net prologue on Vulkan: the sigmaSd `fast` branch's five fusions measure
  **+11–16 % tg128 on this exact model** across three cards (RX 7600 XT, 780M iGPU, Intel Xe-LP
  iGPU), with the one-token-per-step KLD table settling that the logit-moving fusions sit at the
  same distance from a CPU reference as master's own existing fusions. Cross-checked against the
  tree: MAD **already ships the two fusions that matter** — `kernels/inc/hc_up.glsl` is the fused
  HC mixer part B (residual add + W_up GEMV + gated mix + inject in one dispatch) with the
  per-format fused `hc_up_*`/`hc_down_*` variants, and `kernels/gdn_delta.comp` runs state in place
  with the beta/softplus/decay prologue inside the scan. The external numbers are the strongest
  pricing yet of the fusion family on this card family and they raise the open GDN-fusion patch's
  (item 6, `patches/gdn-fusion-strata-0007.md`) expected value — without changing the plan. Item 197.
- **PR #35096** (LiteTree series 2/4, updated in-window) — CPU tree drafting/verification for
  Nemotron-H with explicit parent indices and **snapshot slots for per-branch recurrent-state
  commit**: an external reference for the per-branch GDN-commit mechanism MAD's open R3 tree plan
  is blocked on (different model, CPU step, one slot). It joins the R3 design's reference list;
  nothing reopens. Item 198.
- **PR #33745** (closed unmerged 12-19, updated in-window) — Vulkan fused MoE expert kernels
  (gate+up GLU, down+expert-sum), +5.6 % geomean on an RTX 5090: the fusion family again, carried
  by MAD already (`gemm_expgu`/`gemm_exps`, the fused quant GEMVs, `moe_combine`). Item 199.
- **The in-window batch** — SWA KV types (#35442, no SWA surface in MAD), the SYCL/Metal/OpenCL
  surfaces (#35443, #35433, #35439/#35441/#35437/#35435), the upstream Vulkan bug classes (#35434,
  #35147), the ggml-hardening/graph-reuse family (#35039, item 188), the CPU/RPC/loader clusters
  (#34425, #26291, #34862), the server-hardening and chat-parser surfaces (#35440, #34309, #35428,
  #35283), the multi-GPU and CUDA eval bugs (#27428, #33871), the Qwen4 template request (#33743 —
  MAD serves through its own route), the power note (#35438) and the residency re-pricing (#35389).
  Nothing touches the decode round or MAD's surface. Item 200.
- **Nulls**: every standing repo unchanged (137/94/42/111), the arXiv API returned 0 bytes a fourth
  time (the query stays on the source list), the HF papers' 50 entries carry one irrelevant hit,
  **DSpine2 still has no GGUF** (item 158's conversion-first note stands), and the DDG hits are all
  the under-VRAM/NVIDIA pricing band (5090/4070 SUPER/3060/Blackwell — no lever MAD lacks, the same
  spread items 159/184/195 priced). Item 201.

Nothing in the window was safe to write into the engine: the window's headline fusion FR prices a
family MAD already carries on the decode side, the LiteTree series is a design reference for the
open R3 plan rather than a lever, and the rest is closed-family pricing. No `patches/` file was
needed — there is no design to draft for a mechanism MAD already carries. **The 600 goal's
arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan
stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine
never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass; the one red fmt gate is the concurrent AR3
session's untracked `arex2_mtp.rs`, left untouched (as the twenty-eighth, thirtieth and
thirty-second passes did). The commit is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`, this
file); the working tree's uncommitted engine edits are the concurrent AR3 session's MTP-sidecar WIP
and stay out of it, as do the untracked `bench/results/*` dirs and `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; item 198's LiteTree snapshot-slot commit shape joins
  the R3 design's external-reference list.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the fourth 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's; its
  gates and commit are not part of this session.# PROGRESS — 2026-12-21 session: thirty-fifth web pass — the Vulkan FP8-KV FA PR prices the KV-quant family with no gain on MAD's card class, the ngram-mod tag check and the hybrid-checkpoint server fix close against MAD's exactness rule and own-server design, GDN-2 and the quivent MTP notebook land as architecture-side and R3-corroborating reads, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-fifth pass ran after the
thirty-fourth pass's sources (~18:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35447, #35446, #35445, #35443, #35439, #35384, #35377, #35020, #34105, #33856, #33394, #32486,
#30715, #25592, #21452, #12557), the full read of the three bodies that could matter (#35377,
#33856, #25592), the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3,
Sikianri/qwen4-35b-a3b-rdna3), the `qwen4exp` repo search, the HF `DSpine2` model search, the
arXiv API (0 bytes — sixth consecutive flake) with a direct fetch of the GDN-2 abstract page, the
quivent/qwen-mtp-research README, the HF daily papers (50 entries) and three DDG sweeps. Findings
are written to `docs/IDEAS.md` as the thirty-fifth pass (items 207–210).

## Result: no crate code changed, by design

- **PR #35377** (Vulkan FP8 KV Flash Attention, full body read) — the PR's own structure prices it
  against MAD twice over: on devices without native FP8 hardware (MAD's RX 7900 XTX, gfx1100) it
  converts to fp16 and runs the existing fp16 FA shaders — zero decode gain — and the native-FP8
  branch (R9700 table: tg64 at 32768 cache 55.7→67.7 tok/s) carries the body's own accuracy cost,
  which the KL-gate rule forbids on top. The KV-quant family stays closed (item 11, X). Item 207.
- **#33856 and #25592** (full bodies read) — the ngram-mod 32-bit tag check is redundant under
  MAD's verify-every-draft exactness rule (a wrong link costs one rejected round, and item 184
  already priced the model-free ngram class); the hybrid/recurrent checkpoint fix is the
  llama.cpp server/session surface, and MAD serves its own batch-1 route without context-shifting.
  Item 208.
- **GDN-2 (arXiv 2605.22791) and quivent/qwen-mtp-research** — GDN-2's channel-wise erase/write
  gates and chunkwise WY are architecture/training-side; the parked WY item (5) is about a
  bit-exact scan of the shipped form. The quivent notebook (Qwen3.5-27B, last push 2026-08-11,
  pre-fix measurements invalidated by its own cache bug) corroborates the R3 tree shape from the
  outside — tree-fork verify, per-branch `id_last`, rollback batching — and joins the R3
  reference list next to LiteTree (item 198); nothing reopens. Item 209.
- **The batch and the nulls** — the SYCL/Metal/OpenCL/tooling/hardening carry-overs price as
  items 200/205; the three DDG sweeps are the under-VRAM pricing band, GDN-2 and the MTP-docs
  band; arXiv 0 bytes a sixth time (the direct abstract fetch worked, the query stays), DSpine2
  still GGUF-less, `qwen4exp` still urakozz-topped, every standing repo unchanged. Item 210.

Nothing in the window was safe to write into the engine: the two full-read PRs price closed
families against MAD's own structure, the checkpoint fix is a surface MAD does not have, and the
two design reads are context and R3 corroboration. No `patches/` file was needed — there is no
design to draft for a mechanism MAD already carries or a family the records closed. **The 600
goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms round) and
the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the
engine never ran with a model.

## Gates and git

`cargo check --workspace` run on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) run; the working tree's uncommitted engine edits
are the concurrent AR3 session's MTP-sidecar WIP and stay out of this docs-only commit
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file), as do the untracked `bench/results/*` dirs,
`heat.json` and the rest of the WIP.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; item 209's quivent tree/rollback variants join the
  R3 design's external-reference list.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the sixth 0-byte answer; retry next pass.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.


# PROGRESS — 2026-12-21 session: thirty-sixth web pass — scoria, a second from-scratch engine for exactly this model on exactly this card, prices below MAD's band (MTP 190-290 vs 310-340) with every mechanism in a closed family (prefill-side WMMA built, decode WMMA measured row-waste, T2 tiered cache, depth-2 MTP, protected UD-IQ4_XS), the two Dec-18 spec-decode papers price the separate-draft and fixed-shape families against MAD's single fused round and batch-1 design, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-sixth pass ran after the
thirty-fifth pass's sources (~19:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35455, #35421, #35454, #35453, #35431, #35020, #35451, #35450, #32758, #35452, #28777, #35430,
#33375, #35031, #33646, #31968, #35449, #35432, #33475, #35448, #34961, #31509 and the
just-pre-window tail), four full reads plus the #32758/#35452 bodies and the #31509 comment tail,
**the scoria.wzh.ng site (full read) and the thiefyzheng/scoria repo API**, the standing
commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3), the `qwen4exp`
repo search (after one rate-limit retry), the HF `DSpine2` search, the arXiv API (0 bytes —
seventh consecutive flake) with the direct `cs.DC/recent` listing read and the two speculative-
decoding abstracts fetched direct, the HF daily papers (50 entries) and two DDG sweeps. Findings
are written to `docs/IDEAS.md` as the thirty-sixth pass (items 211–214).

## Result: no crate code changed, by design

- **scoria** (`thiefyzheng/scoria`, v0.2.2, MIT, created 12-09, last push 12-15 23:17 UTC) — a
  from-scratch C++/HIP engine "built specifically for RDNA 3's `v_wmma_f32_16x16x16_f16` and 96
  MiB Infinity Cache" for exactly this model on exactly MAD's card: plain decode ~163/174, MTP
  `--mtp 3` ~209 bench (190–290), prefill 5,760 @ 8K / 3,782 @ 250K, 1M-context decode 74.8
  tok/s bit-exact via host-RAM QSA KV streaming with a direct-mapped hot-group cache, and a 5.31
  bpw IQ5_KS/IQ5_K default pack (code KLD −13 % vs UD-Q4_K_XL). The decode prices **below MAD's
  measured 310–340**, and every mechanism is a closed family: MAD's WMMA surface is built on the
  prefill side (B1/F6/B3) with the decode side measured against it ("WMMA wastes 12 of 16 rows at
  ≤ 4 columns", C5), the conversion packs hit the protected UD-IQ4_XS file (item 186), the KV
  streaming is the T2 tiered cache MAD ships (item 11), the MTP-expert VRAM borrow during prefill
  is the drafter-contention premise the DFlash2 replay verdicts priced, and `--mtp 3` is the
  depth class S3 closed (item 10). Item 211 — recorded as a new standing competitor; no code.
- **The two Dec-18 spec-decoding papers** (Spec-MK, arXiv 2612.30452; Padding-Aware Adaptive,
  arXiv 2612.31105, abstracts direct after the API's seventh 0-byte answer): Spec-MK fuses draft
  + verify + acceptance + KV correction into one persistent MegaKernel on a B200 with a
  separate EAGLE3 draft model (1.24–1.33×) — MAD's drafter is the in-file MTP block inside the
  single fused round, so there is no separate draft work to overlap; its prearranged fallback
  chain joins the R3 external-reference list next to LiteTree (item 198) and the quivent
  notebook (item 209). Padding-Aware reuses fixed-shape padding positions for verification on an
  H200 batch server — MAD is batch-1 (item 153) and the acceptance-predictive depth control is
  the S3-closed decision-time class. Item 212; no code.
- **The in-window batch**: the ggml-alloc broadcast pair (#35455/#35421, item 188's family), the
  CUDA dp4a/copy fixes (#35431/#35454), the quantize/convert tooling (#35449/#35450), TiDAR for
  Zaya 1.5 (#35031 — different model, speculation family closed at M1/R3), the HIP DPP warp-reduce
  (#33375 — the author's own "gains are small or even none", CDNA wave64 purpose, HIP surface),
  the Vulkan epilogue view fix (#35448 — upstream meta-backend bug class; MAD's kernels are
  parity-gated), the Muse Glimmer DFlash2 crash pair (#35452/#28777 — different model, closed
  DFlash2 family), the THP cache-state option (#32758 — server surface) and the 680M NaN now
  traced to a Mesa ACO `s_waitcnt_depctr` patch on GFX10_3 (#31509 — driver-side, different chip,
  joins the nan_check triage notes). Nothing touches the decode round or MAD's Vulkan surface.
  Item 213; swept.
- **Nulls and standing items**: every standing repo unchanged (Strata top `7c98495` 12-21 16:24 —
  item 202's re-base stands), DSpine2 still GGUF-less (item 158), `qwen4exp` still urakozz-topped
  at 12-21 06:16 (item 111), the arXiv API 0 bytes a seventh time (the direct listing worked and
  yielded item 212), the HF papers' 50 entries irrelevant, and the DDG band the usual consumer /
  under-VRAM pricing plus Basalt (NVIDIA Blackwell, already carried at item 201). Item 214.

No `patches/` file was needed — there is no design to draft for a mechanism MAD already carries,
and nothing in the window proposes a new one. **The 600 goal's arithmetic stands as item 162
priced it** (≈4.7 committed tokens in the 7.8 ms round) and the plan stands unchanged (**R3 tree
→ S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit (the concurrent AR3
session's MTP-sidecar WIP included); the diff is docs-only (`docs/IDEAS.md`, `docs/PROGRESS.md`,
this file), so no crate lint applies to it. The commit stays docs-only; the working tree's
uncommitted engine edits are the concurrent AR3 session's and stay out of it, as do the untracked
`.pi/` dir and `bench/results/*` dirs and the modified `heat.json`.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The standing competitor list gains **scoria v0.2.2** (item 211): track it as pricing, not as a
  lever; its site/repo were quiet since 12-15 23:17 UTC.
- Spec-MK's prearranged fallback chain joins the R3 design's external-reference list (items 198,
  209, 212).
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the seventh 0-byte answer; the direct
  `cs.DC/recent` listing is now a known fallback.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.

# PROGRESS — 2026-12-21 session: thirty-seventh web pass — the OpenCL qwen4exp pair (#35463/#35464) prices the sparse-attention and narrow-batch families against MAD's own shipped designs, the RDNA3 Vulkan coopmat zero-sign bug (#34760) cross-checks as absent by construction in MAD's NONE-guarded f32 attention, the two direct-listing papers are architecture/training-side, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-seventh pass ran after the
thirty-sixth pass's sources (~20:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#28356, #35463, #35464 and the ~55 more), two full reads (#35463, #35464) plus the #34760 and
#28356 bodies, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp, sasasin/sinference,
Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-rdna3,
thiefyzheng/scoria), the `qwen4exp` repo search, the HF `DSpine2` search, the arXiv API (0 bytes —
eighth consecutive flake) with the direct `cs.DC/recent` listing read, two abstracts fetched direct
(2612.31103, 2611.25813), the HF daily papers (50 entries) and three DDG sweeps. Findings are
written to `docs/IDEAS.md` as the thirty-seventh pass (items 215–219).

## Result: no crate code changed, by design

- **The OpenCL qwen4exp pair** (#35463, #35464, both new in-window, both for the same architecture
  MAD serves) — prices closed families against MAD's own designs: #35463's sparse-FA `n_kv_max`
  hint fix (2.67× prefill / 2.30× decode at 32K on Adreno X2-90) is a backend-that-never-implemented-
  sparsity bug class next to MAD's indexer-driven sparse attention as the shipped design, and its
  "gather the visible cells under half the cache" shape is MAD's own indexer gather; #35464's
  narrow-batch GEMM/GEMV routing (the 260-row hyper-connection projections, the 2–8-column verify
  GEMVs, +3.7 % decode from a 4-row q4_K GEMV on a 4-layer test model) re-prices the LPR/VLPR/
  COLZ skeleton and C5's measured 2–4-row verify shape on Adreno's dp4a/coopmat surface, which does
  not transfer to RADV Vulkan wave32. Item 215; no code.
- **The RDNA3 Vulkan coopmat1 zero-sign bug** (#34760) — 1 fp16 ulp output changes on RDNA3/3.5
  when a −inf-masked cell holds a negative V (0 × negative V = −0 in the fp16 P·V accumulator).
  Cross-checked against the tree this pass: MAD's attention never forms a masked P×V product
  (`pf_attn_q8.comp`'s `c0c != NONE ? … : 0.0` guards), its accumulators are f32 (hi/lo split)
  behind MAD_VERIFY's same-bits parity gates — the class is absent by construction and gate-covered.
  It joins the nan_check triage notes. Item 216; no code.
- **The two papers** (2612.31103 joint runtime expert-count/precision on Jetson/Pixel; 2611.25813
  G-MTP for Gemma) — both architecture/training-side: the first is the under-VRAM/offloading family
  plus the S3-closed decision-time controller class on a device class MAD is not (MAD is
  VRAM-resident), the second's "bypass the drafter prefill" premise is the separate-drafter shape
  Spec-MK priced against MAD's single fused round (item 212). Item 217; no code.
- **The in-window batch, nulls and standing items**: the ~55-item batch (#28356 reasoning-budget
  FORCING — server/template surface on a different model, MAD's template crate just re-validated at
  `a9870cc`; #35456 keep-alive; #35362/#34494 fusion pairs; #34291 GCN MMVQ; the CUDA/Metal/SYCL/
  Adreno clusters; the hardening tail) transfers nothing. Nulls: arXiv 0 bytes ×8 (the direct
  listing worked again), DSpine2 still GGUF-less (item 158), `qwen4exp` still urakozz-topped at
  12-21 06:16 (item 111), every standing repo unchanged (Strata `7c98495` 12-21 16:24, scoria
  12-15, the rest as carried), the DDG band the usual pricing (the dual-XTX 127.5/176 multi-card
  case below MAD's single-card band). Item 218/219.

No `patches/` file was needed — nothing in the window proposes a mechanism MAD does not already
carry or close, and the one cross-check (#34760) confirms the tree is immune by construction.
**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**). No GPU touched, the serving route
stayed up, the engine never ran with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, the root `PROGRESS.md`), so no crate lint applies to it. The
commit stays docs-only; the working tree's uncommitted edits (`heat.json`,
`tools/run-qwen4-online-300k.sh`) and the untracked `bench/results/*` / tool dirs stay out of it.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The #34760 zero-sign class stays in the nan_check triage notes (item 216) — if a future RDNA3
  driver change moves MAD's own attention numbers, check signed-zero handling first.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the eighth 0-byte answer; the direct
  `cs.DC/recent` listing is the known fallback (it yielded item 217's papers).
- The OpenCL qwen4exp pair (item 215) is worth re-checking only if llama.cpp ever lands a Vulkan
  sparse-FA equivalent — MAD's sparse path is already the design, not a hint fix.


# PROGRESS — 2026-12-22 session: thirty-eighth web pass — the qwen4exp draft-mtp kpool crash pair (#35474 + #30860) prices the ggml-alloc leaf-input bug class against MAD's own no-ggml MTP path as absent by construction, the in-window batch and the standing sources transfer nothing, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-eighth pass ran after the
thirty-seventh pass's sources (~22:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35475, #35474, #35473, #35472, #35471, #35470, #35469, #35468, #35467, #35466, #35465, #35463,
#35445, #35431, #35332, #35229, #35196, #35189, #35088, #34869, #34823, #34742, #34721, #34534,
#34494, #34450, #34298, #34291, #34187, #33992, #33640, #32764, #31484, #30860, #30185, #28356),
the #35474 full body and the #30860 comment thread (all 8 comments, the last landing in-window),
the #34187 comment tail, the standing commit/PR APIs (Niko1221/Strata, stew675/llama.cpp,
sasasin/sinference, Theblackcat98/rdna3-qwen4-opt, cennac/Strata-rdna3, Sikianri/qwen4-35b-a3b-
rdna3, thiefyzheng/scoria), the `qwen4exp` repo search, the HF `DSpine2` search, the arXiv API
(0 bytes — ninth consecutive flake), the HF daily papers (50 entries) and the DDG sweeps. Findings
are written to `docs/IDEAS.md` as the thirty-eighth pass (items 220–222).

## Result: no crate code changed, by design

- **The qwen4exp draft-mtp kpool crash pair** (#35474 new, #30860 updated in-window) — a new
  root-caused report on the standing startup abort, both in llama.cpp's ggml meta-backend for the
  architecture family MAD serves: `pool_mask` is a leaf-only graph input that grows with the
  pooled-block count while `ggml_gallocr_needs_realloc()` never checks graph leaves, so the stale
  region overruns the adjacent `tokens` input and `get_rows` reads F16 mask data as a token id.
  Cross-checked against the tree this pass: MAD has no ggml at all (the `quant` crate only
  replicates dequantisation bit-exact), its MTP draft is its own single fused round
  (`crates/engine/src/decode/mtp.rs`'s explicit `record`/`record_append` into append-only cache
  cells), and the verify-every-draft exactness rule plus the same-bits parity gates would catch
  any corrupted draft input anyway — the class is absent by construction. It joins the
  ggml-hardening family (items 188/200). Item 220; no code.
- **The in-window batch** — #35475/#35473 (server surfaces), #35472 (SYCL tidy), #35471/#35470/
  #33640/#31484/#30185 (OpenCL Adreno), #35469/#35468/#35467/#34534 (CUDA/HIP), #34823 (ggml-hrx),
  #34742 (the SSD Mamba-2 prefill offload family), #34721/#34291 (the GCN Vulkan surface, priced
  like #34261 at item 191), #34298/#32764 (webgpu), the quantize/config/tool band (#35196/#34450/
  #35229/#35088/#35466/#35465), plus the in-window updates of the already-priced #35463/#35431/
  #35189/#34494/#34869/#34187/#28356 (items 215/213/218/205/197) — transfers nothing. Item 221.
- **The nulls and standing items**: arXiv 0 bytes ×9 (the direct `cs.DC/recent` listing stays the
  known fallback), the HF daily papers' 50 entries carry no relevant hit, DSpine2 still GGUF-less
  (item 158), `qwen4exp` still urakozz-topped at 12-21 06:16 (item 111), every standing repo
  unchanged (Strata `7c98495` 12-21 16:24, stew675 12-20 21:53, sinference #62 of 12-19,
  rdna3-qwen4-opt 12-07, cennac 12-20, Sikianri 12-06, scoria 12-15), the DDG sweeps returned
  nothing new. Item 222.

No `patches/` file was needed — the window's only design-content item (#35474) is a bug class MAD
is immune to by construction, and nothing else proposes a mechanism MAD does not already carry or
close. **The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the
7.8 ms round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in
`patches/draft-tree-r3.md`). No GPU touched, the serving route stayed up, the engine never ran
with a model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file), so no crate lint applies to it. The commit stays
docs-only; the working tree's uncommitted edits (`crates/engine/src/decode/prefill/attn35d.rs`,
`run35d.rs`, `crates/gpu/src/record.rs`, `record/trace.rs`, `heat.json`,
`tools/run-qwen4-online-300k.sh` — the concurrent AR4 long-prompt hang debug session's PF_ATTN_STAGE
/ MAD_SYNC_K instrumentation) and the untracked `bench/results/*` / tool dirs stay out of it.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- The #35474/#30860 pair stays as the ggml-hardening family's qwen4exp draft-mtp instance (item
  220) — if MAD ever grows a shared-input surface, the leaf-growth class is the shape to re-check.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet.
- The arXiv API stays on the source list despite the ninth 0-byte answer; the direct
  `cs.DC/recent` listing is the known fallback.

---

# PROGRESS — 2026-12-22 session: thirty-ninth web pass — the llama.cpp mid-draft stop-cache PR (#32771) prices the stop-boundary family against MAD's own session model: EOG is already cut by the verdict, but a stop-string/disconnect inside an accepted group still books the group's tail into the session — bounded by the checkpoint fallback, fix lands as a patch design, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-ninth pass ran after the
thirty-eighth pass's sources (~00:25 UTC 12-22): the llama.cpp issue/PR list updated in-window
(#35477, #35476, #35475, #35471, #35441, #35439, #35252, #34519, #34465, #33640, #32772, #32771,
#32769, #32768, #32743, #32739, #32737, #32736, #32732, #32710, #32709, #31485, #31484, #30004,
#24348, #24345, #23854, #14635), the #34519/#32771/#35441/#35439/#35477/#32772/#35476 bodies
(full or lead read), the standing commit APIs (Niko1221/Strata, thiefyzheng/scoria), the `qwen4exp`
repo search, the HF `DSpine2` search, the arXiv API (0 bytes — tenth consecutive flake; the direct
`cs.DC` listing returned 0 entries too), the HF daily papers (50 entries) and the DDG sweeps.
Findings are written to `docs/IDEAS.md` as the thirty-ninth pass (items 223–225).

## What the pass found

- **Item 223 — the mid-draft stop-cache parity PR** (#32771): when several draft tokens are
  accepted at once and a stop fires partway through the group, llama.cpp's slot cache keeps the
  whole group. Cross-checked against MAD's tree (`spec/machine/round.rs`, `solo.rs`,
  `machine.rs`, `spec/accept.rs`, `spec/session.rs`, `api/chat/sink.rs`,
  `engine_worker/run.rs`): EOG is already cut by `verdict()`/`tree_verdict()`; a stop-string or
  client disconnect inside an accepted group is not — `self.seq.extend(&taken)` runs before
  `on_tokens`, the sink's stop only sets `cancelled`, and `finish()` books `sess.seq` gated on
  `!cut`, so up to the draft depth unseen tokens land in the session. The damage is bounded (the
  next request's trimmed prompt falls back to the latest checkpoint); the real costs are the stats
  over-count and the MTP-cache consistency of any commit-side trim. The fix changes engine-core
  commit semantics, so it lands as **`patches/mid-draft-stop-trim.md`** (Design A: boundary-aware
  `OnTokens` + boundary checkpoint; Design B: stats-only trim; gates; open questions), listed in
  `patches/README.md`. No tree code.
- **Item 224 — the Vulkan scalar FA head-256 register spill** (#34519): prefill-side, GCN iGPU
  wave64, llama.cpp's generic path; MAD's own gfx1100 wave32 attention family and the item-162
  pricing (prefill is not the 600 bottleneck) close it. Evidence only.
- **Item 225 — the in-window batch and the standing nulls**: #35441/#35439/#35477 (OpenCL Adreno),
  #32772 (KV-buffer decoupling FR — MAD's tiered K/V cache, item 11's family), #35476 (Muse
  Glimmer CUDA eval bug) and the tail: nothing on the decode round. Strata unchanged
  (`7c98495` 12-21 16:24), scoria unchanged (12-15), `qwen4exp` still urakozz-topped (12-21
  06:16), DSpine2 still GGUF-less (item 158), arXiv 0 bytes ×10 + the direct `cs.DC` listing 0
  entries, HF daily papers no relevant hit, DDG re-surfaced only the standing band (items 42/162's
  pricing band).

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs + patch
design (`docs/IDEAS.md`, `docs/PROGRESS.md`, the root `PROGRESS.md`, `patches/
mid-draft-stop-trim.md`, `patches/README.md`), so no crate lint applies to it. The commit stays
out of the working tree's uncommitted edits (the concurrent AR4 session's PF_ATTN_STAGE /
MAD_SYNC_K instrumentation in `crates/engine/src/decode/prefill/attn35d.rs`, `run35d.rs`,
`crates/gpu/src/record.rs`, `record/trace.rs`, plus `CHANGELOG.md`, `README.md`, `docs/server.md`,
`heat.json`, `tools/run-qwen4-online-300k.sh`) and the untracked `bench/results/*` / tool dirs.
The push carries the already-committed LoRA commit `93ba414` (committed to master at 02:18 by the
concurrent session before this pass) with it — master pushes as one line.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)** (`patches/draft-tree-r3.md`).
- `patches/mid-draft-stop-trim.md` stays a design; its first step if ever picked up is answering
  the MTP-rollback-at-an-arbitrary-position question (TODO Q3's append-only cache), and it should
  be sequenced after the R3 box, which touches the same files.
- Next pass: if the arXiv API and the `cs.DC` listing both flake again, try `cs.CL/recent` or the
  API's `lastUpdatedDate` query before writing the source off.

# PROGRESS — 2026-12-22 session: fortieth web pass — two new standing sources land on MAD's own card class (the strata-gfx1100 fork: prefill-only, decode in spread below MAD's band; the Avalon llama.cpp fork: RAM-experts at 151 t/s on a 7900 XT), both price closed families; the in-window llama.cpp batch is the OpenCL/SYCL/Metal/CUDA bands — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fortieth pass ran on the window
≈01:25→02:25 UTC 12-22, after the thirty-ninth pass's sources: the llama.cpp issue/PR list
updated in-window (36 items incl. #35480, #35479, #35478, #35392, #35355, #35175, #35030, #34949,
#30646, #28446 and the in-window updates/closures of the #35441/#35439/#35437/#35435 OpenCL view
pair and #32771/#32772), the #35030/#35355/#35479/#35480/#30646/#35392 bodies, the standing commit
APIs (all unchanged), the `qwen4exp` search (still urakozz-topped), two DDG re-surfaced repos
checked direct, the HF `DSpine2` search (still GGUF-less), the arXiv API (0 bytes — eleventh
flake) with the direct `cs.DC` listing as fallback (worked, ~50 titles, all scheduler/
distributed/MoE-systems), the HF daily papers (no relevant hit) and the DDG sweeps. Findings are
written to `docs/IDEAS.md` as the fortieth pass (items 226–228).

## Result: no engine code changed; two repos join the standing list

- **carrotciallo/strata-gfx1100** (item 226) — a Strata fork tuned for exactly MAD's card class
  (RX 7900 XT, gfx1100, HIP, Qwen4-35B-A3B, 512K context) with PP890 fused-MoE and #8433 GEMM
  prefill kernels: their own bench page shows prefill +30–114 % (PP890 +48 % at 4K) and decode
  unchanged — 206–281 tok/s measured, 147–313 across runs with the drafter's acceptance, below
  MAD's 310–340 XTX band. Prefill-only gains in a family MAD already ships (WMMA prefill,
  B1/F6/B3); prefill is not the 600 bottleneck (item 162).
- **freriadoc/Avalon** (item 226) — an active (665 stars, pushed 12-21) llama.cpp fork for MoE on
  one consumer GPU with experts in host RAM: Qwen4-35B-A3B at 151 tok/s on a 7900 XT / 120 on a
  12 GB RTX 4070. The under-VRAM/offload trade MAD deliberately does not make (VRAM-resident
  experts, items 191/192/204/211); its recent commits are CUDA/server surface.
- **The in-window batch** (item 227) — #35030 (OpenCL KV-shift CPY + fwht index math), #35355
  (SYCL shared-mask FA wrap), #35480 (Metal odd-ne01 row guard), #35479 (Windows CUDA VRAM leak
  after ungraceful exit), #30646 (Adreno narrow-q4_0 trans-weight threshold, pp +275–674 %),
  #35392 (packaging), #35175/#34949 (CUDA Pascal fused-RMSNorm), the tail: nothing on the decode
  round or MAD's Vulkan surface.
- **Nulls and standing items** (item 228) — arXiv API 0 bytes ×11, the direct cs.DC listing
  worked this time; DSpine2 GGUF-less; qwen4exp search unchanged; every standing repo unchanged;
  DDG re-surfaced only the standing band.

## Gates and git

`cargo check --workspace` was run on the working tree before the commit; the diff is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file's root copy), so no crate lint applies to it. The
commit stays out of the working tree's uncommitted edits (the concurrent AR4 session's
PF_ATTN_STAGE / MAD_SYNC_K instrumentation in `crates/engine/src/decode/prefill/attn35d.rs` and
`run35d.rs`, `crates/gpu/src/record.rs`/`record/trace.rs`, `heat.json`,
`tools/run-qwen4-online-300k.sh`, the deleted `server.log`s) and the untracked AR4 debug
scripts/bench dirs. No GPU touched, the serving route stayed up, the engine never ran with a
model.

---

## AR4 close (2026-12-22, later session): the long-prompt fix and the measured verdict

The AREX-2 (`qwen35` dense 27B) PROTOCOL sweep (TODO AR4) is closed. What the day's 18 debug
rounds (2-18) established and what landed:

- **The bug**: chunked prefill lost the card on prompts above ~18.4K tokens (10+ chunks of
  2048). In-process repro: ctx 131072, chunk 2048, prompt 2112 — the 64-token tail chunk hung
  5/5. `RADV_DEBUG=hang` + traces: the command processor stalls mid-command-buffer after a
  coopmat `gemm_f16` dispatch under sustained WMMA load (waves stuck SPI_BUSY); the kernel is
  bounded, addresses in range — a radv 27.0-devel / gfx1100-level wedge, not an engine logic
  bug. Any partway submission boundary fixed it (`MAD_SYNC_K` 512..1, `MAD_SYNC`); narrower
  chunks and other formats did not; `RADV_DEBUG=llvm` still hung (not an ACO bug).
- **The fix** (commit ac44195): `Recorder::set_flush_every(n)` — every n-th dispatch ends the
  command buffer, submits and waits, recording continues in a re-begun buffer; no math change.
  The q35d prefill sets it from `PF_FLUSH_K` (default 512). Landed with the bisection kit:
  `MAD_SYNC_K`/`MAD_SYNC_KN`, `PF_ATTN_STAGE`/`PF_ATTN_LAYER`, `arex2_long_repro.rs`, debug
  scripts 2-18.
- **Validation**: KL gates green after the fix (16/16 argmax, worst KL 4.4e-6 — flush changes
  submission boundaries only); the hanging shape passes; the whole 19483-token file passes
  (10 chunks, 49.9 s); server probes 4×long.txt + ladder 6/6
  (`bench/results/arex2-long-fix1-20261222-035505/`).
- **The verdict** (`bench/results/arex2-bench-20261222-040033/`, seeds 1-5, PROTOCOL sampling):
  plain **38.5-39.4 tok/s** (llama.cpp baseline 21.7-22.4; the ~30 claim beaten), teacher MTP
  **56-63 tok/s inside / 47-57 outside** (baseline 19.7-25.2; the 75-105 claim is NOT met —
  acceptance ~0.68 at depth 2 is the ceiling). Prefill 622-924 tok/s; TTFT ~30 s on 19.5K.
  The 100-200 tok/s ask stays off the table (bandwidth floor for a dense file, `research/14`).

---

## Forty-first web pass, 2026-12-22 (window ≈02:25→03:25 UTC 12-22)

The user asked for a fresh survey against the 600 tok/s goal. The forty-first pass ran on the
window ≈02:25→03:25 UTC 12-22: the llama.cpp issue/PR list updated in-window (40 items incl.
#34298, #35484, #35474, #35470, #35384, #34165, #35483, #33871, #33780, #35481, #35270), the
#35484/#35384/#33871 (all 11 comments)/#35474 (new root-cause comment)/#35270/#34298 bodies, the
standing commit APIs (all unchanged), the `qwen4exp` search (still urakozz-topped), the HF
`DSpine2` search (still GGUF-less), the arXiv API (0 bytes — twelfth flake) with the direct
`cs.DC/recent` listing fallback (worked, 50 titles), the HF daily papers (no relevant hit) and the
DDG sweeps. Findings are in `docs/IDEAS.md` as the forty-first pass (items 229–231).

### Result: no engine code changed; one repo joins the standing list

- **stew675/llama-cpp-rdna-boosts** (item 229) — 625 stars, pushed in-window, a 21-block RDNA patch
  series re-cut weekly onto a pinned llama.cpp base for gfx1100/1150/1151/1200: RDNA FA, MMB
  quantized prefill GEMM, k-quant decode, chunked GDN prefill, MoE host tier, MTP draft depth,
  qwen4exp support, streamed KV, expert store/pool — under a numerics-assurance mantra. Every
  family is already priced on MAD's side (fused MTP round, WMMA prefill, no offload trade); its
  in-flight `wip/kv-window-parity` graph-capture/stage-overlap bug is a third sighting of the
  submission-boundary-sensitive long-GPU-work class (next to AR4's radv wedge and #33871's CUDA
  race). Joins the standing list for the next passes to diff.
- **The qwen4exp CUDA IMA thread** (#33871, item 230) — deepened in-window: drafter triggers, the
  faulting node is the target's SWA `FLASH_ATTN_EXT` MMA f16 kernel, a race keyed on ubatch size,
  not Windows-only. No ggml/CUDA/llama.cpp in MAD; the crash-family re-price (with #35474's
  ggml-alloc leaf root cause, PR #33921) confirms the 38th pass's absent-by-construction pricing.
- **The batch and nulls** (item 231) — #35484/#35384/#34165/#35270/#34298 and the tail touch
  nothing on the decode round; Spec-MK (arXiv 2612.30452) prices against MAD's single fused round
  and the forbidden persistent-kernel family; arXiv API 0 bytes ×12, direct listing worked; every
  standing repo unchanged; DDG re-surfaced only the standing band.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, the draft in
`patches/draft-tree-r3.md`). No GPU touched, the serving route stayed up, the engine never ran
with a model.

## Forty-third web pass, 2026-12-25 (window ≈06:30→07:00 UTC 12-25)

The user asked for a fresh survey against the 600 tok/s goal, safe ideas into code and risky ones
into `patches/`. The pass ran on the half-hour after the forty-first pass: the stew675 release API
(r629 still newest — already priced), the llama.cpp issue/PR list since 12-24 12:00 (50 entries,
five bodies read full: #35847, #35840, #35827, #35820, #35848), the arXiv `cs.DC` RSS (30 titles,
two abstracts read full), the HF daily-papers API (40 entries) and the HF model APIs (DSpine2,
`qwen4exp`). DDG was blocked (202 challenge, both endpoints) — recorded as a null. Findings are in
`docs/IDEAS.md` as the forty-third pass (items 248–251).

### Result: no tree code; one design note into `patches/`

- **PlateauTree** (arXiv:2612.40521, item 248) — a training-free lossless draft-tree runtime on
  Ascend for exactly MAD's architecture family (GDN + sliding-window hybrids; Muse Glimmer 1.5 30B
  +15.7 %, Qwen3.8-27B +6.0 % at c=1–16). Its three mechanisms answer R3's three measured failure
  modes one-to-one: tile-plateau-aligned tree budgets (vs the uniform-width acceptance loss,
  item 233), read-only Split-KV FA with a single-launch commit (vs the write-then-repair
  conversion class and the `nv > 512` parity divergence), and ragged GDN trees verified in
  on-chip buffers (vs the per-branch GDN snapshot blocker and #35350's 4–9× checkpoint price,
  item 141). It does **not** reopen R3's ship decision — the numbers are batched Ascend/Triton
  throughput, the plateaus need gfx1100 re-calibration, and MAD's own `--spec-tree` regression
  stands. Lands as `patches/draft-tree-plateau.md` (design + gate order), with a status line on
  `patches/draft-tree-r3.md` and a row in `patches/README.md`.
- **The 2KB Token** (arXiv:2612.40502, item 249) — trained cross-layer int4 KV codec; the win
  shape is batch capacity (21–32× larger batches), not the single-stream round the 600 goal lives
  on (item 162). Recorded; no code.
- **#35848** (item 250) — Vulkan FA device-lost on Gen9.5, a long-dispatch watchdog timeout: the
  fourth independent sighting of the submission-boundary class (after AR4's radv wedge, #33871's
  CUDA race, r626's graph-capture bug). Recorded as a constraint; no code.
- **The batch and the nulls** (item 251) — #35840 confirms the qwen4exp multi-stream HC reading
  from the tooling side; #35847/#35827/#35820 are closed families or no-counterpart; DSpine2 is
  still GGUF-less (7,457 downloads, lastModified 12-22); the `qwen4exp` HF search no longer tops
  with urakozz (now `Lynxpda/micro-qwen4exp`, `enzinol/...-GGUF`) — recorded for the next diff;
  the HF papers carry no lever; DDG blocked.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**), now with `patches/draft-tree-plateau.md`
as the external referee any R3 re-cut designs against. No GPU touched, the serving route stayed
up, the engine never ran with a model. The workspace builds (`cargo check --workspace
--all-targets`, RC 0) with the pre-existing dirty worktree untouched.

## Forty-fourth web pass, 2026-12-25 (window ≈07:00→07:30 UTC 12-25)

The user asked for a fresh survey against the 600 tok/s goal, safe ideas into code and risky ones
into `patches/`. The pass ran on the half-hour after the forty-third pass: the stew675 release API
(r630 landed in-window at 06:17 UTC, one hour after r629 — the fix for fork issue #635 in block
0014, the qwen4exp draft-KV window), the full r629→r630 compare and both fork issues read, the
llama.cpp issue/PR list in-window (bodies read full: #35740, #35798, #35795), the arXiv RSS and API
(both 0 bytes — fifteenth and sixteenth flakes), the HF daily papers (50 entries) and the HF model
apis (DSpine2 still GGUF-less, the `qwen4exp` search unchanged). DDG unblocked after the
forty-third pass's challenge: the speed-band sweep re-surfaced the standing families, the RDNA3
sweep came back empty. Findings are in `docs/IDEAS.md` as the forty-fourth pass (items 252–256).

### Result: no tree code; one status line + design requirement into `patches/`

- **stew675 r630 / #635** (item 252) — the stale KV-stage mirror: with `--kv-window` + the
  overlapped stage, a second long prompt could be answered from the first one's stale pinned mirror
  (21/24 vs 24/24; the mirror never moves back on a prompt switch). r630 marks the mirror dirty on
  writes below the spill boundary. `patches/mtp-draft-kv-window.md` gains a status delta and a
  named design requirement (point 3): invalidation on overwrite-without-slide is part of the design,
  and `window_vs_steps` is the gate that catches a stale mirror. The failure is the fifth
  independent sighting of the submission-boundary-sensitive cached-state class.
- **#35740** (item 253) — DFlash2 inject/draft arena separation, +3.2–3.6 % on an RTX 3090, tested
  on Muse-Glimmer + the dflash drafter. Graph-replay family with no MAD counterpart (no graph
  replay on this path), but it corroborates the Glimmer MG4 order (verify window first, then the
  DFlash-2 draft) from the outside. Recorded; no code.
- **#35798** (item 254) — plamo2's `ssm_out` input grows with sequence (3e10 at 472 tokens) and
  NaNs under F16/quant; the fix is an exact per-token mean-magnitude rescale. The recurrent-state-
  growth hazard class joins ReSink as a referee for `patches/gdn-prescale-form.md`. Recorded; no code.
- **#35795** (item 255) — the Glimmer template gains the `response_format` schema line (0/24 →
  24/24): schema visibility in the template, not just grammar enforcement, is what makes
  field-description-only rules work — a quality-gate note for MG6. Recorded; no code.
- **The batch and the nulls** (item 256) — the in-window llama.cpp remainder (tokenizer, server,
  CPU, CUDA, Xe2 items) touches nothing on the decode round; the HF papers carry no lever;
  DSpine2 is still GGUF-less (item 158's blocker stands); the DDG band re-surfaced only standing
  families (Ryzen AI Max DFlash2 109.5 tok/s, the 4090 MTP-1-draft win, the 1M-context residency
  number, the offload post).

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, with `patches/draft-tree-plateau.md`
the external referee). No GPU touched, the serving route stayed up, the engine never ran with a
model; the pre-existing dirty worktree (the Glimmer MG4 session's) is untouched.

## Forty-fifth web pass, 2026-12-25 (window ≈07:30→08:00 UTC 12-25)

The user asked for a fresh survey against the 600 tok/s goal, safe ideas into code and risky ones
into `patches/`. The pass ran on the half-hour after the forty-fourth pass: the llama.cpp issue/PR
list in-window (bodies read full: #35715 with its bisect table and all 11 comments, #35719, #34718,
#33248, #33869/#33843), the stew675 release API (r630 still newest — no release this window), the
Brontir/NInferno issues (#1557 with all four comments, #1561) and kindlingai/tessera (#2020, #2005),
the freriadoc/Avalon issues (#203, #200), the HF daily papers (50) and the HF model APIs (DSpine2,
`qwen4exp`), the arXiv RSS and API (both empty — seventeenth and eighteenth flakes), the re-surfaced
card-class repos (Theblackcat98/rdna3-qwen4-opt and its fork, nerdrx/rdna3-fusions, ROCm/hrx-system,
DrBoria's XTX gist) and three DDG sweeps. Findings are in `docs/IDEAS.md` as the forty-fifth pass
(items 257–261).

### Result: no engine code changed; one measurement requirement recorded beside `patches/`

- **#35715 / the fused-MoE spill class — closed with a cardless census** (item 257) — the window's
  one new fact, and it runs the other way from the usual survey: a fused `MOE_GATE_UP` for
  Qwen4-35B-A3B UD-IQ4_XS measured **40 × ≈6,500 µs against 80 × ≈226 µs** for the two separate
  `MUL_MAT_ID_VEC iq4_xs` — decode 2.5× slower, restored by `GGML_VK_DISABLE_FUSION=1`; the
  mechanism is register spilling in the pipeline stats (445 spills / 936 fills, 718 live regs,
  10,669 instructions), not subgroup geometry (slow at SG = 32/16/8), and a split-K patch that
  removes the spills recovers only 1.8×, still short of unfused. Rather than leave this as "measure
  later", it was answered the same session with `tools/shaderstats.sh` — RADV's null winsys, which
  asserts `RADV_FORCE_FAMILY` is set precisely so it cannot open the card. At the shipped shapes,
  wave32: `gemm_expgu_iq4_xs` **192 VGPRs / 8 waves / 0 spilled / 0 scratch / 5,539 instructions /
  32,768 B LDS**, `gemm_exps_iq4_xs` 168 / 9 / 0 / 0 / 767 / 17,408, `gemm_exp_iq4_xs` 144 / 8 / 0 /
  0 / 755 / 32,768, `gemm_expi_q4_k` 168 / 9 / 0 / 0 / 1,068 / 19,456, `gemm_exp_q4_k` 96 / 8 / 0 /
  0 / 759 / 32,768 — no spills anywhere, against the reporter's 718 live registers and 445 spills.
  The reading also corrects two assumptions in the first draft of this pass's notes, both in MAD's
  favour: the fused coopmat expert family is **prefill-only** here (the decode round's routed
  experts are per-row matvecs — `mv_q8_0` / `mvd_*`, 96 VGPRs, 0 spills at 1–4 columns — beside
  separate `swiglu` / `moe_combine` dispatches, i.e. the *unfused* side of #35715's comparison, the
  side that was faster), and the only number worth carrying is that `gemm_expgu_iq4_xs` sits exactly
  at the 32 KB LDS line the records price as a halving cliff — a kernel that wins anyway (F13:
  86–90 → 62–65 ms per 2,048-token chunk). No new box, no code; the census and the standing "a shape
  that spills is rejected" rule are written into `patches/README.md`, so the next fusion proposal is
  screened cardlessly before it is timed.
- **NInferno #1557 retracted, #1561 priced** (item 258) — the "+15 % at depth 4 on long text" claim
  is the reporter's own retraction: the long cell was one 21K request whose output text moves with
  the width, so it was the text, not the depth. The real adaptive-depth A/B is −4.1 % on both cards
  against a mis-priced cost model (`kMoeRoutedShare` 0.30 vs a measured ≈0.5), and the served
  oracle's best depth *falls* with concurrency. Third independent closure of the per-request depth
  family (after S3's replay and S5's causal sweep) plus I1's card run; the transferable part is a
  **method rule for I2's `--depth-long` bar**: a single long request is no evidence for a depth —
  many requests per class, or text pinned across arms. No code.
- **Avalon #203 / #200** (item 259) — a per-draft-token recurrent-state copy costs up to 17 % of
  decode on a mixed-draft round (163 → 136 code, 180 → 153 maths before the `n + 1` states fix).
  MAD's ngram is a selection beside MTP, not a per-step state copy, so the bug has no counterpart —
  but the price is recorded against any future "share the rollback window across draft sources"
  idea (stew675 r624, item 240) and against `patches/mtp-draft-kv-window.md`'s drafter arithmetic.
  #200's host-commit growth is the buffer-sizing class; MAD's host side is sized per seat from
  `budget.rs`, no counterpart. Recorded; no code.
- **The bespoke-engines band and the batch** (items 260–261) — Theblackcat98/rdna3-qwen4-opt's
  Wave-2 engine (191.75 / 177.95 t/s at 64K, a 11.2–11.5 ms T=3 trunk — a *longer* round than
  MAD's 7.8 ms, so its win is drafter-side, the same reading item 162 gives DSpine2), nerdrx/
  rdna3-fusions' kernel-library-depth thesis (the RDNA4-fusion family, ideas only), HRX now carrying
  gfx1100 device tests (a status delta on the runtime, not a kernel lever) and DrBoria's independent
  376.7 t/s XTX peak on this engine (a third machine in MAD's band, same acceptance spread). In the
  batch: #35719 (the RDNA3 coopmat1 masked-`V` 1-ulp flip and its scalar fallback — a parity
  question MAD's window-vs-steps referee already owns), #34718 (the GEMV family closed twice, with
  the useful detail that a few-row budget must count experts-used), #33248 (the offload family,
  declined), #33869/#33843 (the LoRA-half merge: MAD's `lora::TARGETS` has no `in_proj_qkv` /
  `in_proj_z` name and refuses the adapter loudly — upstream's failure mode, honestly reproduced).
  Nulls: no MoE/spec/GDN/KV lever in 50 HF papers; **DSpine2 still GGUF-less** (7,457 downloads —
  item 158's blocker unchanged); the `qwen4exp` search identical to item 251's baseline; arXiv
  empty twice more; no stew675 release in-window; tessera #2020's own verdict ("a per-stream depth
  choice is not worth it at 2+ streams") matches S3/I1 at batch 1.

**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, with `patches/draft-tree-plateau.md` the
external referee). No GPU touched, the serving route stayed up, the engine never ran with a model —
the only command run was the cardless `tools/shaderstats.sh` census; the pre-existing dirty worktree
(the Glimmer MG4 session's) is untouched, and only this session's files were committed.

**Repo note**: `./check.sh` is red on master before this session and stays red after it, for two
reasons that are not this session's — the dirty `crates/engine/src/glimmer.rs` (1,197 lines against
the 400-line rule, unformatted) and `crates/model/src/config.rs` (560 lines, committed, and absent
from `tools/lint-lines.baseline`, so `tools/lint-lines.sh` fails at HEAD on it as well). Both want
their own session: a split, or a baseline entry.

## Forty-seventh web pass, 2026-12-25 (window ≈08:00→08:30 UTC 12-25)

Survey against the 600 tok/s goal; findings at `docs/IDEAS.md` items 267–272. No engine code
changed; no new patch note. The window's headline is the **MTP hnorm near-miss**: the
luochenyi2025/AMD-Engine-7900XTX mirror (Crimson lineage, same card/model/quant as MAD) ships a
`mtp_in.comp` "full-width RMS" fix whose primary-spec citation says per-stream — MAD already matches
the spec on both kernel and reference (`research/01:508` ← `qwen4exp.cpp:642`;
`crates/reference/src/mtp.rs:47–58`), validated end-to-end; declined, recorded as a guard. The
mirror's Mesa 26.3.2 A/B (+5.3–8.1 % decode) is moot here (this machine: RADV Mesa 27.0.0-devel);
its `PF_GEMM_AHEAD=4` occupancy loss corroborates item 262. StateTier (tessera #2812,
arXiv:2612.07603) prices checkpoint compression against MAD's own 66 MB-a-checkpoint arithmetic and
corroborates the existing decline (TODO.md "not pursued; reopen with T5"). coutinhomarco/
llama.cpp-rdna3 (273–305 t/s, 11.6–12.9 ms steps on a 7900 XT) lands below MAD's band on the same
card class; NInferno #1638/#1637/#1640 are multi-stream or NVIDIA-board pricing of families MAD's
batch-1 small-window decode does not sit on. Nulls: r630 still newest, DSpine2 still GGUF-less
(7,457), arXiv empty twice more, no lever in 50 HF papers. One observation recorded for the next
pass: RADV's on-disk shader cache is disabled on this machine ("filesystem timestamp for the cache
is bogus") — beside item 262's missing pipeline-cache surface, nothing warms here; system state,
not acted on. Serving route stayed up; card untouched; `cargo check --workspace` green; the
pre-existing dirty worktree (Glimmer MG4) untouched; only this session's files committed.

## Forty-eighth web pass, 2026-12-25 (window ≈08:00→08:30 UTC 12-25)

Survey against the 600 tok/s goal; findings at `docs/IDEAS.md` items 273–278. No engine code
changed; no new patch note. NInferno #1752 prices the cooperative-launch stall class (a 70 ms round
stall from a co-resident weight-walk companion + a cooperative grid too wide for the SMs it leaves)
— every moving part absent from MAD's graphless Vulkan path, recorded with the no-second-workload
rule and the "tests hold no clock" method rule; #1750 prices the prefill wide-tile zero-fill class
(NVIDIA, 2–8 % on 100–600-token calls — not the decode lever); tessera #4456/#4461/#4463–#4460 are
work-lane/TP/CUDA plumbing MAD does not carry. The forty-seventh pass's RADV cache observation
closes the other way: the on-disk cache is enabled and actively written on this machine (530 files
since midnight, the route shares the cache dir, no disable flag), so only the engine-side
pipeline-cache gap (item 262, `exec.rs:54`) remains — still a card-session candidate under
`patches/rdna3-few-waves-occupancy.md`. Upstream Crimson moves three commits (`ff54b5d..26954af`,
#25–#29): recorded as a pending merge session, with #27–29's `wide.rs` wide-solo-verification
change the performance-affecting piece whose gate ("two slots or a loaded projector") includes
MAD's `--mmproj` route. Nulls: DSpine2 still GGUF-less (7,457), arXiv empty twice more, no lever
in 50 HF papers, stew675's release API reads empty (tags `b10612`/`b10650`/`b10673` — delta for
next pass); DDG unblocked after two blocked windows. Serving route stayed up; card untouched;
`cargo check --workspace` green; the pre-existing dirty worktree (Glimmer MG4) untouched; only
this session's files committed.

## Forty-ninth web pass, 2026-12-25 (window ≈08:30→09:00 UTC 12-25)

Survey against the 600 tok/s goal; findings at `docs/IDEAS.md` items 279–283. No engine code
changed; one `patches/` note. The headline is **SelfRef/llama.cpp-rdna** — an RDNA3-only Vulkan
fork on exactly MAD's card class (7900 XTX / 7800 XT / Strix Halo) that had never been tallied,
surfaced through DDG, with two closure prices: **KV row padding against power-of-2 channel
aliasing measures null on gfx1100** (kept as a gfx1151 knob only — the family closes from outside
on MAD's card generation), and **"full checkpoints for MTP rollback" is rejected at −23 % prose /
−24 % json with a greedy-output change while draft acceptance rises (53 % vs 44 %)** — the first
outside pricing of the rollback-granularity family against MAD's checkpoint-cache rollback; it
lands as a design-requirement note on `patches/mtp-draft-kv-window.md` (output identity gates a
rollback-path change, not acceptance) beside the pending Crimson #25 restore read. The fork's
measure-first lesson ("a patch gets carried when a benchmark says so") and its silent-CPU-fallback
guards corroborate rules MAD's `bench/PROTOCOL.md` already holds (`--list-devices` before results
count). NInferno #1744/#1753 price the step-price/drafter-selection law family — auto-routing MAD
does not carry — with the "tuned on textbook functions" registry caveat and the DRAM row-open
burst pricing (144 B → 790, 288 B → 932 GB/s) as transfers; tessera #4464's Metal GDN WY/rec
fusion keeps the GDN-fusion family open without moving MAD's gated recipe. The forty-eighth
pass's stew675 release-API delta **resolves as a wrong-repo reading** (the b-tags live on
stew675/llama.cpp, which has zero releases; rdna-boosts reads r630, 12-25 06:17 UTC, as newest —
unchanged); `git fetch crimson` reads the same head (`26954af`), so the pending merge items stand.
Nulls: DSpine2 still GGUF-less (7,457 — sixth pass), arXiv empty twice more (twenty-fifth and
twenty-sixth flakes), 50 HF papers with only The 2KB Token re-appearing (item 249 stands), Avalon
#34 and the salvatoretrimarchi build are offload-family / below-band ecosystem pricing. Serving
route stayed up; card untouched; `cargo check --workspace` green; the pre-existing dirty worktree
(Glimmer MG4) untouched; only this session's files committed.

## Fiftieth web pass, 2026-12-25 (window ≈09:00→09:30 UTC 12-25)

Survey against the 600 tok/s goal; findings at `docs/IDEAS.md` items 284–288. No engine code
changed; one `patches/` note. The headline is **NInferno #1754** — the drafter registry re-measured
on 32 real-traffic requests, which puts a *measured* price on the "tuned on textbook functions"
caveat: a block drafter's 9 tokens/round on textbook functions is 4 on ordinary code, the
mis-priced choice flipped MTP→DFlash and drafted deeper than pays, and the fix (registry re-measured
on real traffic, round weighed as a server runs it — tree positions verified beside the chain, MoE
priced over per-expert rows) wins +3.8/+5.2/+1.6 % at one/two/four requests on mean, with four
losing cells each carrying a named cause. The family is auto-routing MAD does not carry, but the
transfer is that MAD's own gate choices (B7's real workloads, R3's committed-tokens-in-the-round
bar) are the same lesson held from inside — recorded, with the tree-beside-chain weighting landing
as a status-delta note on `patches/draft-tree-plateau.md`. **sudoingX/qwen38-mtp** (new to the
records) prices the confidence-gate rule from the opposite direction — on fast cards "acceptance is
a vanity metric: gating raised it and lowered throughput" — corroborating the closed margins family
(S3/I1/#1557) and item 279(b)'s output-identity reading. vLLM's grammar-forced draft rows have **no
MAD counterpart** — no grammar surface exists in server/template/agent — recorded against
engine-core commit semantics if a schema-forced toolcall drafter ever grows. The in-window batch
(tessera #4465's regression-restore, llama.cpp #35847/#35856/#35859, the release chore) is
plumbing/off-arch/ecosystem. Nulls: stew675 r630 still newest (no release in-window), Crimson
unmoved (`26954af`), DSpine2 still GGUF-less (7,457 — seventh pass), arXiv empty (twenty-seventh
flake), 42 HF papers with no lever. Serving route stayed up; card untouched;
`cargo check --workspace` green; the pre-existing dirty worktree (Glimmer MG4/MG5) untouched; only
this session's files committed.

# PROGRESS — 2026-12-25 session: fifty-first web pass — NInferno's companion family grows seven issues inside the window (#1755–#1761), every one riding a co-resident prefetch kernel and/or captured graphs MAD does not carry; the one in-window item on MAD's model shape (#1759's DRAM-trip-free MoE routing, 1–2 % off a step, with Qwen4-35B-A3B cells) prices routing latency from the NVIDIA SIMT side against MAD's own separate route kernels; stew675/rdna-boosts disappears as a standing source (repo 404s); the int8-coopmat news note declines on the bandwidth arithmetic — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fifty-first pass ran on the
window ≈09:30→10:00 UTC 12-25: the Brontir/NInferno issue list (#1755–#1761 all read — seven
issues opened inside the window), kindlingai/tessera (#4466–#4470), the llama.cpp issue/PR list
updated in-window (#35857 read, the rest tallied), the stew675 release and tag APIs (rdna-boosts
now 404s; the llama.cpp tag line unmoved at b10673), the HF daily-papers API (50) and model APIs
(DSpine2 plus its two new derivatives), the arXiv RSS (empty — twenty-eighth flake), DDG (three
queries), one news article extracted (freenode.net's int8-coopmat note), plus local reads:
`git fetch crimson` (head unmoved at `26954af`) and `cargo check --workspace` (green). Findings
are in `docs/IDEAS.md` as the fifty-first pass (items 289–293).

## Result: no engine code changed; no patch note

- **The companion family's busiest half-hour, on the two things MAD does not carry** (item 289) —
  #1756 tells the companion how much the experts read and stabilises its keep/drop trial on
  neighbouring rounds (1–5 % off a step on large-L2 NVIDIA); #1757 feeds every int8 ring-tile call
  past eight tokens to the followed tile (0.2–1.0 %, and the A3B-drafter cell +0.33 % — *slower*,
  another sighting of the kernel-is-not-faster-until-it-matches rule); #1760 cuts a DFlash round's
  captured graph at a seam between drafts and check so the companion rides both halves (up to
  2.5 % on a 4090). MAD has no co-resident prefetch kernel and no captured graphs — the class
  stays closed from the outside a third time. #1756's trial-stability detail corroborates MAD's
  round-referee method rule.
- **#1759 prices routing latency against MAD's own route kernels** (item 290) — a DRAM-trip-free
  MoE routing step at 1–2 % off a step, byte-identical answers, cells on MAD's exact model
  (≈0.2 % on their RTX 3090 cell). MAD carries separate route kernels (`moe_route.comp`,
  `xp_route_grid.comp`), so the class is a measurement question, not absent-by-construction — but
  the mechanism is NVIDIA SIMT code-fetch locality and launch merging, and the win is below MAD's
  round noise floor. Recorded as the family's outside price; card-list question only, behind R3.
- **stew675/rdna-boosts leaves the standing-source list** (item 291) — the repo API 404s this
  window where two passes ago it read healthy with r630 newest; the b-tag lineage on
  stew675/llama.cpp (behind `patches/rdna3-few-waves-occupancy.md`) is unaffected.
- **tessera and llama.cpp in-window** (item 292) — all CUDA/Blackwell/host-side; #4469's one-pass
  WY GDN prefill is consistent with the Strata recipe patch's close but prefill-only and
  off-arch; #35857's MoE slot timing side channel has no counterpart (MAD's server is one engine
  worker, one queue, no slot sharing).
- **The batch and the nulls** (item 293) — the int8-coopmat news note declines on the bandwidth
  arithmetic (int8 reads more bytes per weight than IQ4_XS on a bandwidth-bound decode; the
  reported gains are prompt-side; quant change is the KL gate's family); DSpine2 still GGUF-less
  (eighth pass) with Apple-only and Blackwell-only derivatives; The 2KB Token re-appears (item 249
  stands); arXiv empty; DDG's four hits are below-band, API-service, datacenter or offload-family;
  Crimson unmoved.

**Why no code shipped**: the window's seven fresh issues are the companion family — the class MAD's
graphless Vulkan path closed twice already — and the one item that prices MAD's model shape lands
below the noise floor with an off-arch mechanism. Nothing in the window is a safe-now lever; the
plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B
on the card list behind them). The serving route stayed up and the card was not touched; the only
build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-second web pass — DSpine2's first third-party close-read (OrcaRouter post): the checkpoint is real (608.7 M params, Apache 2.0, 1.22 GB, uploaded 12-17) but still safetensors-only and GGUF-less (ninth pass), the 4.02-vs-2.50 acceptance claim is vendor-measured with no error bars and no independent reproduction, and the zero-draft-KV/CLSM design is recorded as the external shape of the draft-KV-window family, not a lever; NInferno #1764 prices the fixed-workspace-reserve demotion class on MAD's exact model shape — the MTP block's input projection loses its tile route from 410-token chunks, 1.7–2.3× on that call but under 1 % of prompt-read time, prefill-side on a route-selecting engine MAD does not carry; tessera #4473's staged-write fence fix is the sixth sighting of the boundary-sensitive cached-state class and lands as a status note on patches/mtp-draft-kv-window.md; the arXiv RSS returns after twenty-eight empty flakes with one training-side model-change paper (declined family); Crimson unmoved (26954af), stew675/rdna-boosts still 404 (second pass), DSpine2 derivatives unchanged — no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The fifty-second pass ran on the
window ≈10:00→10:30 UTC 12-25: the Brontir/NInferno issue list (#1763–#1764 read in full — both
opened inside the window), kindlingai/tessera (#4471–#4474 read as opened in-window), the llama.cpp
issue/PR list updated in-window (#35864–#35866), the stew675 release and tag APIs (rdna-boosts
still 404s; the tag line unmoved at b10673), the HF daily-papers API (50) and the DSpine2 model
API plus its two derivatives, the OrcaRouter DSpine2 engineering post (extracted in full), the
arXiv RSS (208 items — the flake streak ends at twenty-eight) and one arXiv API hit (read), DDG
(three queries — two returned, one empty), the extra2byte/qwen4-fast README (extracted), plus local
reads: `git fetch crimson` (head unmoved at `26954af`), a workspace-reserve census of MAD's own
budget/scratch path, and `cargo check --workspace` (green). Findings are in `docs/IDEAS.md` as the
fifty-second pass (items 294–298).

## Result: no engine code changed; one patch-note status line

- **DSpine2, read honestly from outside** (item 294) — the first third-party description of
  Tencent's `Qwen4-35B-A3B-DSpine2-b8`. The acceptance claim (4.02 mean accepted tokens vs the
  native MTP head's 2.50, leading every baseline in every category, widening with context) is
  vendor-measured on a suite not yet shipped, against community baselines, with no error bars and
  no wall-clock. The GGUF blocker (item 158) stands for the ninth pass: nine files, one
  safetensors, SGLang-1.0.0-plus-plugin recipe only. The zero-draft-KV design (CLSM shares the
  target's sparse-attention KV and gates in GDN state) is recorded as the external shape of
  `patches/mtp-draft-kv-window.md`'s family — a drafter borrowing the target's cache instead of
  duplicating it — and the post's own caution ("acceptance alone does not rank serving cost") is
  R3's committed-tokens bar restated. No MAD lever today.
- **The fixed-reserve demotion class, priced on MAD's model shape** (item 295) — NInferno #1764:
  Qwen4's MTP block input projection keeps a fixed 8 MB of scratch in the workspace plan and is
  demoted from its tile route to the register MMA from 410-token prompt chunks on — 1.7–2.3× on
  that call, under 1 % of the prompt-read time. MAD carries no route-selecting plan to demote
  inside (fixed-shape hand-written kernels; `budget.rs` reserves device memory as a whole), and
  the win is prefill-side while the 600 goal is the decode round. The transfer is the method:
  their proposed "no warm-up call demoted for want of workspace" invariant is the shape a plan-level
  self-check would take if one ever grew. Recorded as a design requirement, not a change.
- **The sixth sighting of the staged-state class** (item 297) — tessera #4473 fences async staged
  uploads and routes bounded-KV slot-bias uploads through the staged path after two regressions.
  MAD is one worker behind one queue with no multi-slot KV staging — no counterpart — and the
  sighting lands as a status-delta note on `patches/mtp-draft-kv-window.md` beside the pending
  Crimson #25 restore read, reinforcing point 4's invalidation requirement.
- **The batch and the nulls** (item 298) — arXiv returns after twenty-eight empty flakes with
  `Look It Up` (arXiv:2612.39962, a static token table recovering 85 % of a router's gain in a
  newly trained model — training-side, model-change family, declined); llama.cpp's in-window three
  are SYCL (off-arch) and a host-side until-parser skip (no MAD grammar surface); qwen4-fast
  (vLLM, RTX 6000 Ada, 139 → 312 tok/s single stream) is outside band-pricing built on a
  load-time 4-bit requantization (+3 % perplexity, not bit-exact) — the quant-change family the
  KL gate owns; the 8 GB-card spec-decode tuning post is the offload family, declined; 2KB Token
  and DESA re-appear (standing declines); stew675/rdna-boosts still 404s (item 291 confirmed);
  Crimson unmoved; DSpine2's derivatives unchanged.

**Why no code shipped**: the window's substantive fact (DSpine2) is a status delta on a standing
blocker, the one class that touches MAD's model shape (#1764) is prefill-side on machinery MAD does
not carry, and the sixth staged-state sighting is a note on a design patch, not a tree change. The
plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B
on the card list behind them). The serving route stayed up and the card was not touched; the only
build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

## Fifty-third pass, 2026-12-25 (window ≈12:00→12:30 UTC 12-25)

The user asked for a fresh survey against the 600 tok/s goal. Sources: DDG (three queries —
one returned the llama.cpp Vulkan dossier and PR #34261, one the Apple coactivation cluster,
one the band-pricing batch), PR #34261 extracted in full (description, µs tables, test lists),
the Apple ML Research post and arXiv:2609.22471 abstract, the HF daily-papers API (50 entries),
the DSpine2 and derivative model APIs, the arXiv RSS (empty — twenty-ninth flake), the stew675
release/tag APIs (rdna-boosts 404s — third pass; b-tag line unmoved at b10673), plus local
reads: `git fetch crimson` (unmoved at `26954af`), MAD's own `xp_hc_up_q6_k.comp`,
`hc_up_q6_k.comp` and `mvd_q8_0.comp` (the idle-group question), and `cargo check --workspace`
(green). Findings are items 299–302 in `docs/IDEAS.md`; summary:

- **llama.cpp PR #34261 — idle thread groups on MAD's exact small-K shapes** (item 299):
  spare groups in the generic K-quant mat-vec compute other rows of the workgroup; 34.4→17.9 µs
  on the Q6_K hc projection (K = 256), 51.5→45.7 µs on the Q4_K expert down projection
  (K = 512), IQ4_XS unchanged, +4.6 % e2e on an RX 580 with partial offload, perplexity
  identical. MAD's hand-written kernels already pack rows (16 lanes per row, 64 rows per
  256-lane workgroup in `xp_hc_up_q6_k.comp`; one-lane-per-row walks in the mvd/mvr forms),
  and MAD ships no Q2_K–Q6_K decode weights. The guard that transfers: no new kernel ships a
  row-per-group form at small K without the per-shape census (K11/Z4's rule). No code.
- **Apple's expert-coactivation paper** (item 300): train-time router choices raise
  coactivation, cut distinct experts per verification window, +21 % throughput at on-par
  accuracy — the first outside price of the mechanism behind item 3's open per-window question
  and O2's bar. Model-change family (KL gate) — declined; recorded as corroboration of the
  heat census (top-32/layer 47 %, neighbour Jaccard 0.016–0.123). No code.
- **The v1.2.0 MoE-cache batch and #34096** (item 301): in-graph expert lookup, pipelined
  direct-I/O reads, prefill-scratch reuse, IQ1/IQ2 int-dot — offload-family and formats MAD
  does not carry; the scratch-reuse note is the same workspace-reserve reading as item 295.
  No counterpart.
- **The nulls** (item 302): 2KB Token and DESA re-appear (standing declines); arXiv RSS empty
  (twenty-ninth flake); DSpine2 GGUF-less (tenth pass, 7,457 downloads unmoved, derivatives
  unchanged); stew675/rdna-boosts 404s (third pass); Crimson unmoved (item 277's merge queue
  stands); the DDG band cells are below-band or offload-family, including a third sighting of
  Theblackcat98's workspace as `fischerf/rdna3-qwen4-opt`; the wpnews prefill gains are not
  the decode round.

**Why no code shipped**: the headline class is already carried by MAD's kernels, the
coactivation lever is a model change, and the rest is offload-family or null. The plan stands
unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the
card list behind them). The serving route stayed up and the card was not touched; the only
build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

## Fifty-fourth pass, 2026-12-25 (window ≈11:00→11:30 UTC 12-25)

The user asked for a fresh survey against the 600 tok/s goal. Sources: the Brontir/NInferno
issue list (#1767–#1776 — #1772/#1768/#1774 read in full, the rest read as opened in-window
10:52–11:25 UTC), the llama.cpp issue/PR list updated in-window (#35867–#35871; #35870 read
in full), the HF daily-papers API (50 entries) and the DSpine2 model API, the arXiv RSS
(39 items — returned after the fifty-third pass's empty flake), DDG (three queries returned),
plus local reads: `git fetch crimson` (unmoved at `26954af`), the stew675 APIs (rdna-boosts
still 404s — fourth pass; b-tag line unmoved at b10673), and `cargo check --workspace`
(green). Findings are items 303–307 in `docs/IDEAS.md`; summary:

- **NInferno #1772 — the column-invariance class, priced a second time** (item 303):
  Inkling 2's attention derives its key-split count from the call's columns and the card's
  SMs, so under `--activations exact` a token's bytes move with how many columns carry it
  (1–2 of 8 columns, 10–17 of 70 differing bit-for-bit vs the token's own call). Its own
  reading names the three identities broken — alone-vs-beside, prefix-frontier, and
  verify-round-vs-decode-step — the last being exactly R3's `window_vs_steps` gate. MAD's
  carry is unchanged (fixed `NUM_COLS`/`TUNE_DELTA` specialisations; the `window_vs_steps`,
  `mv_cols`-at-1…=8 and `spec_equals_plain` bit-gates), so the sighting lands as a status
  line on `patches/draft-tree-r3.md` beside item 31's gate note. No new gate; the existing
  one is priced from outside. No code.
- **NInferno #1768/#1774 — the board-clock measurement discipline** (item 304): a rested
  board keeps idle-clock winners in 8 of 10 first starts (#1768's `wake_board`), and a tune
  must measure the rounds a server runs at the board's own clocks, re-running heat-slowed
  requests after rests (#1774; with rests, three tunes agree within 0.1 %). The third and
  fourth outside sightings of the "tests hold no clock" / round-referee rule (#1752,
  forty-eighth pass). Transfers land on the card-session list: wake/warm the board before
  the per-shape censuses (K11/Z4, the item-18 occupancy census), re-run thermally-slowed
  requests in the endpoint A/Bs. No protocol change ships without a card session. No code.
- **llama.cpp #35870 — the CPU false-sharing audit** (item 305): six spots where
  independently written concurrent state shares a 64-byte line (threadpool `n_graph` vs the
  `stop`/`pause`/`abort` flags, the back-to-back worker `pending` flags, split-KV FA decode
  spots), with pure layout fixes. No MAD counterpart — one engine worker, one queue, native
  Vulkan (the same reading as #1752's companion class and #35857's slot side channel). No code.
- **The re-surfacing pair and the batch** (item 306): PlateauTree (arXiv:2612.40521) and
  TreeWY (arXiv:2608.20961) re-surface as re-listings of tallied records (item 248 +
  `patches/draft-tree-plateau.md`; item 5's parked blocker). The in-window NInferno/llama.cpp
  batch carries nothing past the grammar (item 286), drafter-selection, off-arch and
  host-side families already recorded. No code.
- **The nulls** (item 307): 2KB Token and DESA re-appear (standing declines); DSpine2
  GGUF-less (eleventh pass, 7,457 downloads unmoved); the offload-family keeps pricing from
  outside (SpecPrefetch 2607.24787, 2612.31103, FreeToken #677, Rivus) and declines on the
  standing VRAM-resident rule; stew675/rdna-boosts 404s (fourth pass); Crimson unmoved
  (item 277's merge queue stands); Theblackcat98's workspace re-surfaces (fourth sighting).

**Why no code shipped**: the headline class is already carried and gated inside MAD, the
measurement transfers land on the card-session list (nothing validates a protocol change
without the card), and the rest is a no-counterpart batch or nulls. The plan stands
unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the
card list behind them). The serving route stayed up and the card was not touched; the only
build command run was `cargo check --workspace` (green). The pre-existing dirty worktree (the
Glimmer MG4 session's) is untouched, and only this session's files were committed.

## Fifty-fifth pass, 2026-12-25 (window ≈11:30→12:00 UTC 12-25)

Sources: the stew675 APIs (r631/r632 releases read in full via the tag API + WORKLOG.md), the
Brontir/NInferno issue list (#1758–#1780, with #1779/#1561/#1780 read in full), llama.cpp
(#35693 read in full), the HF daily-papers API (50) and DSpine2 model API, the arXiv RSS (empty —
thirtieth flake), DDG (one query), plus local reads (`git fetch crimson` unmoved at `26954af`,
MAD's ckpt/seat/tier and template surfaces, `cargo check --workspace` green). Items 308–313 in
`docs/IDEAS.md`; headline in the root `PROGRESS.md`.

- **stew675 r631/r632** (item 308): r631 (PR #634) — the KV-window slot-restore fix is the
  seventh sighting of the boundary-sensitive cached-state class and lands as a status line on
  `patches/mtp-draft-kv-window.md` beside the pending Crimson #25 read; MAD's ckpt park/ahead and
  seat fork have no windowed slot restore today, so no counterpart. r632 (PR #637) — the
  pipeline-staging depth cap is the offload family (declined, VRAM-resident rule). The fork's two
  new issues: #639 (adaptive DFlash2 depth — the closed I1/S3 family, corroborated) and #640
  (moe-cache floor, offload family, gfx1101).
- **NInferno #1779** (item 309): #1764's fixed-reserve class closed on MAD's exact model
  prefill-side (chunked MTP stem, all six reserves gone) — no MAD counterpart (no route resolver);
  the format-awareness find (the MTP block's mixer running the trunk's form at Q4_K-under-Q8_0)
  is a parity-check note for MAD's mtp-q4k block at the next parity session, not a lever.
- **NInferno #1561** (item 310): the oracle depth table on MAD's model — best depth falls with
  load, fixed-default regret ≤ 3.8 % and **0.1 % at C1** (MAD's single-stream cell) — the closed
  fixed-depth family (I1/S3) corroborated from outside.
- **The in-window batch** (item 311): #1780's chat-template interpreter (host-side TTFT — against
  the server/template surface if TTFT ever becomes the target, not the 600 decode goal), #1765/
  #1742/#1766/#1777/#1758/#1773 — TTFT/caching/registry/offload/host-side families, none on the
  decode round.
- **llama.cpp #35693** (item 312): thread-count-dependent CPU flash attention at temp 0 — the
  shape-invariance class's third and fourth outside sighting; lands as a status line on
  `patches/draft-tree-r3.md`. #31793/#35804 — host-side, no counterpart.
- **The band-pricing find and the nulls** (item 313): DrBoria's gist prices the same engine
  lineage (pre-rename, 36ccb52) at 376.7/330.2/163.0 t/s on an XTX — 2.65 ms/token at 100 %
  acceptance, the same round shape item 162 priced; the spread is acceptance, not kernel speed.
  2KB Token and DESA re-appear (standing declines); DSpine2 GGUF-less (twelfth pass); arXiv empty
  (thirtieth flake); rdna-boosts 404s (fifth pass); b-tag line unmoved (b10673); Crimson unmoved
  (item 277's merge queue stands).

**Why no code shipped**: the window's headline is a seventh pricing of a class MAD gates from
inside (the cached-state boundary rule), the two transfers land as patch status lines, and the
rest is no-counterpart batch or nulls. The plan stands unchanged (**R3 tree → S5(c)**, with the
item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The serving route
stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is untouched,
and only this session's files were committed.

# PROGRESS — 2026-12-25 session: fifty-sixth web pass — llama.cpp #35873 (a taken-over slot freed before a prompt-restore retry) is the eighth sighting of the boundary-sensitive cached-state class and lands as a status line on patches/mtp-draft-kv-window.md; NInferno #1781 prices the plan-estimator family from outside (visits-priced decode estimate, planned-over-measured 1.01–1.13) with no MAD counterpart; #1782's self-calling-template crash class has no MAD counterpart — verified locally, minijinja refuses deep recursion with an error and MAD's Effort contract already matches llama-server's; Trees from Marginals (arXiv:2607.06763v4) enters the R3 reading list; DSpine2's lastModified moves in-window but the file list is still safetensors-only (thirteenth GGUF-less pass); arXiv RSS returns (393 items) with PSA/Godwit/NumericBridge/2DSD all in declined or absent families; Crimson unmoved (26954af), stew675/rdna-boosts still 404s (sixth pass), b-tag line unmoved (b10673) — no engine code changed, one patch status line

The user asked for a fresh survey against the 600 tok/s goal. The fifty-sixth pass ran on the
window ≈12:00→12:30 UTC 12-25, the half-hour after the fifty-fifth pass. Sources: the
Brontir/NInferno issue list (#1781–#1785 updated in-window; #1781 and #1782 read in full), the
llama.cpp issue/PR list updated in-window (#35873 read in full), the stew675 release API (nothing
newer than r632 — the fifty-fifth pass's read stands) and the rdna-boosts API (still 404s), the
HF daily-papers API (50 entries) and the DSpine2 model API, the arXiv RSS (393 items — returned;
the fifty-fifth pass's zero-byte read was the thirty-first flake), DDG (two queries, one
returned, one empty), plus local reads: `git fetch crimson` (head unmoved at `26954af`), the
llama.cpp b-tag line (unmoved at b10673), MAD's own template crate (`crates/template/src/lib.rs`)
for the #1782/#1784 questions, and `cargo check --workspace` (green).

## What shipped

Nothing in the tree. The window's one artifact is a status line:

- **patches/mtp-draft-kv-window.md** — "Status delta, fifty-sixth pass": the eighth sighting of
  the boundary-sensitive cached-state class (llama.cpp #35873). Under `--kv-unified`, a restore
  meets the previous slot occupant's cells, #30997's retry clears only idle slots, and the fix
  clears a taken-over waiting slot before the retry (41K-token chat: 26.9 s → 1.4 s). The rule
  now has eight outside prices: any path that writes or restores into a windowed/cached state
  must define its own boundary arithmetic — slide, fence, reserve, or invalidate. MAD's multi-slot
  axis is absent by construction (one engine worker, one queue, one stream), so there is no
  counterpart to fix; the sighting stands as a design requirement beside the seventh.

## Findings (docs/IDEAS.md, items 314–319)

- **Item 314** — #35873 and the eighth sighting (above).
- **Item 315** — NInferno #1781: the plan's speed estimate counts layer visits (Inkling 2: 48
  visits over 24 layers, 1947 kernels a step) and prices bytes/kernels/arithmetic by
  `1 + revisit_share` — planned 320.7 → 116.8 against a measured 115.1 on an RTX 4090, ratios
  1.01–1.13 on eight of ten boards with the thermal counters unmoved. The route-selecting-plan
  family MAD does not carry; the transfer is the method (an estimate must count what the machine
  does; the round-referee discipline), and their unfound 2.9 prefill factor is the parity rule
  restated from the estimator side.
- **Item 316** — NInferno #1782: a self-calling chat-template macro crashes their C++ server
  (stack overflow, exit 139; parser and interpreter recursion unbounded to 5,000–50,000 levels;
  the fix is depth caps that refuse). MAD checked locally: `crates/template` runs GGUF templates
  through minijinja 2, which enforces its own recursion and nesting limits and answers with a
  `Result::Err` — a hostile template is refused, not fatal; the native renderer has no
  template-driven recursion. #1784's `reasoning_effort` contract is already MAD's (`Effort::parse`
  matches llama-server's off/none/low/high/xhigh and rejects the rest). No counterpart, no code.
- **Item 317** — Trees from Marginals (arXiv:2607.06763v4): factorized drafters' independence
  assumption degrades acceptance at later draft positions; v4 drafts from factorized priors. The
  drafter-architecture line R3 and the PlateauTree record occupy; recorded on the R3 re-cut
  reading list (acceptance at deep draft positions), no patch change.
- **Item 318** — DSpine2's `lastModified` moves in-window (12-22 → 12-25 12:24 UTC) for the first
  time since the record began, but downloads are unmoved at 7,457 and the file list is unchanged
  (safetensors only) — a metadata-only move, the thirteenth GGUF-less pass, item 158's blocker
  stands. The returned arXiv RSS (393 items) carries: PSA/Keys Before Queries (host-memory key
  prefetch — offload family, declined), Godwit (burns weights for KV — model change, declined),
  NumericBridge (GPU/NPU numerical-discrepancy diagnostics — corroborates the parity/invariance
  class from the tooling side, NPU stack, no lever), 2DSD and Good Readers (looped-LM families),
  MacroFit and GLUQuant (quant family, KL gate), SherryOmni (spoken-dialogue adaptation); the
  re-surfacing ReSink/Rivus/PlateauTree/2KB Token/DESA/LigerMoE/SAGER keep their tallied items.
- **Item 319** — the batch and the nulls: #1783 (registry/format family), #1785 (vision family);
  stew675 has no release newer than r632, rdna-boosts still 404s (sixth pass), b-tag line unmoved
  at b10673, Crimson unmoved at `26954af` (item 277's merge queue stands); DDG's band-pricing
  batch is all offload-family or below-band.

**Why no code shipped**: the window's headline is an eighth pricing of a class MAD gates from
inside, the transfers land as a patch status line and a reading-list entry, and the rest is
no-counterpart batch or nulls. The plan stands unchanged (**R3 tree → S5(c)**, with the item-18
occupancy knob and the I2 step-3 A/B on the card list behind them). The serving route stayed up
and the card was not touched; the only build command run was `cargo check --workspace` (green).
The pre-existing dirty worktree (the Glimmer MG4 session's) is untouched, and only this session's
files were committed.

# PROGRESS — 2026-12-25 session: fifty-seventh web pass — NInferno #1789 takes Qwen4's Engram table out of every file's bits count and reads split GGUFs whole (registry/planning family, no MAD counterpart; the host-resident table rides the declined offload family); #1788 cuts the prefix-cache digest 41 → 3 ns/token and a 211K-token turn's first token 43 → 28 ms (host-side TTFT family, item 311's line — MAD's single stream has no queue for a digest to stall); #1786 extends Volta tensor-core tiles to all twenty block formats while stating "a token's bytes stay the same at every width of a call" — an outside example of the shape-invariance invariant enforced by design, landing as a status line on patches/draft-tree-r3.md; llama.cpp #35874's JSON-schema type-array grammar conversion blows up to 2^n branches (host-side grammar — MAD's native.rs path is linear, item 246's reading stands); DSpine2 unmoved since the fifty-sixth pass's read (fourteenth GGUF-less pass); arXiv RSS empty (thirty-second flake); Crimson unmoved (26954af), stew675/rdna-boosts still 404s (seventh pass), b-tag line unmoved (b10673), DDG's band all below MAD's or already tallied — no engine code changed, one patch status line

The user asked for a fresh survey against the 600 tok/s goal. The fifty-seventh pass ran on the
window ≈12:30→13:00 UTC 12-25: the Brontir/NInferno issue list (#1786–#1789 updated in-window,
with #1789/#1788/#1786 read in full), the llama.cpp issue/PR list updated in-window (#35874 read
in full), the stew675 release API (empty list; tag line unmoved at b10673, r632 stands) and the
rdna-boosts API (still 404s), the HF daily-papers API (50) and the DSpine2 model API (model + file
tree), the arXiv RSS (892 bytes, zero items), DDG (one query), plus local reads: `git fetch
crimson` (head unmoved at `26954af`) and `cargo check --workspace` (green). Findings are in
`docs/IDEAS.md` as the fifty-seventh pass (items 320–325).

## Result: no engine code changed; one patch status line

- **The registry/planning family priced from outside a third time** (item 320) — #1789's Engram
  table out of the bits count and whole-file reads for split GGUFs have no MAD counterpart (one
  local UD-IQ4_XS GGUF, no plan, no registry, no auto-start), and the host-resident table itself
  rides the declined offload family. The transfer is the measurement discipline.
- **The host-side TTFT family's second price** (item 321) — #1788's digest speedup (43 → 28 ms at
  211K tokens) stalls a queue MAD does not carry (one worker, one queue, one stream); its
  compare-before-reuse discipline corroborates the cached-state boundary rule.
- **The shape-invariance invariant's first enforcement example** (item 322) — #1786's Volta tiles
  state the invariant outright across 20 formats × 4 shapes; the status line lands on
  `patches/draft-tree-r3.md` beside the three violation sightings. No new gate.
- **The grammar-conversion blowup** (item 323) — #35874's 2^n-branch schema conversion is
  host-side; MAD's template path is linear (`native.rs`), item 246's reading stands.
- **The standing lead did not move** (item 324) — DSpine2 is unmoved since the fifty-sixth pass's
  read: fourteenth GGUF-less pass, file list still safetensors-only, item 158's blocker and its
  362–425 tok/s projection stand. The arXiv RSS flaked (thirty-second).
- **The batch and the nulls** (item 325) — stew675/Crimson/DDG all null or below band; Theblackcat98
  re-surfaced already tallied (item 41). Nothing in the window reaches 600.

**Why no code shipped**: the window's headline is three pricings of families MAD does not carry and
one enforcement example of an invariant MAD already enforces; the plan stands unchanged (**R3 tree
→ S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The
serving route stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is untouched, and
only this session's files were committed.
# PROGRESS — 2026-12-25 session: fifty-eighth web pass — llama.cpp #35876 prices the boundary-sensitive cached-state class in crash form for the first time (lfm3's integrated-SWA cache dies with a deterministic `ret = -3` at a batch boundary when one prefill spans many ubatches — backend-independent, CPU and Vulkan alike) — the ninth sighting of the class, landing as a status line on patches/mtp-draft-kv-window.md; #35877's literal-star JSON-schema grammar fix is the host-side grammar family's third price (MAD carries no schema→grammar conversion); #35464 prices Qwen4's narrow shapes on Adreno OpenCL (260-row hyper-connection projections, 2–8-column GEMVs, width-4 ssm_conv tile — prefill-side, and MAD's own narrow shapes are hand-written fixed-shape kernels already); #35875 fixes a CPU SVE tail predicate on Mamba-1 ssm_scan (MAD's GDN state is 128 — no tail — and MAD has no CPU path); DSpine2's downloads move for the first time without a metadata move (7,457 → 7,904), file list still safetensors-only — the fifteenth GGUF-less pass, item 158's blocker standing; arXiv RSS empty on both cs.CL and cs.LG (thirty-third/thirty-fourth flakes); NInferno unmoved in-window; Crimson unmoved (26954af), stew675/rdna-boosts still 404s (eighth pass), b-tag line unmoved (b10673), r632 stands as newest, DDG's returned band all tallied or the shipped MTP family — docs + one patch status line, no tree code

The user asked for a fresh survey against the 600 tok/s goal. The fifty-eighth pass ran on the
window ≈13:00→13:30 UTC 12-25: the llama.cpp issue/PR list updated in-window (#35877, #35876,
#35875 and #35464 read in full), the Brontir/NInferno issue list (no update in-window — newest
12:41 UTC, all read in earlier passes), the stew675 release API (empty list) and tag line (unmoved
at b10673) and the rdna-boosts API (still 404s — eighth pass), the HF daily-papers API (50 entries)
and the DSpine2 model API (model + file tree), the arXiv RSS (0 bytes on cs.CL and cs.LG), DDG
(three queries: two empty, one returned the general MTP/spec-decoding guide band), plus local
reads: `git fetch crimson` (head unmoved at `26954af`) and `cargo check --workspace` (green).
Findings are in `docs/IDEAS.md` as the fifty-eighth pass (items 326–331).

## Result: no engine code changed; one patch status line

- **The boundary-sensitive cached-state class, ninth sighting, first in crash form** (item 327) —
  #35876's lfm3 integrated-SWA cache answers `Compute error. ret = -3` once a single prefill spans
  many ubatches: deterministic at the batch boundary, identical on CPU and Vulkan (a Maxwell),
  threshold moving under `-b`/`-ub` but never removable, `--swa-full` failing at the first
  boundary. The eight earlier prices answered from cells the boundary did not know about; this one
  ends at the boundary itself. The architecture and backends are not MAD's, but the axis is: MAD's
  tiered K/V cache (T2) and window kernels police the answer side with the bit-gates, the crash
  side rests on the censuses and the parity suite. The status line lands on
  `patches/mtp-draft-kv-window.md`. No new gate.
- **The grammar family's third price** (item 326) — #35877's literal-`"*"` property fix is
  host-side; MAD's template path is a linear walk (`native.rs`), item 246's reading stands.
- **The Adreno narrow-shape census** (item 328) — #35464's gaining shapes are MAD's own (the
  260-row `hc_*_down_inject` projection, the 2–8-column verify GEMVs, the width-4 `ssm_conv`), but
  on a backend MAD does not share and prefill-side (+24.5 % pp512, +2.2 % tg128); MAD carries the
  narrow shapes as hand-written fixed-shape kernels already. The per-shape census rule stands,
  restated from the Adreno side.
- **The CPU SVE tail fix** (item 329) — #35875's whole-vector `ssm_scan` stores past `d_state` have
  no MAD counterpart: GDN state 128 is a multiple of any vector length (no tail), and MAD has no
  CPU path. The fixed-shape specialisations are why the class has no MAD surface.
- **The standing lead moved on downloads only** (item 330) — DSpine2 7,457 → 7,904 with
  lastModified unmoved and the file list still safetensors-only: the fifteenth GGUF-less pass, and
  the first download-only move. Item 158's blocker and its 362–425 tok/s projection stand.
- **The batch and the nulls** (item 331) — NInferno unmoved in-window; the HF papers' re-appearing
  titles all tallied (items 249/242/251 + DESA/Looped WSP); the arXiv RSS flaked twice more;
  stew675/Crimson null as standing; DDG's returned band is the shipped MTP family and the
  expert-parallel-communication family MAD does not carry. Nothing in the window reaches 600.

**Why no code shipped**: the window's headline is a crash-form sighting on an architecture MAD does
not carry (landing as a patch design requirement, not a change), and the rest is families MAD does
not carry or already carries; no safe decode-round lever appeared. The 600 goal's arithmetic stands
as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG4 session's) is
untouched, and only this session's files were committed.# PROGRESS — 2026-12-25 session: sixty-fourth web pass — the DDG band around MAD's own engine lineage surfaces SelfRef/exllamav3-rdna, a ROCm EXL3 fork with measured gfx1100 tunings (projection bundles −3.7 %, act/gnorm folded into the input transform, the GDN b/a projection's weight re-read fixed ~34 → ~5 µs per call) — the GDN-fusion family's next outside price, landing as one status line on patches/gdn-fusion-strata-0007.md (the family stays open on Strata's recipe, referee unchanged; MAD's own `ba` mass is 11.5 µs per round, where the fork's fix would land); routhjim/llama.cpp-lab prices the ragged-verify/adaptive-gate family from the gfx1151 side ("a per-token p_min gate lost every test" on ubatch splits — the I1/S3 closure line); the llama.cpp in-window batch (#35872 the #35860 Vulkan backward fix, #35896/#35886 json-schema-to-grammar pattern classes, #35895 CUDA IQ4_NL get_rows naming qwen4exp's per-layer n-gram table, #31156 graph arenas per topology, #29738 re-updated) is families MAD does not carry or lines already standing; the zubenelakrab/victoralcazardev/jarojarojaro fork band is MAD's own lineage below MAD's band or on the SC117 quant family the KL gate owns (the 7900 XT fork's native Vulkan DFlash2 drafter is an external drafter — the model-change family declined on the guide p.1 fixed-model rule); every standing source unmoved (stew675 r637 newest, NInferno 12:41, DSpine2 16:24 — twenty-first GGUF-less pass, Crimson 26954af); arXiv RSS flaked on both feeds; HF papers with no MoE/spec/GDN/KV lever — docs + one patch status line, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-fourth pass ran on the
window ≈18:00→18:30 UTC 12-25: DDG/Tavily (four queries, all returned), the llama.cpp list updated
in-window (#35872, #35896, #35886, #35895, #31156 read in full; #29738 tallied as re-updated), the
SelfRef/exllamav3-rdna and routhjim/llama.cpp-lab repo states and read-me bands, the fork-band repo
states (zubenelakrab, victoralcazardev, jarojarojaro, ryanmurf), the HF daily-papers API (25), the
arXiv RSS (892 bytes on both feeds), the standing-source APIs (stew675 releases/tags/commits,
NInferno, DSpine2 + file tree), `git fetch crimson` (unmoved at `26954af`), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-fourth pass (items 359–363);
the full report is appended to `docs/PROGRESS.md`.

## Result: no engine code changed; one patch status line

- **The GDN-fusion family's next outside price, on MAD's own card generation** (item 359) —
  SelfRef/exllamav3-rdna (ROCm, last push 12-06) carries measured gfx1100 tunings: projection
  bundles as one launch (−3.7 % on the XTX), act/gnorm folds into the next matmul's input
  transform, and the GDN b/a projection's per-token re-read of the 1 MB weight fixed to one packed
  pass (~34 → ~5 µs). MAD's side of the same family is already measured end to end — three
  bit-exact negatives rejected by the endpoint referee, the trial space closed 2026-12-19 — and
  MAD's round mass table puts `ba` at 11.5 µs, two orders of magnitude below the mass the fork's
  fix buys. The status line lands on `patches/gdn-fusion-strata-0007.md`; the family stays open on
  Strata's recipe with the referee unchanged.
- **The ragged-verify price from gfx1151** (item 360) — routhjim/llama.cpp-lab: mixed draft lengths
  split the decode into small ubatches (~205 ms per step) and a per-token `p_min` gate "lost every
  test" because of that — the adaptive/verify-shape family's failure mode priced from the Strix
  Halo side; the I1/S3 closures stand. The dense-dominance row (57 % dense vs 21 % experts at np1)
  corroborates MAD's own single-stream expert-union accounting; the n-gram row joins NInferno
  #1789's reading.
- **The llama.cpp in-window batch** (item 361) — #35872 (the #35860 Vulkan backward-strided fix —
  item 278's training-path tally; the support-predicate shape joins the "validate at the boundary"
  line), #35896/#35886 (json-schema-to-grammar pattern classes — the host-side grammar family's
  next price), #35895 (CUDA IQ4_NL get_rows for non-256-multiple rows, naming qwen4exp's
  `per_layer_token_embd.weight` — CUDA, and MAD's IQ4_NL path is fixed-shape under the per-shape
  census), #31156 (graph arenas per topology — the graph family absent by construction, item 253's
  tally stands), #29738 re-updated (server-side slot save/restore, tallied at the fifty-eighth
  pass).
- **The fork band around MAD's own lineage** (item 362) — zubenelakrab's 7900 XT fork carries a
  native Vulkan DFlash2 drafter (7 drafts in 0.95 ms): an external model file, the model-change
  family declined on the guide p.1 fixed-model rule (DFlash2 died on MAD's own CPU-reference gate;
  DF8's note stands), and the SC117 quants are the KL gate's family. jarojarojaro (254.7 t/s) and
  victoralcazardev (179–260 t/s to 337K) are below MAD's band; ryanmurf/qwen-kernel is pre-window;
  the news band (5090/Basalt/Strix Halo/GB10) is NVIDIA hardware, external engines, or below the
  band.
- **The standing sources and the nulls** (item 363) — stew675 r637 newest with the commit list quiet
  since 16:47 UTC (item 344's read stands); NInferno unmoved; DSpine2 unmoved — the twenty-first
  GGUF-less pass, item 158's blocker and its 362–425 tok/s projection standing; Crimson unmoved;
  arXiv RSS flaked twice more; the HF papers' re-appearing titles all tallied.

**Why no code shipped**: the window's headline is an outside price on a family MAD has already
measured to closure on its own side — the fork's b/a win is priced against an upstream kernel shape
MAD never carried, and the launch-folding premise is the one the endpoint referee rejected here.
Everything else lands on closed, declined or not-carried families. The 600 goal's arithmetic stands
as item 162 priced it (≈4.7 committed tokens in the 7.79 ms round) and the plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind
them). The serving route stayed up and the card was not touched; the only build command run was
`cargo check --workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is
untouched, and only this session's files were committed.
# PROGRESS — 2026-12-25 session: sixty-fifth web pass — the standing drafter lead moves: stew675 r638 in-window (commit `da8b38e9`, 18:58 UTC; tag still prepared, newest published stays r637) — PR #646 integrated: a head-128 GQA-16 q8_0-K RDNA3 WMMA attention kernel + one-launch DFlash-2 conv fusion on gfx1100 with Muse Glimmer 1.5 30B — lossy by its own record (KLD ≈4e-4, greedy differs at 48K/108K), wrong shape for MAD's sparse-indexer attention on Vulkan, off the round's critical path, external-drafter half declined — docs only, no code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-fifth pass ran on the
window ≈18:30→19:00 UTC 12-25: DDG (two queries, one returned), the llama.cpp list updated
in-window (#35898, #35899, #35897 read in full), the stew675 commit list and PR #646's
README/RESOLUTION/benchmark record (read in full), the NInferno issue list, the DSpine2 model
API + file tree, the HF daily-papers API (25), the arXiv RSS (0 bytes on both feeds),
`git fetch crimson` (unmoved at `26954af`), and `cargo check --workspace` (green). Findings are
in `docs/IDEAS.md` as the sixty-fifth pass (items 364–367).

## Result: no engine code changed; docs only, no patch line

- **The standing drafter lead moves — PR #646 on MAD's own card generation** (item 364) —
  stew675 r638 integrates a head-128 GQA-16 q8_0-K RDNA3 WMMA attention kernel (prefill from 192
  tokens, decode/verify 1..8, fixed 96-part key partition; prefill +5/+11/+18 % at 8K/48K/108K
  re-measured +3.5 % pp2048 / +0.8 % tg64 at review, VRAM ≈400 MiB lower) plus a one-launch
  DFlash-2 draft-conv fusion, measured on a 7900 XTX with Muse Glimmer 1.5 30B UD-Q4_K_XL and its
  DFlash2 drafter. Three families, none open on MAD's side: the kernel is lossy by its own record
  (f32 accumulation, KLD 0.00042–0.00044, 98.8 % same-top-p, greedy text differs at 48K/108K — a
  rounding change is the KL gate's family); its shape does not match MAD's side (MAD's
  full-attention layers are the sparse-indexer shape — 4 heads × 128, top-k 2048 — over 10 layers
  of a 41-block hybrid, on hand-written Vulkan, not dense 32-on-2 GQA on ROCm WMMA); and MAD's
  round is bandwidth-bound on trunk-dense + expert weights (item 162: ≈4.7 committed tokens in the
  7.79 ms round) with attention off the critical path at single-stream depth 2 — the fork's own
  re-measured decode side (+0.8 % tg64 at 2K) confirms it. The conv half is an external drafter —
  the guide p.1 model-change family declined (MAD's drafter is the in-file MTP block; DFlash2 died
  on MAD's own CPU-reference gate, DF8's note stands). Glimmer is MAD's plan-only second-model
  track (MG0–MG8, no code): if it ever runs, this kernel is the first place to look and the lossy
  verdict gets re-priced against MAD's own gates. The review adaptations are worth keeping as
  lines: the packed-mask finite-bias fix (6 failing cases → 7991/7991) and the width-purity fix
  (boundary maxdiff 0.2251 → 0 at a fixed partition stride) are two more prices on the
  validate-at-the-boundary line; the WMMA codegen note (clang splitting 32-bit-word operands into
  `v_lshrrev_b32`/`v_mov_b16` pairs, an empty asm barrier avoiding it, 30.5 → 26.9 ms) is a
  ROCm-clang observation with no Vulkan counterpart. No code, no patch line — no open MAD patch
  family corresponds.
- **The llama.cpp in-window batch** (item 365) — #35898 (the server saves the outgoing
  conversation to the RAM prompt cache when another conversation takes the slot and ≥256 tokens
  would be lost; 7k re-processed tokens per switch → 25, turn 2.7–4.1 s → 1.2–1.7 s on two 21k
  conversations sharing a 14.5k system prompt, greedy matching the no-cache run): the server-side
  cached-state family, absent by construction on MAD's one-worker queue — one more price on the
  boundary-sensitive cached-state class line (`patches/mtp-draft-kv-window.md`'s family). #35899
  (OpenCL Conv3D_GMEM routed through `create_buffer_with_properties` so ggml-opencl does not
  reference the OpenCL 3.0 symbol directly; startup on OpenCL 2.0 Adreno, silent fallback to the
  standard conv3d kernel): a backend MAD does not carry; the guard shape joins the measure-first
  line. #35897 (causal `Gemma3TextModel` checkpoints convert as `gemma3`, the bidirectional graph
  giving cosine 0.55–0.81 vs transformers): the converter family, n/a — MAD ships one fixed GGUF
  and its registry validates at the boundary.
- **The DDG band and the nulls** (items 366–367) — SpecMoE/SP-MoE re-surfaces (arXiv:2604.10152,
  offload-prefetch class, item 136's tally stands under the VRAM-resident rule); wiseaser's
  8 GB-card run (RTX 3060, 70–87 t/s), the Niko1221/Strata q4_lite recipe on 3× V100 (multi-GPU,
  `research/12`'s territory), the szafranski Qwen3.8-27B tuning log (different model) and
  luochenyi2025/AMD-Engine-7900XTX (a fork of MAD's own lineage carrying the implementation
  guide) are all tallied, below the band, or confirmation of the engine shape. NInferno unmoved
  (12:41 UTC; #1780–#1789 read in earlier passes); DSpine2 unmoved — the twenty-second GGUF-less
  pass, item 158's blocker and its 362–425 tok/s projection standing; Crimson unmoved (`26954af`,
  item 277's merge queue stands); arXiv RSS empty on both feeds; HF papers with no MoE/spec/GDN/KV
  lever (The 2KB Token and Looped WSP re-appearing, both tallied).

**Why no code shipped**: the window's one genuinely new fact is an outside price on the
attention-kernel family from MAD's own card generation — and it lands on MAD's side as a lossy,
wrong-shape, off-critical-path kernel for a plan-only second model, with an external-drafter half
the records decline. There is no safe tree change here and nothing that could break the engine.
The 600 goal's arithmetic stands as item 162 priced it and the plan stands unchanged (**R3 tree →
S5(c)**, with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them). The
serving route stayed up and the card was not touched; the only build command run was `cargo check
--workspace` (green). The pre-existing dirty worktree (the Glimmer MG session's) is untouched,
and only this session's files were committed.
# PROGRESS — 2026-12-25 session: sixty-sixth web pass — a ROCm-side 4× decode headline on MAD's exact card and model (ROCm/plasm PR #114) resolves as a VRAM-spill fix whose premise the VRAM-resident rule declines and whose KFD placement family is absent by construction on MAD's Vulkan path; kernel-anvil prices the profile-guided per-shape kernel-config family and lands as the methodology note on the occupancy patch's card sweep; citri re-prices the Vulkan-on-XTX band below MAD's — docs + one patch status line, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-sixth pass ran on the
window ≈19:00→20:00 UTC 12-25: DDG (three queries), the GitHub commit/repo search (`hot buffers`
Qwen4, `citri`), ROCm/plasm PR #114's body read in full, kazuho/citri's README, the llama.cpp
list updated in-window (#34109, #35888 read; #33639 re-updated), the standing-source APIs (stew675
releases + commits — both 404 again, Brontir/NInferno issue list — unmoved 12:41 UTC, DSpine2
model API + file tree — unmoved 16:24 UTC, safetensors-only, the twenty-third GGUF-less pass),
`git fetch crimson` (unmoved at `26954af`), the arXiv RSS (0 bytes on cs.CL), and `cargo check
--workspace` (green). Findings are in `docs/IDEAS.md` as the sixty-sixth pass (items 368–372).

## What the window added

- **ROCm/plasm PR #114** (item 368) — the headline: 4.02× decode (58.27 → 234.30 tok/s) and
  6.73× TTFT on an RX 7900 XTX with Qwen4-35B-A3B, by keeping the hot repack buffer and the
  kernarg arena in VRAM (spill whole-GiB chunks first; kernargs in uncached PUBLIC VRAM). The
  premise is a Q4_K_M build that does not fit 24 GiB — MAD serves UD-IQ4_XS VRAM-resident at
  131072 with 657 MiB free, so there is no spill to fix; the mechanism is ROCm KFD placement,
  absent by construction on MAD's Vulkan path; its 234 tok/s ceiling is below MAD's 270–370
  band. The transfer is the sizing heuristic — spill the largest chunks first so the per-step
  hot buffers stay resident — the second outside price of the buffer-sizing rule stew675 r637
  carried.
- **apollosenvy/kernel-anvil** (item 369) — profile-guided per-shape GEMV config generation for
  llama.cpp on ROCm/Triton; the runtime kernel-config family MAD does not carry (fixed-shape
  Vulkan, per-shape census), and its claim sits in an underfit regime far below MAD's band. The
  transfer is methodological and lands as one status line on `patches/rdna3-few-waves-occupancy.md`:
  a guided per-shape cap sweep is the instrument that makes #636's "every shape is its own
  measurement" census affordable across the seven 192-VGPR shipped shapes — a candidate-list
  generator, never a verdict, under the patch's own gates.
- **kazuho/citri-qwen4-rx7900xtx** (item 370) — an independent Vulkan Qwen4 engine on exactly
  this card (IQ3_XXS + external DFlash2, 256K window): decode 170–304 tok/s, below MAD's band;
  its two distinguishing arms are the quant-change family (the KL gate's) and the external-drafter
  family (guide p.1 declined). A below-band re-price and one more engine-shape confirmation.
- **The batch and the nulls** (items 371–372) — llama.cpp #34109 prices the closed adaptive-depth
  family from outside a fourth time; #35888/#33639 are tallied families; the DDG band (Backboard's
  114k tok/s batch-throughput regime, AMD's APU day-0 numbers, Junie Local's expert-cache story,
  the RTX 3060 run) is all closed-family or below the band; stew675's API 404s again on both
  endpoints; NInferno, DSpine2 and Crimson all unmoved; arXiv RSS flaked.

## Why no engine code shipped

Every item in the window lands on a family the records closed (adaptive depth, offload/VRAM-resident,
quant change, external drafter), a backend MAD does not carry (ROCm KFD placement, llama.cpp runtime
configs), or a band below MAD's. The one open MAD patch family the window touches — the occupancy
cap — is kernel work whose every step past the cache needs the card as referee; shipping a cap blind
would break the bit-identity and no-spill gates the patch itself sets. The plan stands unchanged
(**R3 tree → S5(c)**, with the item-18 occupancy knob — now with a profiling instrument noted beside
it — and the I2 step-3 A/B on the card list behind them). The serving route stayed up and the card
was not touched; the only build command run was `cargo check --workspace` (green). The pre-existing
dirty worktree (the Glimmer MG session's) is untouched, and only this session's files were committed.
