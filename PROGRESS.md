# PROGRESS — 2026-12-21 session: box-closing — RK1 dead by measurement, WD1 + card-cycle tooling landed

The user asked to close as many TODO boxes as possible today. This session closed/advanced the
RK family to its measured verdict, landed the parallel card session's shipped work (WD1 web
dashboard, router BF16 repack, card-cycle tooling, q35 bisect scripts), and rotated the
twenty-third web pass into `docs/PROGRESS.md`.

## What shipped

- **RK1 closed dead, measured** (`docs/TODO.md`, RK0/RK1 boxes). `tools/kv_residual_sweep.py`
  swept 27 reference strategies (window 32/64/128 × stride 16/32/64 × top-M 2/4/8) on the RK0
  dump (8192 tokens of `long128k`, 10 trunk attention layers, F16 cells;
  `bench/results/RK1-20261221/sweep.txt`). **No configuration passes the bar**: best bytes ratio
  0.537 against the ≤ 0.5 bar (the uncompressed Q8 reference share alone puts residual+Q4 over
  the line), best median MSE 7.5e-3 against Q8_0's 4.5e-5 (~166× worse), 0/20 planes pass MSE.
  Direction cosine survives (0.996–0.998), so residual+Q4 could only live on as a quality
  experiment through the KL / `long_quality` gates — likely-negative kernel work, not a bytes
  win. RK2 (learned MLP compressor) is the only remaining path; it is a training-infrastructure
  project, not a patch, and starts only if long-context VRAM/PCIe pressure demands it.
- **WD1 web dashboard landed** (parallel session's work, this commit): `--web` / `--web-port`
  serve the server stats (VRAM, tok/s, live requests, context fill, power) on their own port
  (`crates/server/src/web.rs` + `web/`). Shipped as the interim fix for the card-cycle
  TUI-visibility problem.
- **Router BF16 lossless repack** (`crates/model/src/load.rs`, `repack_router_bf16`): `ffn_gate_inp`
  is repacked F32→BF16 at load time; `moe.rs` accepts both types.
- **Card tooling landed**: `tools/card-cycle.sh` (auto-stop/auto-start card cycle with VRAM wait
  and wedged-card abort rc 125, route restore in screen, `--detach`/`--no-restore`),
  `tools/attach-mad-server.sh`, `tools/run-qwen4-route-262k.sh`, `tools/kv_residual_probe.py`,
  `tools/kv_residual_sweep.py`, `tools/q35-needle-bisect{,2}.sh`, and `examples/kv_dump.rs`
  (KV cell dump for the RK probes).
- **QM5 progressed** (parallel session's runs, recorded in `docs/TODO.md`): gate 1 PASS; gate 2's
  GPU reset root-caused as **LOAD-bound, not depth-bound** — every death is 100–140 s into
  sustained near-max load on a different compute ring, ring reset always succeeds, card healthy
  after. Next steps need the user: a sudo devcoredump saver on the next hang (the kernel drops
  the dump after 5 min) plus a sustained-load soak.
- **R3 stays closed with measurement**: the spec tree is 3.6–10.2 % slower on every class,
  `--spec-tree` default off; the long-class parity bug (nv>512) must be root-caused before any
  default-enable.
- **Lint fixes on the incoming code**: `load.rs` `manual_is_multiple_of`, `kv_dump.rs` operator
  precedence, `cargo fmt --all` — gates green before commit.

- **Perf smoke before dangerous runs** (user suggestion, same session): `tools/perf-smoke.sh` +
  the rule in `bench/PROTOCOL.md` — before any run that risks GPU state (QM5 devcoredump capture,
  soak, bisect rerun), take a 3-seed `bench-endpoint` smoke against the live route as canary and
  "before" snapshot; repeat after. First recorded smoke `bench/results/smoke-20261221-0317/`:
  decode median copy 312 / long 333 / reason 310 tok/s, prefill 5153 (long), trunk_wait
  6876–7224 µs — matches the R3 trunk measurement (7221 µs), no regression from today's commits;
  two runs agree within ~1 tok/s. The QM5 box's next steps now reference it.
- **Card-cycle restart on the fresh build + confirmation smokes** (03:24, user: run it myself
  with the stop algorithm): the live route ran the pre-03:06 binary — the file had been replaced
  under it (`readlink` showed `(deleted)`) — and `card-cycle.sh`'s exe filter missed exactly that
  case, so the route would not have been captured and the restore would have brought up the wrong
  default config. Fixed (strip ` (deleted)` before comparing; `74c631d`, dry-run-verified against
  the live pid before the cycle), then ran the cycle: route captured (ctx 307200), card freed
  (VRAM 998 MB after kill), route restored inside screen `mad-engine` with its own config +
  `--hud`, `/v1/models` served, kernel journal quiet after (no resets/faults). Confirmation
  smokes on the fresh binary (`bench/results/smoke-20261221-0326/`, `-0327/`): decode medians
  copy 312 / long 333 / reason 309–310 tok/s and trunk_wait 6876/7217/6876 µs — identical to the
  old-binary smoke, **no decode regression from today's commits** (the 600 tok/s target metric).
  Prefill medians are 4–6 % lower on copy/reason (4823–4844 / 3421–3530 vs 5165 / 3650 tok/s;
  copy TTFT bimodal 266→280 ms across seeds) — not isolated: candidates are the `--hud` screen
  tty, sustained-load clock/thermal state, host cache state; a controlled `bench-prefill.sh` A/B
  would settle it if prefill ever matters for a box.

## Incidents

- **Duplicate bisect run**: I relaunched `q35-needle-bisect2.sh` without re-reading the whole QM5
  box; the parallel session had already run it and recorded the LOAD-bound verdict. The cycle's
  route restore then failed (screen output goes to no file), so the serving route stayed down
  until the user relaunched it manually at 03:03 with `--ctx 307200`. Lesson recorded: read whole
  boxes before acting; never rerun a bisect whose box already has results.
- **Session crash**: this goose session crashed shortly after the 02:57 card-cycle launch; the
  user restarted it manually. The recovery/wake mechanism is still not perfectly debugged.
  Mitigation adopted: **commit all work before launching long card cycles**.

## Gates

`./check.sh --quick` green before this commit: file-length + lint-mods + lint-server-flags +
`cargo fmt --check` + `cargo clippy --workspace --all-targets -D warnings` + quick tests
(the engine never ran with a model in this session; the card was touched only through
`tools/card-cycle.sh` cycles earlier in the day).

## Not done / next

- QM5 devcoredump capture needs the user to run the saver with sudo on the next hang.
- RK2 only if long-context pressure demands it (T4 −7.4 % at 250K+ is the only measured one).
- WD2 (chat UI) and O2 (per-window expert log) remain open boxes.