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