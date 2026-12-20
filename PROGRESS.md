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