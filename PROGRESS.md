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