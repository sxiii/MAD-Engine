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