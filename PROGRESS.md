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