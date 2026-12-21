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