# Tool registry, routing and KV cache · TR00–TR18

Requested 2026-12-15, built on `feat/harness-tool-routing`, merged into `harness` 2026-12-16. [Contract](../docs/tool-routing-contract.md) ·
[Report](../docs/tool-routing-report.md). Routing is off by default. TR10 applies to greedy text requests with tools
even when routing is off. Each tick records its measurement or test. [TR11–TR18](#open-findings--tr11tr18) remain open;
the host-side parts of TR11 and TR12 are in (2026-12-20) and of TR13 too (2026-12-25, `--tool-routing auto`), their
bars still need a card run. TR14, TR15 and TR16 are done (2026-12-25; `9377ab9`, `e7393b0` + the TR15 card bar).

**Question.** How can a local coding agent use many tools without losing time to wrong choices, extra model rounds or
repeated prefill? Solved tasks decide first. Time, memory and simplicity decide between equals.

## Bars, fixed before the first card run

1. **Correctness (P0).** No unauthorized effect, no repeated write, no false claim about tests. No difference in tool
   calls between reused and fresh inference that the fresh run does not also show against itself.
2. **Off means off (P0).** Request bodies equal the base client's byte for byte. No encoder is loaded.
3. **Fallback (P0).** Missing weights, a damaged bundle, a stopped server or a timeout leave a working BM25 or core path.
4. **Selection (P1).** Coverage and schema tokens are reported together. A better retrieval score alone releases nothing.
5. **Product (P1).** Primary suite: BFCL requests over the pooled catalog, official checker. Reference C (BM25),
   candidate E (hybrid), both at K = 5. An improvement needs a 95% interval above zero. "Not inferior" needs a lower
   bound above −2 points.
6. **Cache.** A strategy has to solve every turn of the six-turn sequence. Among those, the smallest measured prefill
   time over the sequence at 32K and 128K wins. Parity (bar 1) can veto it.
7. **Simplicity.** BM25 stays the standard if the hybrid shows no product gain in bar 5.
8. **Cost.** Selection p95 at most 10 ms with 1,000 tools, 64 tokens and one worker. At most 200 MiB more memory.

## Boxes

- [x] **TR00 · Base and worktree.** `harness` at 16b80cc plus the open H19 sources as one commit, later merged with the
  committed H19 (61a8e31), which was identical, and on 2026-12-16 with `harness` 15c0d39. MCP, skills, engine control and
  the chat dispatcher are now the ones from `harness`.
- [x] **TR01 · Baseline.** Base client saved as `runs/tool-routing/bin/r0-cli`. Five requests over four turns equal
  byte for byte (T01). Events carry IDs, counts and times, no prompts and no arguments.
- [x] **TR02 · Registry.** `crates/routing`. T02–T04, T17 and the schema tests pass.
- [x] **TR03 · Native actions.** `--direct-intents` answers status, context, settings and one-task swarm requests on the
  host. 163 of 163 such lines routed and 0 of 140 tasks answered directly, in both halves, 1.3 µs per line. The lines
  and the rules have the same author, so the held-out half is weaker evidence than it looks. This also covers
  [H26](2026-12-15-harness.md).
- [x] **TR04 · Search.** BM25, budget, conflict report, bounded `tool_search`, `agent catalog`.
- [x] **TR05 · Blink and the trained head.** Vectors match Model2Vec (largest cosine error 4.4e-7, no rank change). The
  linear head does not beat the untrained hybrid on unseen families (1 win, 0 losses, 70 ties at K = 5). Shadow only.
- [x] **TR06 · KV cache.** Before TR10, prefill over six turns at 120K took 28.8 s with K3, 29.8 s with K0,
  168.0 s with K2 and 191.7 s with K1. K0 needed fewer rounds than K3. TR10 restored parity at 4K and 32K
  under the original bar 1. Parity at 120K is still part of TR18.
- [x] **TR07 · Comparison.** Seven arms, 168 trials: everything 24/24, BM25 23, hybrid 23, Blink 22, base client 10.
  BFCL pool: everything 55/67, hybrid 50, Blink 49, BM25 47. The K3 trial that ended in refusals failed again in the
  control run. Refusals now name the usable handles, tested without the model, not yet on the card.
- [x] **TR08 · Evaluation.** Bar 5 not met: hybrid against BM25 +4.5 points, −1.5 to +11.9. By bar 7 BM25 stays the
  standard search. Showing everything beats both while it fits. Verdicts in the [report](../docs/tool-routing-report.md).
- [x] **TR09 · Runner.** `tools/tool-routing/run`, CI step, freeze and import path for an independent operator.

- [x] **TR10 · Cache parity on the local XTX, 2026-12-16.** With the old policy 6 of 74 reused pairs differed,
  including 3 changed calls. K0 showed the problem with a fixed tool list. Cold replays using the original warm
  prefill batches and single steps reproduced all six outputs and first-token logits bit for bit. The server now
  reuses only checkpoints reached through the same batches as a cold start for greedy text requests with tools.
  The [T20 control](../docs/tool-routing-report.md#cache-parity-t20) matched text and calls on all 94 pairs,
  retained all 74 hits and reused 97.9% of the previous cached tokens. Bar 1 stands unchanged.

## Open findings · TR11–TR18

Found while building and measuring TR00–TR09. The order is the priority. Boxes tagged `card` need a run on the GPU.

- [ ] **TR11 · card · Handles (K3): the fix for refused calls is not measured.**
  *Evidence.* `manual-limit` with seed 11 failed in both card runs: five unknown handles, one missing, five searches over
  the limit. Refusals now name the usable handles. That is tested only with a scripted model. Why Qwen wrote wrong
  handles is open. Trials now keep the refused calls (`refused_calls`).
  *Do.* Run the eight catalog tasks with K3 and five seeds. Read the refused calls. If the model writes the tool name in
  place of the handle, consider accepting the name of a tool that was handed out, with the same checks.
  *Bar.* No trial ends in the round limit because of refusals, and K3 solves as many as E with schemas.
  *Host side, 2026-12-20.* The refusal fix is in and covered without the model: a refused `invoke_tool` and a spent
  search name the handles that work. One dead end remained and is closed: a search refused while no handle is open
  named handles that do not exist; it now says that no handle is open and points at the visible tools
  (`test_a_spent_search_without_handles_names_no_dead_end`). Accepting a tool name in place of a handle stays a
  decision for after the card data, not code. **Ready for the card run:** the eight catalog tasks with K3 and five
  seeds, then read the `refused_calls`.
- [ ] **TR12 · card · The model does not look for a tool it cannot see.**
  *Evidence.* Three of the four lost trials with shown schemas had no search at all (Blink 2, hybrid 1). In one the answer
  said that there is no security advisory, although a hidden tool would have shown it. BFCL: the needed function was
  missing for 3 (hybrid) and 6 (BM25) of 67 requests, and none of those was answered correctly.
  *Do.* Say in the tool block that tools are hidden and from which sources. Try one search by the host when the ranking is
  unclear (`unclear` is already recorded).
  *Bar.* No answer claims that something does not exist while a hidden tool covers it. No more needless calls on tasks
  that need no tool.
  *Host side, 2026-12-20.* Both items are in. The tool block now says that the catalog holds N tools from named sources
  and that not all of them are shown, in every mode that selects; `all` and the fixed block keep their measured text
  (`test_t12_the_tool_block_names_the_hidden_tools_and_sources`, Rust
  `the_tool_block_says_when_tools_are_hidden`). A selection that comes out `unclear` gets one wider host-side pass over
  the same ranking inside the same budget, recorded as `widened` in the event
  (`an_unclear_selection_gets_one_wider_host_side_pass`). **Ready for the card run:** the bar needs the twelve tasks
  and the BFCL pool again. The block text changed, so the card numbers of the selecting arms do not carry over.
- [ ] **TR13 · host + card · Choose a sensible mode by itself.**
  *Evidence.* The best result needs the right options by hand. Everything shown solved 24/24 and won on BFCL with 188
  functions (33,700 prompt tokens). Today the user has to pick `all`, `bm25` and the cache strategy, and the default
  `--tool-cache k2` costs about six times the prefill of K0 or K3 at 120K (168.0 s against 29.8 and 28.8 s).
  *Do.* Add `--tool-routing auto`: everything while the schemas fit a token limit, otherwise BM25 with a stable block.
  Measure the limit between 34K tokens and the window. Change the `k2` default after TR10 and TR11.
  *Bar.* On the twelve tasks and the BFCL pool `auto` is not worse than the better of the two fixed modes.
  *Host side, 2026-12-25.* `--tool-routing auto` is in: the router resolves it per request to `all` while the catalog's
  schemas fit `AUTO_LIMIT` (40,960 estimated tokens, above the measured 33,700-token BFCL winner and far below the
  131072 window until the card run fixes the real limit) and to BM25 selection past it. The event reports `variant:
  auto` and the cache as K0 when everything fits. Two model-free tests cover both sides of the limit; the whole agent
  suite passes. **The bar still needs the card run**, and the limit itself is the measurement this box owes.
- [x] **TR14 · host · Nobody notices that Blink is missing.**
  *Evidence.* `cargo build -p cli` has no `blink` feature. `--tool-routing hybrid` then ranks with BM25, exits with 0 and
  prints nothing. Only `fallback` in the session event says so. With Blink the first request waits about 175 ms for the
  weights.
  *Do.* One line on stderr and one event for the terminal when the chosen mode cannot run. Load the weights at startup.
  *Bar.* A test for missing feature, missing weights and damaged bundle sees the message once. First request below 10 ms.
  *Done 2026-12-25 (commit `9377ab9`).* `Shared::open` records the asked mode, starts the encoder and warms it
  (`Ranker::warm`); a mode that cannot run says why once on stderr and once as a welcome note, then falls back to BM25.
  Four model-free tests cover missing weights, unreadable weights, a damaged bundle and the sub-10 ms first request.
- [x] **TR15 · host + card · `/plan` and `/review` evaluate the whole prompt twice.**
  *Evidence.* Both take the edit tools out of the tool block, which is the start of the prompt. The block changes on the
  way in and on the way back, in every mode including `all` and without routing. A cold prompt of 127,839 tokens takes
  24.9 s. They also clear the handles of the conversation.
  *Do.* Keep the block and refuse edits in the gate, which already checks rights before every call.
  *Bar.* Same tool block before, during and after. No edit runs during `/plan` or `/review`.
  *Host side, 2026-12-25.* `/plan` and `/review` keep the tool block untouched and set `Policy::read_only`; the edit
  tools are refused at the call (`"read only"`). Covered end to end by
  `tools/tool-routing/tests/test_native.py::test_tr15_plan_keeps_the_tool_block_and_refuses_edits_at_the_call`.
  *Done 2026-12-25 (host `e7393b0`, card bar on the live route).* Both actions keep an identical `selected` list across
  every request (`/plan`: 5 events, 92 tools; `/review`: 6 events), the whole prefix is reused across the boundary
  (prompt_n 141–482 against prefix_n 7.7–8.6k, prefill 76–91 ms — no re-prefill), and only read tools run
  (`list_files`, `read_range`, `git_diff`, `search`); `calc.py` stays untouched in both runs. Data under
  `bench/results/tr15-card-20261225-201529/`.
- [x] **TR16 · host · Routing in the terminal interface.**
  *Evidence.* Merged after the interface was built. Covered by tests: `run`, line `chat`, a session change and the event
  stream. Not covered: the full-screen interface. It shows neither which tools were chosen nor a refusal as such, and a
  question from `request_user_input` looks like a normal answer. A found MCP tool still needs `/mcp load` and
  `/mcp allow` typed with the exact arguments, which costs a round.
  *Do.* Show mode, chosen tools and fallback in the tool view. Mark `needs_input`. Offer load and allow for the refused
  call as one confirmation with the arguments visible.
  *Bar.* PTY tests for all four. No call runs without the same approval as today.
  *Done 2026-12-25 (commit `9377ab9`).* The `/tools` view leads with the routing summary (mode, chosen, fallback); a
  `needs_input` question is marked as waiting, not as an incomplete turn; a refused MCP call opens one confirmation
  (`/mcp approve SERVER NAME ARGS`, arguments visible) that loads and approves in a step. Three PTY tests and three
  unit tests cover it; the refusal message contract is unchanged.
- [ ] **TR17 · card · Too little data to choose between BM25, Blink and the trained head.**
  *Evidence.* Hybrid against BM25: +4.5 points, 95% interval −1.5 to +11.9, 67 requests (4 won, 1 lost). Twelve agent
  tasks cannot separate arms that differ by one or two. K1, K2+K3 and the trained head never ran on agent tasks. The
  own queries, tasks and direct lines have the same author as the code, and the labels of the trained head are synthetic.
  782 BFCL requests were left out because one name stands for several versions of a function.
  *Do.* Fix a larger sample before the run. Rename the colliding functions by version instead of leaving them out. Collect
  tool labels from real sessions, locally and only with consent. Have someone else write German and English direct lines
  ([H26](2026-12-15-harness.md)).
  *Bar.* Bar 5 as fixed above. BM25 stays the standard until it is met.
- [ ] **TR18 · card · Cases that never ran.**
  Prompts at 256K, two slots, reuse against cold at 120K, for K1 above 4K and for K2+K3, a changed image, adapter or draft depth (T18).
  Only TR10 ran on the card after the merge with the terminal interface. The model-free suites pass after it.
  *Bar.* Each case has a result or a written reason why it cannot run here. One smoke run per mode with the merged build.

## Blocked or not ours

- Terminal-Bench, SWE-bench Live, ToolBench, τ-Bench: BLOCKED, no task data installed and no download ordered.
- A blind holdout belongs to the [independent operator](../docs/decision/operator.md).
- In the supplied BFCL setting Qwen called a function in 13 of 40 cases where none fits. That is the model, not routing.
  The gate stops wrong arguments and missing rights, it cannot stop a needless but valid read.
