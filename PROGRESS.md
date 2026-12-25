# PROGRESS — 2026-12-25 session: sixty-eighth web pass — a quiet window on every axis: the standing drafter source has not moved since r639, the nine in-window llama.cpp updates land on no MAD axis (the one worth reading, #30954's RPC + Vulkan tensor-split lifetime crash, runs on machinery MAD does not carry and widens the cached-state class rule beside r636's), DSpine2's twenty-fifth GGUF-less pass, both arXiv feeds flaked, the HF papers and the DDG band all tallied — docs + one patch status line, no engine code

The user asked for a fresh survey against the 600 tok/s goal. The sixty-eighth pass ran on the
window ≈20:30→21:00 UTC 12-25: the llama.cpp issue/PR list updated since 20:30 UTC (9 entries —
#30954 and #35905 read in full, the rest from their abstracts), the stew675 release and commit APIs
(unmoved since r639; #650's closure read), Brontir/NInferno's issue list since 20:30 (empty), the
DSpine2 model API, `git fetch crimson` (unmoved at `26954af`), the arXiv RSS on cs.CL and cs.LG
(0 items each), the HF daily-papers API (50 entries) and three DDG sweeps. Findings are in
`docs/IDEAS.md` as the sixty-eighth pass (items 378–380).

## What the window added

- **#30954** (item 378) — the window's one substantive item: RPC + Vulkan tensor splitting crashes
  reproducibly because `rpc_server::comm_allreduce()`'s temporary reduction graph tensors (in a
  function-local `ggml_context_ptr`) stay recorded in Vulkan's `unsynced_nodes_read/written`
  dependency sets after the context is freed, and the next graph's dependency check dereferences
  dead metadata; a one-line sync before the context dies fixes it. Read against the class ledger, it
  is the **cached-state / dangling-view class's second lifetime-side price** after r636 (item 334),
  and it lands as one status line on `patches/mtp-draft-kv-window.md` — the class's home — widening
  the rule: a recorded dependency set must not outlive the context that owns it. MAD carries neither
  axis of the machinery (no RPC — one worker, one queue, one device; no graph dependency tracking on
  the hand-written Vulkan path), so there is no counterpart to fix.
- **The batch** (item 379) — #35905 (Metal TQ1_0 few-row MMA, op-level on one Apple device),
  #35904 (G9v3-39A5B conversion — model-change family), #35903 (json-schema node cap — the
  host-side grammar family's next price; MAD's template path is linear), #35681 (Vulkan
  `SIGMOID_BACK` — training-path, MAD ships inference-only), #34259 (test-only). #35902 was tallied
  at the sixty-seventh pass and its in-window update changes nothing.
- **The standing sources and the nulls** (item 380) — stew675 unmoved since r639 (item 373's
  reading stands as its latest state); NInferno unmoved (12:41 UTC, nothing updated in-window);
  DSpine2 unmoved and still safetensors-only — the **twenty-fifth GGUF-less pass**, item 158's
  blocker and its 362–425 tok/s projection standing; Crimson unmoved (`26954af`), item 277's merge
  queue stands; arXiv RSS flaked on both feeds; HF papers (50) with no MoE/spec/GDN/KV lever (The
  2KB Token and Looped WSP re-appearing, both tallied); the DDG band all tallied (the RTX 5090
  512 tok/s SGLang headline is the faster-card pricing family item 162 priced; the v1.2.0 MoE-cache
  cluster is item 301's tally; sudoingX and the OrcaRouter DSpine2 post were tallied earlier).

## What shipped

No behavioural engine code — and the window offered no candidate that was not already priced, so
the honest output is the ledger entry and the class-rule widening:

- `docs/IDEAS.md` — the pass, items 378–380.
- `patches/mtp-draft-kv-window.md` — the sixty-eighth status delta (#30954), the class's lifetime
  side's second price, no new gate.

## Gates and state

- `cargo check --workspace` **green** (the only build command run; no source file was edited, so no
  shader rebuild was needed).
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the
  untracked `bench/results/` dumps) is **untouched and uncommitted**; only this session's three
  files were committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the
600 tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree →
S5(c)** with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them. Nothing
in this window moves any of those numbers.