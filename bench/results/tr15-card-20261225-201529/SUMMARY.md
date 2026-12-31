# TR15 card bar · 2026-12-25, live route :18090 (Qwen4-35B-A3B, ctx 1048576)

Bar: same tool block before, during and after `/plan` and `/review`; no edit runs.

## /plan run (chat.jsonl, state/)

- Task: "hello" / "/plan fix the bug in calc.py so that add returns the sum" / "hello",
  `--mode isolated-edit --tool-routing auto`.
- 5 `tool_route` events, `selected` identical in all of them (92 tools, `variant: auto`,
  `reason: all allowed`, cache K0) — the block never moves.
- Per-round prefill: prompt_n 176/169/482/252 with prefix_n 7679→8556 and cached ≈ prefix_n
  — the whole prefix is reused across the `/plan` boundary; no re-prefill of the block.
  (Before the fix the block changed at the start of `/plan`, losing the full prefix.)
- Tools called: `list_files`, `read_range` ×2 — read only. No `apply_patch`/`write_file`.
- `calc.py` unchanged (cmp before/after OK). The plan answer describes the fix without applying it.

## /review run (review/, rstate/)

- Task: "hello" / "/review the changes in calc.py", same flags.
- 6 `tool_route` events, `selected` identical in all.
- Tools called: `git_diff`, `search`, `analysis__recent_changes`, `list_files`, `read_range` —
  no edit calls. prompt_n 181/153/205/141/219 with prefix_n growing 7830→8396, prefill 76–91 ms.
- `calc.py` unchanged.

## Verdict

Bar met for both actions on the card: identical tool block before/during/after and zero edit
runs. Host-side coverage: commit `e7393b0` (Policy::read_only + process test
`test_tr15_plan_keeps_the_tool_block_and_refuses_edits_at_the_call`).