# PROGRESS — 2026-12-20 session: H20 findings triage, host-side, no card

Task from `docs/TODO.md` (Harness follow-ups H13–H33): triage the five open H20
findings (`todo/2026-12-16-h20.md`) and the deferred H16–H19 quality fixes
(`todo/2026-12-15-harness.md`), close what is pure host-side code, and mark the
rest ready for the card run. No GPU, the engine was never run with a model,
`./check.sh` deliberately not run, no model loads at any time.

## Result: no crate code changed, by design

Every finding was read in full and classified. None of the open items can be
closed by a safe host-side code edit today, so no engine or agent code was
touched and no invented numbers were written anywhere.

- **H20c (routing validation)** is the one item with a concrete product code
  gap: `Driver::receive` and `live::adds_work` hardcode `merge_target = false`
  (finding F18), so the 60 frozen context pairs test a value the product never
  sets. Wiring a plan-derived `merge_target` flips live push/release sentences
  from Clarify to Append, and the follow-up layer refuses those anyway until
  H20e parts 2–4 exist; the finding's own gate (frozen dev/calibration/held-out
  sets, ≥97% held-out accuracy) has no data. The fix is therefore written as a
  design draft with draft code and test plan at
  [patches/h20c-merge-target.md](patches/h20c-merge-target.md), not in the tree
  (patches/ = not built, not tested, not gated).
- **H20a (Main slowdown)**, **H20b (blocked-tool latency)** and **H20d (paired
  matrix, 315/3,710 rows)** need card profiling and hardware runs; the tools
  (`h20_cost.py`, `h20_gpu.py --cell 131072-tool-btw`, `h20_matrix.py`) are
  already in the tree. Marked ready for the card run.
- **H20e parts 2–5** depend on H00 build state B (step 16 still open) and are
  the first actions that can leave the machine; kept open with a note. Part 1
  (honest refusal) landed 2026-12-17.
- **Deferred H16–H19 fixes**: all four are investigations that need model or
  card reruns (H16 quick/local, H17 paired reliability gate, H18 local/gym
  remeasurement, H19 4K sweep vs the 10% budget). The H16 zero-test discovery
  already has its host-side guard (`scope_seen` in `crates/agent/src/check.rs`),
  so no code gap remained. Marked ready for the card run.

## Docs updated

- `todo/2026-12-16-h20.md`: a *Host side, 2026-12-20* note per finding (H20a,
  H20b, H20c, H20d, H20e) with the ready-for-card-run pointer each.
- `todo/2026-12-15-harness.md`: triage note above the deferred H16–H19 boxes.
- `docs/TODO.md`: harness row extended with the 2026-12-20 triage sentence.
- `PROGRESS.md`: previous session (tool routing TR11+TR12) moved to
  `docs/PROGRESS.md`.

## Gates

No crate source changed, so the build state is the last committed one
(`0371279`, green at its own gates). `cargo fmt --all --check` re-run and
green. The uncommitted `heat.json` stays out of the commit. Committed on master
without pushing, per the session instruction.
