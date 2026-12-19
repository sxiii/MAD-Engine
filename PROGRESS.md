# PROGRESS — 2026-12-19 session: the 600 tok/s survey

What was done in this session, and what was deliberately not done.

## Done

1. **Repository state read first**: `TODO.md` (all sections incl. I/O/R/Z),
   `research/00` (targets and the ceiling), `research/12` §3c (the GDN fusion
   recipe), the 2026-12-14 session note (open levers), `CLAUDE.md` rules.
   No GPU workload — the card was not touched, no model was run.
2. **Web survey** (Brave; DuckDuckGo was bot-walled): Qwen3-Next inference
   write-ups, EAGLE-3 tree drafting, flash-linear-attention / WY delta scans,
   MoE routing-locality papers (arXiv:2610.38981), spec-decoding pipeline
   tutorials, vLLM/SGLang ROCm threads. Everything found was checked against
   the records before it was written down — most of it is already built,
   closed by measurement, or an open box. Result: **`IDEAS.md`**, with the
   arithmetic of 600 (round ≈ 5 ms at today's tokens/round *and* better
   acceptance — no single remaining lever is worth more than ≈ +5–10 %).
3. **Safe idea written into code**: **`tools/heat-report.py`** — the missing
   consumer of `--expert-heat`. Host-only, reads the profile JSON, touches no
   engine code. Run on the local `heat.json` (2,694 sampled windows):
   - routing is moderately concentrated: mean effective experts 135.8 of 256
     per layer; a resident top-32 per layer covers 47.2 % of all picks;
   - **neighbour-layer hot sets barely overlap (Jaccard 0.016–0.123)** — a
     warming dispatch cannot guess the next layer's experts from this one's;
     it would have to read the router. This lowers O2's expected value (the
     box stays open, its card measurement is unchanged);
   - the aggregate profile cannot answer round-to-round repeats (O2's real
     question) nor the per-window unique-expert count (the arXiv paper's own
     open step) — both need one card server run with a per-window log.
4. **Risky ideas kept out of the tree**: **`patches/`** created with
   `README.md`, `gdn-fusion-strata-0007.md` (the GDN fusion set — the largest
   kernel share left at ≤ 20K, 38–42 % of `trunk_wait`; bit-exact-first design,
   four pieces in build order, gates named) and `draft-tree-r3.md` (the +3.5 %
   O1 headroom; first steps are log analysis, not mechanism). Neither is
   built; nothing in `patches/` is referenced by the engine.
5. **Build verified**: `cargo build --workspace` green (`BUILD_EXIT=0`). No
   Rust source was changed this session, so the engine binary is untouched.

## Not done, on purpose

- No engine or kernel code change: every speed lever left in the records needs
  a card measurement first (the repo's stop rule and measurement-first culture
  say so, and the card has no room this session).
- `TODO.md` untouched — the survey's conclusions live in `IDEAS.md`; folding
  them into boxes is the maintainer's call.
- The pre-existing working-tree changes (`heat.json` modified, the untracked
  `tools/run-qwen4-*` scripts and `tools/tensor-dump/tensor-dump-rdna3`) were
  left as they were and are not part of this session's commit.

## Next, if picked up

The order in `IDEAS.md`: per-window expert log (few lines beside
`decode/experts.rs`'s heat booking) → O2's card run → the GDN fusion set
(`patches/gdn-fusion-strata-0007.md`) → R3's log analysis
(`patches/draft-tree-r3.md`).
## Addendum, 2026-12-19 (re-check pass)

- **Second web sweep** (DuckDuckGo; Yahoo/DDG endpoints flaked, retried):
  found three items the first pass missed — MoE-Spec (arXiv:2602.16052),
  MoE-SpAc (NeurIPS 2026), self-speculative on-device MoE (ACM 2026-04).
  All three recorded in `IDEAS.md` §"Re-check pass":
  - MoE-Spec drops the expert tail → changes the target distribution →
    violates the engine's exactness rule; not built. Its diagnostic (trees
    raise unique-expert count) is folded into R3's gate and O2's per-window
    log, which must now record **unique experts per window per layer**.
  - MoE-SpAc is the router-reading warming variant item 8 implied; same data
    gap as O2, no code change possible yet.
  - Self-speculative on-device MoE is already absorbed (MTP dense drafter +
    `--spec-adaptive`, closed by S3).
- **No engine code change this pass** — nothing shippable found; the 600 plan
  (O2 → GDN fusion → R3 → I2/S5(c)) is unchanged, with one added measurement
  column in the O2 log.
- **Build re-verified**: `cargo check --workspace` exit 0 on this tree.
