# PROGRESS — 2026-12-21 session: twenty-third web pass (the wide pass), no engine code changed

The user asked for a big run; the card is 96 % full (24.7 of 25.7 GiB used, ~1 GiB free, desktop
processes on it), so a GPU run stays out of the question and the big run went into the web survey:
the twenty-second pass's window (~00:25→01:30 UTC 12-21) re-swept over an **extended source set** —
the HF daily-papers API, the Strata upstream commit API, two new arXiv query pairs, a full read of
PolyStrata's `docs/models/qwen4.md`, and two extra DDG sweeps. Findings past the twenty-second
pass's items 132–136 are written to `docs/IDEAS.md` as the twenty-third pass (items 137–140); the
previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **Strata upstream in-window (0.2.36 / 0.1.88)** — the reference engine is mid-flight on
  NemoChonk/Ling (pp-pool prefill staging), not Qwen4; nothing transfers. Item 137.
- **#31495 (draft-mtp cuts HIP prefill ~80 %, Vulkan unaffected)** — evidence only; MAD's MTP is
  built, measured and Vulkan. Item 138.
- **The model-ecosystem documentation surface** — SGLang's BF16 state-dtype default corroborates
  item 134's KL-gated line; PolyStrata's expert tiering is the item-62 residency family as a
  shipped feature, and its `--draft-vocab 65536` acceptance collapse is a **second pricing of
  item 103's curation lesson**. Item 139.
- **Nulls and fragments** — HF papers (nothing relevant), two more empty arXiv queries, #33815 /
  #35143 / #35349 one-liners, stew675 pre-window from either repo. Item 140.

Nothing in the extended set was safe to write into the tree: no new shippable lever, the plan
stands unchanged (**R3 tree → S5(c)**), and no risky idea needed a new `patches/` file. No GPU
touched, the engine never ran with a model.

Build/gate note: this commit is docs-only. The working tree carries a concurrent session's
in-progress engine edits (`crates/engine/src/moe.rs`, `crates/model/src/load.rs`, `crates/model/src/lib.rs`
plus the WD1 web-dashboard files) — those were left untouched and stay out of this commit, as does
the uncommitted `heat.json` and the card-cycle result dirs.