# PROGRESS — 2026-12-20 evening session: sixteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the fifteenth pass's read (~2026-12-20 11:39 UTC):
stew675 releases (no delta past r578), the sinference PR list (nothing past #62), a `qwen4exp`
repo search by push date (no new push), a fresh `ggml-org/llama.cpp` issue sweep (#33673 and
#34753 updated in-window), the 2026-12-20 infrastructure digests, and two arXiv queries (empty).
Findings are written to `docs/IDEAS.md` as the sixteenth pass (items 99–102); the previous
session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

The quietest window of the series — no new shippable lever:

- **#33673 (CUDA MTP-replay IMA at depth ≥ 2, two slots)** is the recurrent-state replay class —
  R3's territory. Different backend and a trigger MAD's one-sequence decoder does not have, but
  it prices the R3 gates as load-bearing; appended as an evidence line to
  `patches/draft-tree-r3.md`'s risks. Recorded, item 99.
- **#34753 (unguarded `dequant_cache`, RDNA1 prefill −5…−9 %)** confirms the "a path over the
  limits is not a default" rule MAD already obeys; the mechanism has no MAD analog. Item 100.
- The digest round-up (ecosystem support, SGLang gfx1100 upstreaming, Windows expert-lock
  workaround, #34598 tensor-split) is external engines / non-gfx1100 backends — item 101.
- arXiv: no delta — item 102.

Every decode-path idea in the window is kernel work that needs the card and the parity gates;
nothing was safe to write into the tree today. The plan stands: R3 tree → S5(c), I2 parked.
No GPU touched, the engine never ran with a model, `./check.sh` deliberately not run, the
uncommitted `heat.json` stays out of the commit.

---

# PROGRESS — 2026-12-20 session: fifteenth web pass, no engine code changed

A web survey for the 600 tok/s goal after the fourteenth pass's read
(~2026-12-19 17:30 UTC): stew675 r576–r578 worklogs in full, the sinference PR
list (nothing new after #62), a `qwen4exp` repo search by push date, and a
fresh `ggml-org/llama.cpp` issue sweep. Findings are written to
`docs/IDEAS.md` as the fifteenth pass (items 94–98); the previous session's
report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

None of the five new items is a shippable lever today:

- **#34187 (Vulkan hc-mix + delta-net fusion, +16 % on RX 7600 XT)** is the
  dispatch-count class MAD already priced (items 41, P: dispatch 0.52–0.80 µs;
  the GDN fusion theme closed with three measured negatives). External
  confirmation only — recorded, item 95.
- **#34959 (prompt K/V row-group 8→2)** is prefill-side, lever 3's story, and
  the round shape is untouched — recorded, item 97.
- **#34015 (deferred PLE gather)** is n/a: MAD's PLE table is VRAM-resident —
  recorded, item 98. **r576/r578** (CUDA expert-pool race; ggml-alloc draft
  re-reserve) are engines MAD does not share — filed as triage notes, item 94.
- **r577's IQ4_NL-KV numbers** (34 % lower KLD than Q4_1 at 4.5 bpw) join the
  parked X box's evidence line — recorded, not reopened.

The one decode-class candidate, **#33873's QSA short-prefix indexer bypass**
(lossless upstream, +26 % on a CPU/UMA card), is kernel/dispatch work that
cannot be verified without the card — so it went to `patches/` as a design note
(`patches/qsa-shortprefix-bypass.md`, line added to `patches/README.md`), gated
on the S5(c) short-context `trunk_wait` profile showing the indexer share is
worth a path at all. IDEAS item 96.

## Gates

No engine, agent or kernel file touched — only `docs/IDEAS.md`,
`docs/PROGRESS.md`, this file, `patches/README.md` and the new design note.
`cargo check --workspace` green (markdown-only change; nothing to break,
verified anyway per the session instruction). No GPU touched, the engine never
ran with a model, `./check.sh` not run (no code changed to check). The
uncommitted `heat.json` stays out of the commit, per the previous session's
note. Committed and pushed to `origin` master.

The 600 plan is unchanged: **R3 tree → S5(c)**, with I2's length-threshold depth
flag parked pending its A/B, and the new #33873 bypass joining the card-session
list behind the S5(c) premise check. Previous session (line-budget split) moved
to `docs/PROGRESS.md`.