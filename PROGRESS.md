# PROGRESS — 2026-12-25 session: seventieth web pass — the standing drafter source moves again inside the hour after the last pass closed: stew675 r640 ships the few-waves family on gfx1100, bit-identical, under the same switch name the occupancy patch tracks; the two un-tallied llama.cpp reads and the one new paper all land on settled families; everything standing stands — docs + one patch status line, no engine code, no behavioural change

The user asked for a fresh survey against the 600 tok/s goal. The seventieth pass ran on the
window ≈22:10→23:00 UTC 12-25: the llama.cpp issue/PR list updated since 22:00 (**zero** — the two
newest updates, #34110 at 21:51 and #25493 at 21:39, post-date the sixty-ninth pass's own six and
are read in full here), the stew675 release API (**moved**: r640 published 21:59:24 UTC) with the
r639…r640 compare, the release body and its `benchmarks/2026-12-25-pr644-rdna-verify-step.md`
record read in full, Brontir/NInferno's repo state, the DSpine2 model API, `git fetch crimson`,
the arXiv RSS on cs.CL and cs.LG (both flaked back to 0 items), the HF daily-papers API (50) and
two DDG sweeps. Findings are in `docs/IDEAS.md` as the seventieth pass (items 384–386).

## What the window added

- **stew675 r640** (item 384) — the window's one real move, and it is this fork's own family line:
  contributor PR #644 integrates as three **bit-identical** RDNA3 savings measured on **gfx1100 —
  MAD's card generation** — a wide few-row WMMA launch for neighbouring dense MUL_MATs sharing src1
  at 9..16 columns (+6.1…+6.7 % on pp7..pp12), a repacked-activation Q4_K MMVQ at 7..8 columns, and
  the derived FA kq bitmap built once per mask (all arches). Both matmul arms ride
  `GGML_CUDA_RDNA_FEW_WAVES=0` — the same switch this patch tracks from #636's wip — and the
  release's gate is presence censuses plus exactness, "not a timing gate": the census rule MAD
  already runs. The win band is MAD's prefill side (its decode census runs 1–4 columns), the
  launch-fusion mechanism is the `pf_*` family MAD already carries, the FA bitmap reuse is
  graph machinery MAD does not carry, and the gfx1201 arm losing is one more price of the per-shape
  lesson the patch opens with. Lands as one status line on `patches/rdna3-few-waves-occupancy.md`;
  the patch's design, gates and card-list position are unchanged.
- **The two un-tallied llama.cpp reads** (item 385) — #34110 (Metal: grouped `mul_mat_id` from ≥128
  token-expert pairs instead of ≥32 tokens; pp16 +14.5 % on an M5 Pro, single-token decode unchanged
  by design) is the Metal backend and the runtime kernel-routing family MAD does not carry, in a
  prefill regime below MAD's band; #25493 (q8_0 to the full −128..127 range, −0.78 % quant error,
  dequant unchanged) is the quant-change family the KL gate owns and not a speed lever at all.
- **The one new paper** (item 385) — ReSink (arXiv 2612.32186): retaining recurrent state across a
  KV-eviction seam breaks attention sinks in hybrid LLMs; the training-free boundary rule re-seats
  the sink at <0.7 % overhead. MAD is a hybrid GDN model, but its KV management is the lossless
  tiered cache (T2) — the eviction seam does not exist on MAD's shipped path — so this lands as the
  quality note it is: any future eviction or context-drop policy on MAD's hybrid state must re-seat
  the boundary sink, and pure-Transformer zero-value virtual sinks would drift MAD's recurrent state.
- **The nulls** (item 386) — arXiv RSS flaked straight back on both feeds after the sixty-ninth
  pass's return; NInferno unmoved (12:41 UTC); DSpine2 unmoved and still safetensors-only — the
  **twenty-seventh GGUF-less pass**, item 158's blocker and its 362–425 tok/s projection standing;
  Crimson unmoved (`26954af`), item 277's merge queue stands; the HF band is the re-appearances
  (The 2KB Token, fourth time; DESA, training-side — both tallied); the DDG band is the
  already-tallied few-row-MMQ lineage (PR #32224 — the upstream origin of what r640 now ships), the
  rdna3-int4 GPTQ-INT4 report (the quant family) and the WMMA-tuning post (a backend MAD does not
  carry).

## What shipped

No engine code — the window's one move prices a family MAD already carries in its own form, so the
honest output is the ledger entry plus the patch's continuity line:

- `docs/IDEAS.md` — the pass, items 384–386.
- `patches/rdna3-few-waves-occupancy.md` — one status line: the #636 wip is now shipped release
  practice (r640), on gfx1100, bit-identical, census-gated; design and gates unchanged.
- `PROGRESS.md` — this report.

## Gates and state

- `cargo check --workspace` **green** (the only build command run; no source file was edited, so no
  shader rebuild was needed).
- **The card was not touched**; the serving route stayed up; no GPU command was run, so no
  `tools/card-cycle.sh` cycle was needed and no measurement is claimed.
- The pre-existing dirty worktree (the Glimmer MG session's `glimmer.rs` / `glimmer_step.rs` /
  `reference` changes, the two `docs/img/*.png`, the three `tools/run-qwen4-*.sh` edits and the
  untracked `bench/results/` dumps) is **untouched and uncommitted**; only this session's files were
  committed.

## Where the goal stands

Unchanged, as every pass since item 162 has it: ≈4.7 committed tokens in the 7.79 ms round is the
600 tok/s arithmetic, the stable band is 270–370 with a 531 peak, and the plan is **R3 tree →
S5(c)** with the item-18 occupancy knob and the I2 step-3 A/B on the card list behind them. Nothing
in this window moves any of those numbers — r640 strengthens the occupancy patch's external evidence
and changes neither its design nor its position in the queue.