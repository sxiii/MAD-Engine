# Draft-tree on tile plateaus (PlateauTree's class, priced at IDEAS item 248)

Status: **design, not built, not gated.** Nothing here is tree code. It becomes tree code only
through the normal route: its own box in `TODO.md`, a switch beside the plain path, the parity
gates below, and a measured number. This note does not reopen R3's ship decision (default off,
closed on the 2026-12-22 acceptance sweep, item 233's run) — it records the one external design
that addresses R3's measured failure modes, for a future re-cut.

## The class

PlateauTree (arXiv:2612.40521, cs.DC/cs.AR, announced 2026-12-25; vllm-ascend on Ascend 950DT)
is a training-free lossless draft-tree runtime aimed exactly at MAD's architecture family:
hybrid-attention models with Gated DeltaNet recurrence and sliding-window layers, evaluated on
Muse Glimmer 1.5 30B (GDN-free, +15.7 % end-to-end at c=1–16) and Qwen3.8-27B (75 % GDN, +6.0 %).
Three of its mechanisms map one-to-one onto the blockers MAD's own R3 tree hit:

| PlateauTree mechanism | MAD's corresponding blocker / measurement |
| --- | --- |
| Tree budgets aligned to calibrated **hardware tile plateaus**, confidence-gated Comb trees, `TREE_MODE=auto` gate outside the tree-win regime | R3's uniform 4-column width lost on prose acceptance (53–58 % vs 74–82 %, med 266–280 vs 301–312 tok/s, item 233 run 1); I2's per-class width verdict (+5.6/+4.0 % long-form, −4.1 % patch) says the budget is class-dependent. PlateauTree's tile-plateau calibration is the external shape of "per-region depth" (S5/O1's lever) applied to the tree width |
| **Read-only Split-KV FA** — rejected drafts never write KV; a single-launch commit writes only the accepted path | R3's P3 conversion fix-up (the `[0, 2]` cell rewrite, the pooled-block collision, `AttnScratch::tkv`) exists precisely because the window writes every column's K/V and the commit has to repair cell P+1 afterwards. A read-only verify with one commit launch removes the repair class by construction — and with it the `nv > 512` long-parity divergence that closed R3's P4 A/B |
| Ragged **GDN trees verified entirely inside on-chip buffers** (no state snapshots; 63.8× less replay traffic than snapshots) | R3's standing blocker "TreeWY + per-branch GDN commit": `gdn_delta_win`'s per-column state snapshots (P2) are the snapshot shape the paper measures as the expensive alternative. #35350 (item 141) already priced draft-simple's full recurrent-state checkpoint at 4–9× slower than no draft; PlateauTree's in-buffer ragged replay is the design that avoids both |

Plus: fused dynamic tree construction in one kernel (MAD builds its tree host-side in
`crates/engine/src/spec/tree.rs` — cheap, but the fusion says the construction is not free at
depth), and lossless stochastic sampling (T > 0) verified against the same read-only path.

## Why this is not tree code today

1. **Different stack, different win shape.** PlateauTree's numbers are batched (c=1–16)
   throughput on Ascend with Triton and a static scheduler graph. MAD's 600 goal is single-stream
   committed tokens in a 7.8 ms round (item 162); a batched-throughput +6 % does not transfer, and
   the tile plateaus must be re-calibrated on gfx1100's wave geometry, not borrowed.
2. **MAD's tree draft is the MTP block, not a tree drafter.** PlateauTree composes trees on top
   of linear speculation; MAD's acceptance regression (item 233) was draft *quantity* vs
   acceptance, which PlateauTree's confidence gating would attack — but MAD's `--spec-adaptive`
   already measured that decision-time signals do not predict the headroom (S3). The plateau
   calibration would have to be per-workload-class offline, i.e. the S5(c) profile's job.
3. Engine-core: verify-commit semantics, the step-buffer words, and the GDN window kernels all
   move. Same class as every other row of this folder.

## Gates it must pass, in order (if a re-cut is ever opened)

1. **Premise first**: S5(c)'s per-kernel `trunk_wait` profile must show the tree's marginal cost
   (conversion fix-up + per-column GDN snapshots) is the share worth attacking — else close at the
   premise, as C1 does.
2. **Read-only verify**: `window_vs_steps` bit-identity with the write-then-repair path removed
   (the repair class gone by construction, not by fix-up); the `nv > 512` long-parity repro
   (`tools/card-20261219/step17f-r3-long-parity-repro.sh`) must pass without the old divergence.
3. **GDN in-buffer replay**: `tree_gdn_vs_chain` / `tree_ple_vs_chain` bit-gates on the no-snapshot
   form, then the R1 number re-measured (state commit ≈ 4 % of a round, flat — the snapshot removal
   must not move it).
4. **Plateau calibration**: per-class tree widths from the round log (O1's table shape), the
   `TREE_MODE=auto`-style gate expressed as MAD's own class-gating decision from I2's table.
5. **Endpoint A/B** per `bench/PROTOCOL.md`, clocks pinned, `tools/card-cycle.sh`, repeat noisy
   results; the bar is item 162's arithmetic — the tree must buy committed tokens in the round,
   not draft count.
6. Default-off switch beside the plain path until the measured number says otherwise.

## What this is not

Not a reason to reopen `--spec-tree` as shipped: the 2026-12-22 sweep's regression stands on MAD's
own card. Not a port — vllm-ascend/Triton code is not reusable (and hipEngine-style AGPL caution
does not apply here, but the stack simply is not MAD's). It is the external referee a future R3
re-cut designs against: budget to plateaus, verify read-only, commit once, replay GDN trees
without snapshots.
## Status delta, fiftieth pass (2026-12-25)

NInferno #1754 (IDEAS item 284) corroborates the tree shape from the router side, without touching
MAD's ship decision: its auto-drafter start weighs a round "as a server runs it" — behind MTP/DFlash2
the verifier checks the likeliest places of the drafts' tree **beside the chain** — and re-measuring
the registry on 32 real-traffic requests (instead of textbook functions) is what makes the choice
right at all (+3.8 % mean at one request, four losing cells each with a named cause). Two transfers
for a future R3 re-cut: (1) a round priced *with* tree verification prefers trees whose positions
are verified beside the chain — the PlateauTree read-only-verify + single-commit shape this note
already designs against; (2) the drafter's tokens-per-round number must come from real traffic or
the depth it buys is mis-priced (9 vs 4 tokens a round flipped a drafter choice) — the same
real-workload rule as gate 5's endpoint A/B, applied to the tree-width calibration of gate 4.
