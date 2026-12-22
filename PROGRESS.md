# PROGRESS — 2026-12-22 session: thirty-ninth web pass — the llama.cpp mid-draft stop-cache PR (#32771) prices the stop-boundary family against MAD's own session model: EOG is already cut by the verdict, but a stop-string/disconnect inside an accepted group still books the group's tail into the session — bounded by the checkpoint fallback, fix lands as a patch design, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirty-ninth pass ran after the
thirty-eighth pass's sources (~00:25 UTC 12-22): the llama.cpp issue/PR list updated in-window
(#35477, #35476, #35475, #35471, #35441, #35439, #35252, #34519, #34465, #33640, #32772, #32771,
#32769, #32768, #32743, #32739, #32737, #32736, #32732, #32710, #32709, #31485, #31484, #30004,
#24348, #24345, #23854, #14635), the #34519/#32771/#35441/#35439/#35477/#32772/#35476 bodies
(full or lead read), the standing commit APIs (Niko1221/Strata, thiefyzheng/scoria), the `qwen4exp`
repo search, the HF `DSpine2` search, the arXiv API (0 bytes — tenth consecutive flake; the direct
`cs.DC` listing returned 0 entries too), the HF daily papers (50 entries) and the DDG sweeps.
Findings are written to `docs/IDEAS.md` as the thirty-ninth pass (items 223–225).

## Result: no engine code changed; one patch design added

- **The mid-draft stop-cache parity PR** (#32771, updated in-window, body read; the spec-decode/
  server family on exactly MAD's shape — the reporter's own second test is a hybrid Qwen3.5 with
  built-in MTP) — when several draft tokens are accepted at once and a stop fires partway through
  the group, llama.cpp's slot cache keeps the whole group. Cross-checked against MAD's tree this
  pass (`spec/machine/round.rs`, `solo.rs`, `machine.rs`, `spec/accept.rs`, `spec/session.rs`,
  `api/chat/sink.rs`, `engine_worker/run.rs`): (1) **EOG is already cut** — `verdict()`/
  `tree_verdict()` stop `taken` at the first EOG; (2) **a stop-string or client disconnect inside
  an accepted group is not** — `self.seq.extend(&taken)` runs before `on_tokens`, the sink's stop
  only sets `cancelled`, and `finish()` books `sess.seq` gated on `!cut` (the prefill-side
  cancel), so up to the draft depth tokens the user never saw land in the session; (3) the damage
  is **bounded, not corrupting** — the next request's re-rendered prompt does not contain the
  tail, so it falls back to the latest checkpoint (`ckpt_every`/`ckpt_gen`); the real costs are
  the stats over-count (≤ depth per stopped request) and the MTP-cache consistency of any
  commit-side trim. The fix changes engine-core commit semantics and owes the parity gates a run,
  so it lands as **`patches/mid-draft-stop-trim.md`** (Design A: boundary-aware `OnTokens` +
  boundary checkpoint; Design B: stats-only trim; gate list; open questions), listed in
  `patches/README.md`. Item 223; no tree code.
- **The Vulkan scalar flash-attention head-256 register spill** (#34519) — prefill-side, GCN iGPU
  wave64, llama.cpp's generic scalar FA path; MAD's attention is its own hand-written Vulkan
  family on gfx1100 wave32 and prefill is not the 600 bottleneck (item 162). Evidence only.
  Item 224; no code.
- **The in-window batch and the standing nulls** — #35441/#35439/#35477 (OpenCL Adreno view/
  argsort family), #32772 (the KV-buffer decoupling FR — MAD's tiered K/V cache already decouples
  ring from context, item 11's family), #35476 (Muse Glimmer CUDA eval bug, different model/
  backend) and the tail: nothing on the decode round. Strata unchanged (`7c98495` 12-21 16:24),
  scoria unchanged (12-15), `qwen4exp` still urakozz-topped (12-21 06:16), DSpine2 still
  GGUF-less, arXiv 0 bytes ×10 + the direct listing 0 entries, HF papers no relevant hit, DDG
  re-surfaced only the standing band. Items 224/225.

## Gates and git

`cargo check --workspace` green on the working tree before this commit; the diff is docs + patch
design (`docs/IDEAS.md`, `docs/PROGRESS.md`, this file, `patches/mid-draft-stop-trim.md`,
`patches/README.md`), so no crate lint applies to it. The commit stays out of the working tree's
uncommitted edits (`CHANGELOG.md`, `README.md`, `docs/server.md`, the concurrent AR4 session's
PF_ATTN_STAGE / MAD_SYNC_K instrumentation in `crates/engine/src/decode/prefill/attn35d.rs`,
`run35d.rs`, `crates/gpu/src/record.rs`, `record/trace.rs`, `heat.json`,
`tools/run-qwen4-online-300k.sh`) and the untracked `bench/results/*` / tool dirs. The push
carries the already-committed LoRA commit `93ba414` (the concurrent session's, committed to master
at 02:18 before this pass) with it — master pushes as one line.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**.
- `patches/mid-draft-stop-trim.md` stays a design: its first step if ever picked up is answering
  the open question of MTP rollback at an arbitrary position (TODO Q3's append-only cache).
- The arXiv API flaked a tenth time and the direct `cs.DC` listing with it — next pass, try a
  different listing (`cs.CL/recent` or the API's `lastUpdatedDate` query) before writing the
  flake off again.