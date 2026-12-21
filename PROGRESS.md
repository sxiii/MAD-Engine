# PROGRESS — 2026-12-21 session: thirtieth web pass — SoloSpec's LoRA self-drafter priced, the expert-ids hardening class closes against MAD's own router, no engine code changed

The user asked for a fresh survey against the 600 tok/s goal. The thirtieth pass ran after the
twenty-ninth pass's sources (~13:25 UTC 12-21): the llama.cpp issue/PR lists updated in-window
(#35411–#35420, #35316, #35005, #35223, #35043 and the rest of the in-window batch), the standing
commit/PR APIs (Niko1221/Strata, stew675, sasasin/sinference, Theblackcat98/rdna3-qwen4-opt,
cennac/Strata-rdna3), the `qwen4exp` repo search, the HF `DSpine2` model search, the arXiv API,
the HF daily papers, three DDG sweeps and two full reads (the SoloSpec PR + arXiv abstract, the
RTX 3060 post). Findings are written to `docs/IDEAS.md` as the thirtieth pass (items 179–185);
the previous session's report moved to `docs/PROGRESS.md`.

## Result: no crate code changed, by design

- **SoloSpec** (llama.cpp PR #35316 + arXiv 2612.23239, NVIDIA) — a frozen AR model as its own
  drafter via an attention LoRA; one-pass bidirectional block drafting, causal verification
  preserves the distribution; 1.60× aggregate on Muse Glimmer 1.5-30B (53.5 → 85.8 tok/s), best
  depth 4–5, 224 MiB adapter vs DFlash2's 2,822 MiB. MAD's in-file MTP block is **already the
  shipped form of self-drafting** (same weights file, verified before output — the exactness rule
  SoloSpec's paper states is MAD's standing rule). The adapter is the blocker: none exists for
  Qwen4-35B-A3B (the PR's is Glimmer-only), and the VRAM-saving framing is n/a for a
  VRAM-resident engine. Item 179.
- **The ggml hardening batch** (IS #35412–#35420) — the one idea with surface adjacency is #35415
  (`ggml_mul_mat_id` does not bound-check expert ids). Cross-checked against the tree: expert ids
  cannot leave 0..255 in MAD — they are produced by MAD's own router (`moe_route.glsl`, thread
  *i* = expert *i*, top-8 by thread-index selection over 256 logits), the `MAD_MOE_K` sentinel is
  checked before `collect_slots`, and the host helpers skip out-of-range ids
  (`decode/experts.rs`). **The class is already closed by construction.** Item 180.
- **PR #35005** (SYCL chunked GDN prefill, +5–8 % PP on a B60, decode flat, F32→F16 downgrade
  flagged WIP) — the mechanism is MAD's own (`pf_gdn_conv`/`pf_gdn_delta` over the 64-padded
  chunked trunk), the backend is wrong, prefill is not the 600 bottleneck, and the F16 downgrade
  is what MAD's KL gates forbid. Item 181.
- **IS #35411** (`lcp` checkpoint eviction for agentic sessions, −5 to −24.5 % processed prompt
  tokens) — the cache-reuse/capacity family MAD's prompt cache + DC-section + T2 tiered K/V
  already covers; prefill-side, not a decode-round lever. Item 182. **IS #35043** keeps the
  kv_rows fallback failure mode alive upstream — a mode MAD has no surface for (the selection
  path is the only path); item 183 is the third pricing of the mechanism MAD ships.
- **The DDG pricing pair** — the RTX 3060 hit-rate post (decode = expert-cache hit-rate number,
  MTP +25.7 % "costs no quality, because drafted tokens are verified" — MAD's exactness rule from
  the ecosystem side) and the AMD day-0 Ryzen AI Max article price the residency family from
  below/aside; MAD is VRAM-resident and has no hit-rate cliff. Item 184.
- **Nulls**: every standing item stands (137/94/42/111/158/162); the arXiv API is empty again
  after its one-pass reopening (item 178's note becomes "flaky", the query stays on the list);
  **DSpine2 still has no GGUF** (the NVFP4-Infernix conversion updated in-window 05:46 but is
  still NVFP4). Item 185.

Nothing in the window was safe to write into the engine: the one idea with a drafter shape
(SoloSpec) needs a trained adapter that does not exist for this model, the one idea with a
correctness shape (#35415) is already closed by MAD's own router, and the one idea with a prefill
shape (#35005) is MAD's own mechanism on the wrong backend. No `patches/` file was needed either.
**The 600 goal's arithmetic stands as item 162 priced it** (≈4.7 committed tokens in the 7.8 ms
round; nothing in this window reaches that band on this card) and the plan stands unchanged
(**R3 tree → S5(c)**). No GPU touched, the serving route stayed up, the engine never ran with a
model.

## Gates and git

`cargo check --workspace` green on the working tree before this commit, and the three lints
(`lint-lines`, `lint-mods`, `lint-server-flags`) pass. The commit is docs-only
(`docs/IDEAS.md`, `docs/PROGRESS.md`, this file); the working tree's uncommitted engine edits are
the concurrent AR3 session's MTP-sidecar WIP and stay out of it, as do the untracked
`bench/results/card-cycle-*` dirs, `heat.json` and the zip files.

## Not done / next

- The plan is unchanged: **R3 tree → S5(c)**; item 170's unique-experts-per-window gate counts
  stay with R3; item 171's virtual-page design stays S5(c)'s follow-up candidate.
- Item 158 (DSpine2) keeps its conversion-first note; no GGUF yet. Item 179 (SoloSpec) would need
  a trained Qwen4 adapter before it could even be replayed through the DF3 instrument.
- The AR3 WIP in the tree (MTP sidecar for the dense AREX-2 file) is the concurrent session's;
  its gates and commit are not part of this session.