# PROGRESS — 2026-12-26 session: seventy-fifth web pass + the first shipped lever of the session run — the survey window is quiet on every axis (one un-tallied llama.cpp update, a CPU one; the arXiv API band all in declined families; the HF band all re-appearances; Crimson unmoved), but the pass built the records' own safe step: the engine-side pipeline cache (`patches/rdna3-few-waves-occupancy.md` step 1), in the tree as `crates/gpu/src/cache.rs`, default on with a `MAD_ENGINE_NO_PIPELINE_CACHE=1` opt-out, verified end-to-end by a card cycle that restarted the serving route on the rebuilt binary

The user asked for a fresh survey against the 600 tok/s goal and for safe ideas to be written into
the code. The seventy-fifth pass ran on the window ≈01:00→01:40 UTC 12-26: the llama.cpp issue/PR
list (**one** un-tallied update, #34600 at 00:28 UTC — the ggml-cpu small-batch MUL_MAT_ID counter,
the CPU backend MAD does not carry), the arXiv RSS (0 bytes on both feeds — the forty-fifth
consecutive flake) replaced by an arXiv API query on the MoE/speculative-decoding band (25 entries,
all in families the records already price or the rules decline), the HF daily-papers API (50
entries, all re-appearances), and `git fetch crimson` (unmoved at `26954af`). The other standing
sources of the pass ledger (the drafter-release source, NInferno, the DSpine2 model API) are not
re-resolvable from this session's tooling; their standing items stand as written. Findings are in
`docs/IDEAS.md` as the seventy-fifth pass (items 395–396).

## What the window added

- **The survey band** (item 395) — nothing shippable: #34600 is the CPU backend; DraftPort
  (arXiv 2612.x, reused parallel drafters) is the external-drafter family guide p.1 declined; RAPID
  is a KL-budget relaxed-acceptance method (the distribution-changing family the engine's exactness
  rule declines, and TTS-side at that); Just-in-Time SD is an online kernel-regression drafter
  (training-side family); the token-expert-affinity and joint expert-count/precision papers are the
  distributed and under-VRAM axes MAD does not carry (all 17.4 GB of routed experts are
  VRAM-resident). The HF band is the standing re-appearances (The 2KB Token ninth time, ReSink,
  DESA — all tallied).

## What shipped (the session's one code change)

- **The engine-side pipeline cache** (item 396) — `crates/gpu/src/cache.rs`, the prerequisite the
  records had queued twice (IDEAS item 262: "`Gpu::kernel` passes no pipeline cache and no flags at
  all"; the occupancy patch's step (1): "a safe host-side change"):
  - one `vkCreatePipelineCache` per `Gpu`, seeded from
    `$XDG_CACHE_HOME/mad-engine/pipelines-<fnv1a(cache_identity)>.cache` (then `$HOME/.cache/…`),
    written back on drop through a temp-file + rename, keyed by the existing `cache_identity()`
    (device UUID + driver UUID + pipeline-cache UUID + driver version — a driver change starts
    cold);
  - `Gpu::kernel` (`crates/gpu/src/exec.rs`) passes that handle instead of
    `vk::PipelineCache::null()`, so the ~180 kernel compilations of a start-up stop recompiling
    from scratch every process;
  - every failure path falls back to the old behaviour — no cache dir, no identity, a refused
    create, a foreign/truncated/stale blob, or `MAD_ENGINE_NO_PIPELINE_CACHE=1` all leave the
    null-cache path. A pipeline cache is a hint the loader validates: it cannot change what a
    pipeline computes, and the decode round is untouched by construction (the cache is only read
    at pipeline creation);
  - `Gpu::drop` (moved into `cache.rs`, keeping `lib.rs` under its 404-line lint baseline, now
    400) saves the blob after `device_wait_idle` and destroys the cache handle;
  - two host-side unit tests: the seed round-trip plus foreign/truncated/wrong-version/absent
    rejection, and the identity-hash stability.

## Verification

- `cargo check --workspace`, `cargo clippy --workspace --all-targets -D warnings`,
  `cargo fmt -p gpu` — green; `cargo test -p gpu --lib` — 28 passed (the two new tests among
  them); the release server binary builds.
- `tools/lint-lines.sh` — the two remaining violations (`crates/engine/src/glimmer.rs` 1448,
  `crates/model/src/config.rs` 560) are pre-existing (verified identical with this session's
  changes stashed) and belong to the pre-existing Glimmer dirty worktree, untouched; the
  `crates/gpu/src/lib.rs` baseline entry was dropped because the file shrank under the 400-line
  limit (the lint's own instruction).
- **Card**: one `tools/card-cycle.sh --detach` cycle — the route was stopped (VRAM fell to
  1.6 GiB under the bar), no GPU command was needed (the restore is the test), and the route came
  back on the rebuilt binary and serves `:18090` (HTTP 200), with no "pipeline cache unavailable"
  line in its log. The cache blob is written on the route's next shutdown by design; the first
  warm start-up it buys is the next restart. No manual engine launch, no second GPU workload.
- One process note: a `git stash pop` in this session accidentally surfaced a pre-existing WIP
  stash (`5f6a170 DC2`, not this session's); both files it touched (`crates/vision/src/video.rs`,
  `tools/run.sh`) were restored to their pre-pop state and the stash entry is kept intact.

The 600 goal's arithmetic stands as item 162 priced it (≈4.7 committed tokens in the 7.79 ms
round) and the plan stands unchanged (**R3 tree → S5(c)**, with the item-18 occupancy knob — now
with its step-(1) prerequisite built — and the I2 step-3 A/B on the card list behind them). The
occupancy knob itself stays design-only under `patches/rdna3-few-waves-occupancy.md`; the cache is
its surface, not its verdict.