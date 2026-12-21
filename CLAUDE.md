# MAD-Engine

Own inference engine for exactly one model (Qwen4-35B-A3B, Unsloth UD-IQ4_XS, GGUF arch `qwen4exp`)
on exactly one GPU (Radeon RX 7900 XTX, gfx1100) on this machine. Rust host, hand-written GPU kernels.

The planning documents live in `docs/` (README.md has the full map):
- `docs/TODO.md` is the plan. "Next task" means the first unchecked box. Tick boxes and note measured numbers there.
- `docs/TODO-history.md` is the frozen plan up to 2026-12-07: how every subsystem was built, each measured number, what was tried and dropped. `docs/TODO.md` cites its box numbers as "old N.N"; read that box before touching the subsystem.
- `docs/IDEAS.md` is the candidate list; `docs/PROGRESS.md` the latest session report; `docs/Report.md` the audit report.
- `research/00-context-and-targets.md` holds the baseline, targets, local setup and constraints. Read it at the start of a session.
- `research/01`–`04` are specs and prior art derived from reading code and web pages; nothing in them was executed. Confirm against the parity tests before relying on a formula.

## Hard rules

- Check VRAM first. The card may be touched, but only through `tools/card-cycle.sh` — the auto-stop/auto-start cycle: it captures the running serving route's cmdline and engine env, kills it, waits until VRAM is at or below 3 GiB (aborts with rc 125 without running anything if the card is wedged — see the 2026-12-21 GPU-reset incident), runs the GPU command under `timeout`, restores the route with its own configuration inside the screen session `mad-engine`, waits for `/v1/models` on :18090 and notifies. Use `--detach` for long runs (the `mad-card-cycle` goose Stop hook keeps the session alive until the cycle finishes); `--no-restore` leaves the card free (baseline measurements). Never launch `mad-engine-server` manually beside a loaded route and never start a second GPU workload over one. Desktop activity does not block or pause GPU tests.
- Do not modify `~/llama.cpp`, the working tree of `~/strata-Qwen/repo`, or the running `qwen4-35b` llama-swap route. Read Strata upstream with `git -C ~/strata-Qwen/repo show origin/main:<path>`. `~/llama.cpp-qwen4` is the reference build; adding build targets there is fine.
- hipEngine is AGPL-3.0: ideas only, never code. llama.cpp and Strata (MIT) and hipfire (Apache-2.0) may be reused with attribution.
- A kernel is not "faster" until it matches the CPU reference and, for any number-format change, passes the KL gate.
- `sudo` needs the user's password: ask the user to run such commands with `! sudo …`.
- Keep everything under `/home`. Context sizes are 65536, 131072, 262144, 307200, 524288 or 1048576 (the last three by the user's
decision 2026-12-11, corrected to the exact 524288 the same day, TODO LW; above 131072 the tiered K/V cache keeps the card at the 131072 cost and
the history grows in host RAM): the Qwen Code route (`mad-engine` in llama-swap) serves 262144 with
the tiered K/V cache (TODO T2); tests, gates and benchmarks stay at 131072 (65536 for the F16 parity
configuration) unless a box says otherwise.

## Publishing

The repo pushes straight to its remotes: `origin` is the public GitHub repo
(github.com/sxiii/MAD-Engine; master tracks it), `crimson` is
Maggus407/Crimson — the upstream this fork is based on (formerly
AMD-XTX-Qwen4-Engine), merged in when upstream moves. Commit on master;
if `origin/master` moved (the README sometimes gets edited on GitHub), `git pull --rebase` before
pushing.

## Merging upstream (Crimson)

Rules for every merge of `crimson/master` into this fork (user decision 2026-12-19):

1. **This fork's name is MAD-Engine everywhere** — binaries `mad-engine` /
   `mad-engine-server`, env `MAD_ENGINE_*`, model id `MAD-Engine`. Upstream's
   names (Crimson, `crimson*`, `amd-engine*`) are never adopted; rename what
   upstream brings.
2. **Performance-affecting changes: implement and merge.** Speed work from
   upstream (kernels, prefetch, placement, parallel reads) goes in, then is
   verified against the local XTX baseline per `bench/PROTOCOL.md` before it
   is claimed as a speedup.
3. **Non-performance changes: choose what is better, or follow upstream.**
   New flags, refactors, harness features — take the better side; upstream is
   the default when neither side is measurably better.
4. **Our improvements over upstream stay.** LoRA, MAD-FWSP, HUD, expert-heat,
   mtp-q4k, spec-adaptive, stream-whole, model-id, AQ tensors, MAD_VERIFY,
   qwen35moe/QM3, large contexts — a merge must not drop or regress them.
5. **README, repository layout and benchmarks stay ours.** Upstream's README,
   benchmark numbers and layout are not taken.
6. **Upstream is credited as the basis of this code and the original motivation**
   (README "Harness"; CHANGELOG history stays intact).

Merge mechanics that worked (2026-12-19, merge `3d1cea4`): merge in a scratch
worktree, resolve conflicts as unions of both sides, gate with `cargo check
--workspace`, `./check.sh` (lints + fmt + clippy + quick tests) — green before
the commit; the engine may run with a model only inside a `tools/card-cycle.sh` cycle (auto-stop of the serving route, VRAM wait, auto-restore), never as a manual second launch beside a loaded route. Under `bench/results/` only the small run metadata is tracked (server-args.txt,
binaries.sha256, `*.runner.log`, `*.server.log`); the data files (`*.jsonl`) and the selection dumps
(`sel-*.bin`) are gitignored and stay local.
