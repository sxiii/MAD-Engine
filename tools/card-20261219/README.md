# Card session 2026-12-19 — group 1 of the plan (docs/IDEAS.md)

Three self-contained steps. Each one checks the card state (llama-swap down,
desktop-only VRAM), exports `MAD_ENGINE_MODEL` itself (override with the env
var if the model moved), builds the release binaries, pins the clock level to
high and puts it back, and writes everything to `~/card-20261219/` (override
with `OUT=`).

## How to run

One terminal, one step at a time, in this order — the steps all want the whole
card, so never run two at once:

```bash
cd ~/ai-models/MAD-Engine
bash tools/card-20261219/step1-o2.sh      # O2: per-window expert log (the one everything else feeds)
bash tools/card-20261219/step2-dedup.sh   # MVR_DEDUP re-pair: kernel A/B + bit-identity gate
bash tools/card-20261219/step3-i2.sh      # I2: depth 3 on long80k / long128k / qwen-patch
bash tools/card-20261219/step4-fill.sh    # I2 filler: serving depth 2 on long128k / long (same-build reference)
```

Each step ends by printing the exact files to send back; the whole directory
is one tarball:

```bash
tar czf ~/card-20261219.tgz -C ~ card-20261219
```

## What each step is

| Step | Script | Runs | Gate it feeds |
| --- | --- | --- | --- |
| 1 | `step1-o2.sh` | one server at `--ctx 131072 --kv q8` with `--expert-heat`, `--expert-windows`, `--round-log`, then `bench-endpoint` on `long, long80k, qwen-patch` | O2: ≥ 1 ms routed load waits per window at 131072, or cross-round reuse worth a warming dispatch |
| 2 | `step2-dedup.sh` | no server: `window_ab` with `AB_SET=k6` (base vs `shared` = `MVR_DEDUP=1`, interleaved, plus the per-family ablation) and the `mv_shapes` bit-identity gate | whether the dedup re-pair wins on the current stack (wave64 + router-parity); the ablation also sizes O2's waits |
| 3 | `step3-i2.sh` | two fresh servers: `--spec 3` with margins, then `--spec 3 --no-margins`, each with `--round-log`, on `long80k, long128k, qwen-patch` | I2: a depth winning ≥ +2 % pooled on the code workloads (the depth-2 baseline is already in `bench/results/B7-20261210-051932`) |

If time is short, step 1 matters most — its log feeds O2, R3's gate and the
expert-bytes model at once.

Noise rule (bench/PROTOCOL.md): anything that looks off gets re-run once
before a verdict; the scripts do not repeat runs themselves.