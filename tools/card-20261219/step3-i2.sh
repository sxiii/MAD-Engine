#!/usr/bin/env bash
# Step 3 (I2, re-run 2026-12-20): the --depth-long promotion, gated vs ungated.
# The first run's two arms (--spec 3 ± margins) were both Fixed(3) — --spec 3
# alone drops the default pair — so the margin question was never measured
# (TODO.md I2 addendum). Now both arms promote only the long class (prompts
# over 32768 tokens) from the serving depth 2: 3a keeps the margin gate
# extended by 2.0 (Margins3([0.5, 1, 2]), the promotion fix), 3b drops it
# (--no-margins → Fixed(3), what the promotion did before the fix). qwen-patch
# stays at serving depth 2 in both — its control row. The depth-2 baseline on
# the same workloads is on disk (bench/results/B7-20261210-051932); the offline
# replay estimate to beat: 3a ≈ +2…+5 % over 3b on the long classes.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

PROMPTS=long80k,long128k,qwen-patch
TOKENS=65291,127998,12549

card_prepare

echo "=== 3a: gated promotion — serving depth 2, prompts over 32768 tokens promoted to Margins3([0.5, 1, 2]) ==="
start_server i2-spec3 --spec 2 --depth-long 32768 --round-log "$OUT/i2-spec3.rounds.jsonl"
bench i2-spec3 "$PROMPTS" "$TOKENS"
stop_server

echo "=== 3b: ungated control — the same promotion to Fixed(3) (--no-margins drops the pair) ==="
start_server i2-spec3nm --spec 2 --no-margins --depth-long 32768 --round-log "$OUT/i2-spec3nm.rounds.jsonl"
bench i2-spec3nm "$PROMPTS" "$TOKENS"
stop_server

echo
echo "STEP 3 done. Send these files back:"
ls -l "$OUT"/i2-spec3*.{jsonl,runner.log,server.log} 2>/dev/null || ls -l "$OUT"/i2-spec3*