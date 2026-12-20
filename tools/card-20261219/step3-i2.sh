#!/usr/bin/env bash
# Step 3 (I2): depth 3 on the code workloads outside tool calls, with and
# without margins, rounds logged (TODO.md, box I2). The depth-2 baseline on
# the same workloads is already on disk (bench/results/B7-20261210-051932),
# so only the spec-3 runs are made here. The gates sweep offline afterwards
# with bench/s5_replay.py; bar: a depth winning ≥ +2 % pooled on the code
# workloads.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

PROMPTS=long80k,long128k,qwen-patch
TOKENS=65291,127998,12549

card_prepare

echo "=== 3a: --spec 3 with margins 0.5,1,2 (explicit: --spec 3 alone drops the default pair and runs Fixed(3)); --depth-long 32768 arms the long-class promotion the serving default would use ==="
start_server i2-spec3 --spec 3 --margins 0.5,1,2 --depth-long 32768 --round-log "$OUT/i2-spec3.rounds.jsonl"
bench i2-spec3 "$PROMPTS" "$TOKENS"
stop_server

echo "=== 3b: --spec 3 without margins ==="
start_server i2-spec3nm --spec 3 --no-margins --round-log "$OUT/i2-spec3nm.rounds.jsonl"
bench i2-spec3nm "$PROMPTS" "$TOKENS"
stop_server

echo
echo "STEP 3 done. Send these files back:"
ls -l "$OUT"/i2-spec3*.{jsonl,runner.log,server.log} 2>/dev/null || ls -l "$OUT"/i2-spec3*