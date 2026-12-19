#!/usr/bin/env bash
# Step 14 (R3 step 1's price tag): the O1-shaped round-log run on the build that carries alt2/rej2.
# One server, the serving config (--spec 2 --margins 0.5,1 at 131072, Q8_0 K/V), the four bar
# workloads, 5 seeds x 512 tokens, temp 1.0 — exactly what O1 measured on 2026-12-16, now with the
# head's second candidate at position 2 in the log. The output prices the wide tree
# [id, d1, d1', d2, d2']: tree-position.py reports the pos-2 conversion (rej2 == alt2) next to the
# pos-1 one (rej1 == alt1), and tree-headroom.py re-checks the +3.5 % pos-1 number on this build.
# Log-only build change (the tokens cannot move) — the run doubles as its card-side sanity:
# check_log validates every logged round, and the runner's token hashes must match the baseline.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
start_server r3 --spec 2 --margins 0.5,1 --round-log "$OUT/r3.rounds.jsonl"
bench r3 copy,long,reason,qwen-patch 1307,19505,407,12549 --seeds 5 --n 512
stop_server

echo
echo "=== tree-position: pos-1 and pos-2 conversion on the new log ==="
python3 tools/tree-position.py "$OUT/r3.rounds.jsonl" | tee "$OUT/r3-tree-position.txt"
echo
echo "=== tree-headroom: the O1 number on this build ==="
python3 tools/tree-headroom.py "$OUT/r3.rounds.jsonl" 2>/dev/null | tee "$OUT/r3-tree-headroom.txt" \
    || echo "(tree-headroom.py did not run — check its interface; tree-position above is the verdict)"

echo
echo "STEP 14 done. Send these files back:"
ls -l "$OUT"/r3.*