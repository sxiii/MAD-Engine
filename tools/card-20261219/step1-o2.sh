#!/usr/bin/env bash
# Step 1 (O2): one server run with the per-window expert log, on the three
# workloads that fill decode windows at 131072. Writes heat.json (aggregate,
# at shutdown), windows.jsonl (per sampled window, appended per request) and
# rounds.jsonl. Gate: ≥ 1 ms of routed load waits per window, or cross-round
# expert reuse worth a warming dispatch (TODO.md, box O2).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
start_server o2 --expert-heat "$OUT/heat.json" \
    --expert-windows "$OUT/windows.jsonl" \
    --round-log "$OUT/rounds.jsonl"
bench o2 long,long80k,qwen-patch 19505,65291,12549
stop_server

echo
echo "STEP 1 done. Send these files back:"
ls -l "$OUT"/{heat.json,windows.jsonl,rounds.jsonl,o2.runner.log,o2.server.log}
echo "tar czf ~/card-20261219.tgz -C ~ card-20261219"