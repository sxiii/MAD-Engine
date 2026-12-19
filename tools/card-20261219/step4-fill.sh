#!/usr/bin/env bash
# Step 4 (I2 filler): the current build at the serving depth 2 (margins 0.5, 1)
# on long128k and long — the two workloads the step-1 reference run did not
# cover. Closes the same-build attribution for long128k (step 3 ran spec 3
# there) and gives the prose side of the per-class depth question.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
start_server fill-spec2 --spec 2 --margins 0.5,1 --round-log "$OUT/fill-spec2.rounds.jsonl"
bench fill-spec2 long128k,long 127998,19505
stop_server

echo
echo "STEP 4 done. Send these files back:"
ls -l "$OUT"/fill-spec2*