#!/usr/bin/env bash
# Step 17 (R3 P4 — endpoint): the ship-decision A/B. Arm A is the depth-2
# chain (--spec 2), arm B the tree window (--spec 2 --spec-tree), the same
# session, binaries and clocks, per class — long-form first, then qwen-patch,
# then copy/reason. Both arms log rounds. bench-endpoint records a text_hash
# per row and the tree's tokens cannot move, so every seed's hash must match
# across the arms; 17a proves that on a short run before the long-form spend.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

LONG=long80k,long128k
LONGT=65291,127998
PATCH=qwen-patch
PATCHT=12549
SHORT=copy,reason
SHORTT=1307,407

card_prepare

echo "=== 17a: smoke — the tree path has never served end-to-end ==="
start_server p4-smoke-chain --spec 2
bench p4-smoke-chain reason 407 --n 128 --seeds 2
stop_server

start_server p4-smoke-tree --spec 2 --spec-tree --round-log "$OUT/p4-smoke-tree.rounds.jsonl"
bench p4-smoke-tree reason 407 --n 128 --seeds 2
stop_server

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
def hashes(name):
    got = {}
    with open(f"{out}/{name}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if "seed" in r and not r.get("error"):
                got[(r["prompt"], r["seed"])] = (r["text_hash"], r["predicted_n"])
    return got
a, b = hashes("p4-smoke-chain"), hashes("p4-smoke-tree")
bad = [k for k in a if k in b and a[k][0] != b[k][0]]
tree_rounds = sum(1 for line in open(f"{out}/p4-smoke-tree.rounds.jsonl")
                  if json.loads(line).get("tree"))
print(f"smoke parity: {len(a)} rows, {len(bad)} text_hash mismatches, "
      f"{tree_rounds} tree rounds logged")
if bad or not tree_rounds:
    sys.exit(f"smoke FAILED: mismatches {bad}, tree rounds {tree_rounds}")
print("smoke ok: the tree served end-to-end and did not move a token")
EOF

echo "=== 17b: arm A — chain depth-2 (--spec 2) ==="
start_server p4-chain --spec 2 --round-log "$OUT/p4-chain.rounds.jsonl"
bench p4-chain-long "$LONG" "$LONGT"
bench p4-chain-patch "$PATCH" "$PATCHT"
bench p4-chain-short "$SHORT" "$SHORTT"
stop_server

echo "=== 17c: arm B — tree (--spec 2 --spec-tree) ==="
start_server p4-tree --spec 2 --spec-tree --round-log "$OUT/p4-tree.rounds.jsonl"
bench p4-tree-long "$LONG" "$LONGT"
bench p4-tree-patch "$PATCH" "$PATCHT"
bench p4-tree-short "$SHORT" "$SHORTT"
stop_server

echo
echo "STEP 17 done. Run the report offline (no card needed):"
echo "  python3 tools/card-20261219/p4-report.py $OUT"
echo "Then send these files back:"
ls -l "$OUT"/p4-*.{jsonl,runner.log,server.log} 2>/dev/null | awk '{print $5, $9}'