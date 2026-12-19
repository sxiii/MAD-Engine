#!/usr/bin/env bash
# Step 5b: the row-gated MV_COLZ re-measurement. The first measurement showed the column grid
# regressing the round +5.7…+12.7 % because it also took the multi-column Q6_K head product (its
# weights re-read per column); the gate (rows ≤ 256) removes that. This run: the bit gates again,
# the ≤20K measurement off vs on, and the 240K measurement with the switch on only (the gated
# build must be back at the base there — the base run of step5 is the reference).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
echo "=== bit gates with MV_COLZ=1 ==="
MV_COLZ=1 cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture \
    2>&1 | tee "$OUT/colz2-mv-cols.log"
MV_COLZ=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/colz2-window-vs-steps.log"

echo "=== round_profile at 20K, MV_COLZ off / on ==="
cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/profile2-20k-base.jsonl" 2>&1 | tee "$OUT/colz2-profile-20k-base.log"
MV_COLZ=1 cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/profile2-20k-colz.jsonl" 2>&1 | tee "$OUT/colz2-profile-20k-colz.log"

echo "=== round_profile at 240K, MV_COLZ on (must match step5's base) ==="
MV_COLZ=1 cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/profile2-240k-colz.jsonl" 2>&1 | tee "$OUT/colz2-profile-240k-colz.log"

echo
echo "STEP 5b done. Send these files back:"
ls -l "$OUT"/colz2-* "$OUT"/profile2-*