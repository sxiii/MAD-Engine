#!/usr/bin/env bash
# Step 5 (the GDN fusion set, piece 1): the MV_COLZ column-grid verification and measurement.
#   1. bit gates with the switch on: mv_cols (every column against the single-column pipeline)
#      and window_vs_steps (the window against one-token steps, F16 and Q8_0);
#   2. the measurement the design asks for: round_profile at the ≤20K target and at the serving
#      depth, with the switch off and on, so the a/b product's share is read against the base.
# The switch is off by default; the plain path is untouched when it is off.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
echo "=== bit gates with MV_COLZ=1 ==="
MV_COLZ=1 cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture \
    2>&1 | tee "$OUT/colz-mv-cols.log"
MV_COLZ=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/colz-window-vs-steps.log"

# The design's depths do not fit their prompts: round_profile needs depth + 647 tokens, `long`
# renders 19483 (19000 + 647 > it) and `long250k` 249978 (262144 + 647 > it). The nearest depths
# that fit: 18000 on long (the ≤20K prose target) and 240000 on long250k (the 240K regime).
echo "=== round_profile at 20K, MV_COLZ off / on ==="
cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/profile-20k-base.jsonl" 2>&1 | tee "$OUT/colz-profile-20k-base.log"
MV_COLZ=1 cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/profile-20k-colz.jsonl" 2>&1 | tee "$OUT/colz-profile-20k-colz.log"

echo "=== round_profile at the serving depth, MV_COLZ off / on ==="
cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/profile-240k-base.jsonl" 2>&1 | tee "$OUT/colz-profile-240k-base.log"
MV_COLZ=1 cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/profile-240k-colz.jsonl" 2>&1 | tee "$OUT/colz-profile-240k-colz.log"

echo
echo "STEP 5 done. Send these files back:"
ls -l "$OUT"/colz-* "$OUT"/profile-*