#!/usr/bin/env bash
# Step 2 (MVR_DEDUP re-pair): the window A/B on the current stack — base vs
# `shared` (MVR_DEDUP=1) interleaved in one process, plus the per-family
# ablation that also sizes O2's remaining routed load waits — and the
# bit-identity gate. No server, no endpoint. If `shared` wins, the endpoint
# A/B follows as a separate decision.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
echo "Running the window A/B (AB_SET=k6)…"
AB_SET=k6 cargo test -p engine --release --test window_ab -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvr-k6.log"
echo "Running the bit-identity gate (mv_shapes)…"
cargo test -p engine --release --test mv_shapes -- --ignored --nocapture \
    2>&1 | tee "$OUT/mv-shapes.log"

echo
echo "STEP 2 done. Send these files back:"
ls -l "$OUT"/{mvr-k6.log,mv-shapes.log}