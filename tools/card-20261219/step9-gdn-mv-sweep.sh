#!/usr/bin/env bash
# Step 9 (the future GDN mat-vec project — card half): is the existing knob space exhausted?
# Run only after step 8's premise stands (gdn_out's half-rate gap not explained by traffic).
# The manifest's shapes family sweeps every mat-vec shape against the reference — including the
# GDN pair: MVD_RPG / MVD_WAVE for mvd_q5_k (gdn_qkvz), MVD8_RPG / MVD8_WG / MVD8_WAVE for
# mvd_q8_0 (gdn_out) — under the chain rule, with the screen's spill filter in front.
# A qualifying shape is applied through the env knobs only; a new kernel body is a separate,
# gated piece (bit-identity first, switch off by default, endpoint referee).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
OUT_BENCH="bench/results/MVD-$(date +%Y%m%d)"
python3 -u tools/tune/runner.py --only shapes --card card1 --out "$OUT_BENCH"

echo
echo "If the sweep qualifies a gdn_qkvz / gdn_out shape (chain verdict keep), gate it with the"
echo "knob env set, before anything else:"
echo "  MVD_RPG=… cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture"
echo "  MVD8_RPG=… MVD8_WG=… KV_Q8=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture"
echo "and only then measure at the endpoint (round_profile 18K/long and 240K/long250k, off/on,"
echo "the step-7 pattern). A shape that fails the endpoint stays a knob record, not a ship."