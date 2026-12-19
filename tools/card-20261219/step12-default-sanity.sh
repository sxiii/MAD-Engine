#!/usr/bin/env bash
# Step 12 (the shipped mvd8 retune, final sanity): the gates without any env — the default path
# itself must now carry the retuned shape (mvd_q8_0 (8, 128) at wave64, commit ada9bca fixed
# from_env to honour the mvd_wave default). The with-knobs gates were already green (step 10);
# this checks the wiring: mv_cols' GDN-out rows timings should land near the candidate's warm
# numbers (~11.1–12.0 µs at 1–3 col), and window_vs_steps must keep 0 differing positions at
# F16 and Q8_0 K/V. Two minutes of card time; run before trusting a server rebuild.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
echo "=== mv_cols with the shipped defaults (no env) ==="
cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8d-mv-cols.log"
echo "=== window_vs_steps with the shipped defaults, F16 / Q8_0 ==="
cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8d-window-vs-steps-f16.log"
KV_Q8=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8d-window-vs-steps-q8.log"

echo
echo "Grep the GDN-out rows line — it should read ≈11.1/11.6/12.0 µs (1–3 col), the candidate's"
echo "warm shape, not the old 11.4/12.2/13.2:"
grep "GDN out" "$OUT/mvd8d-mv-cols.log" || true
echo
echo "STEP 12 done. Send these files back:"
ls -l "$OUT"/mvd8d-*