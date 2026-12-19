#!/usr/bin/env bash
# Step 11 (the mvd8 retune, noise discipline): a second endpoint pair for the shapes-sweep winner
# (MVD8_WAVE=64 MVD8_WG=128 MVD8_RPG=8) before any default change is claimed. Step 10's first pair:
# gdn_out -0.7…-3.4 % in all four cells, the pair (gdn_out + mvd_q8_0) ≈ -52 µs/round ≈ -0.6 % of
# the round wall at 3 col, round wall negative in three of four cells (+0.03 / -0.79 / -0.52 /
# -1.98 %). The bit gates are already green (mv_cols, window_vs_steps F16 and Q8_0, 0 differing
# positions); this repeat is timing only. New --out names so the first pair stays on disk; the
# verdict needs both pairs to agree in sign on the pair labels and the round wall.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
CAND=(MVD8_RPG=8 MVD8_WG=128 MVD8_WAVE=64)

echo "=== endpoint repeat: round_profile at 20K, base / candidate ==="
cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/mvd8r-profile-20k-base.jsonl" 2>&1 | tee "$OUT/mvd8r-profile-20k-base.log"
env "${CAND[@]}" cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/mvd8r-profile-20k-win.jsonl" 2>&1 | tee "$OUT/mvd8r-profile-20k-win.log"

echo "=== endpoint repeat: round_profile at the serving depth, base / candidate ==="
cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/mvd8r-profile-240k-base.jsonl" 2>&1 | tee "$OUT/mvd8r-profile-240k-base.log"
env "${CAND[@]}" cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/mvd8r-profile-240k-win.jsonl" 2>&1 | tee "$OUT/mvd8r-profile-240k-win.log"

echo "=== comparison, both pairs side by side (gdn_out, mvd_q8_0, round wall) ==="
python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]

def rows(name):
    d = {}
    for line in open(f"{out}/{name}"):
        r = json.loads(line)
        if r.get("kind") == "width":
            d[(r["depth"], r["cols"])] = r
    return d

for pair in ("mvd8", "mvd8r"):
    for tag in ("20k", "240k"):
        base, win = rows(f"{pair}-profile-{tag}-base.jsonl"), rows(f"{pair}-profile-{tag}-win.jsonl")
        for key in sorted(base):
            b, w = base[key], win.get(key)
            tb = {lab: us for lab, us, _ in b["timed_us"]}
            tw = {lab: us for lab, us, _ in w["timed_us"]}
            g = tw.get("window:gdn_out", 0) - tb.get("window:gdn_out", 0)
            m = tw.get("window:mvd_q8_0", 0) - tb.get("window:mvd_q8_0", 0)
            bw, ww = b["wall_us"]["round"], w["wall_us"]["round"]
            print(f"{pair} {tag} cols {key[1]}: round {100*(ww-bw)/bw:+.2f} % | "
                  f"gdn_out {g:+.1f} us | mvd_q8_0 {m:+.1f} us | pair {g+m:+.1f} us")
EOF

echo
echo "STEP 11 done. Send these files back:"
ls -l "$OUT"/mvd8r-*