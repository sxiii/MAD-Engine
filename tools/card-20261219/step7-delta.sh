#!/usr/bin/env bash
# Step 7 (the GDN geometry sweep, the last lever before closing the theme): the endpoint measurement
# of the tune-harness winner 256x2 — the delta window at 256 threads per workgroup, 2 rows per wave,
# grid [8,32,1] instead of the shipped [4,32,1]x128.
# The bit gates are already done by the tune harness (bench/results/KT-20261219): check_delta in both
# A/B processes, mv_cols and window_vs_steps (KV_Q8=1) on 256x2 — all green. This step only measures,
# per the endpoint rule: round_profile at the <=20K target and at the serving depth, base and 256x2,
# both arms from the SAME kernel-tuning build so the comparison is self-contained.
# Needs: cargo build --release --features kernel-tuning -p engine --example round_profile
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

echo "=== round_profile at 20K, base / GDN_WIN=256x2 ==="
cargo run -p engine --release --features kernel-tuning --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/delta-profile-20k-base.jsonl" 2>&1 | tee "$OUT/delta-profile-20k-base.log"
GDN_WIN=256x2 cargo run -p engine --release --features kernel-tuning --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/delta-profile-20k-win.jsonl" 2>&1 | tee "$OUT/delta-profile-20k-win.log"

echo "=== round_profile at the serving depth, base / GDN_WIN=256x2 ==="
cargo run -p engine --release --features kernel-tuning --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/delta-profile-240k-base.jsonl" 2>&1 | tee "$OUT/delta-profile-240k-base.log"
GDN_WIN=256x2 cargo run -p engine --release --features kernel-tuning --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/delta-profile-240k-win.jsonl" 2>&1 | tee "$OUT/delta-profile-240k-win.log"

echo "=== comparison: round wall, window GPU, gdn labels (base vs 256x2) ==="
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

for tag in ("20k", "240k"):
    base, win = rows(f"delta-profile-{tag}-base.jsonl"), rows(f"delta-profile-{tag}-win.jsonl")
    print(f"--- {tag} ---")
    for key in sorted(base):
        b, w = base[key], win.get(key)
        if not w:
            continue
        depth, cols = key
        bw, ww = b["wall_us"]["round"], w["wall_us"]["round"]
        bg, wg = b["gpu_us"]["window"], w["gpu_us"]["window"]
        print(f"depth {depth} cols {cols}: round {bw:.0f} -> {ww:.0f} us ({100*(ww-bw)/bw:+.2f} %)")
        print(f"                      window {bg:.0f} -> {wg:.0f} us ({100*(wg-bg)/bg:+.2f} %)")
        tb = {lab: us for lab, us, _ in b["timed_us"]}
        tw = {lab: us for lab, us, _ in w["timed_us"]}
        for lab in sorted(set(tb) | set(tw)):
            if not lab.startswith(("window:gdn", "window:mvd", "window:mvr")):
                continue
            u, v = tb.get(lab, 0.0), tw.get(lab, 0.0)
            print(f"                      {lab:26s} {u:8.1f} -> {v:8.1f} us ({u+v and 100*(v-u)/u:+.2f} %)")
EOF

echo
echo "STEP 7 done. Send these files back:"
ls -l "$OUT"/delta-profile-*