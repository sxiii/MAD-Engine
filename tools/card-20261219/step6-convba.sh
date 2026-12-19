#!/usr/bin/env bash
# Step 6 (the GDN fusion set, piece 2): the GDN_CONV_BA verification and measurement.
#   1. bit gates with the switch on: window_vs_steps at the F16 and the Q8_0 K/V configuration —
#      the window against one-token steps, the referee of the set;
#   2. the census: round_profile labels — with the switch on the gdn_ba dispatches must be gone and
#      gdn_conv_ba must carry the 30 layers;
#   3. the measurement the design asks for: round_profile at the ≤20K target and at the serving
#      depth, with the switch off and on (the depths that fit their prompts: 18000 on long,
#      240000 on long250k — the design's 19000/262144 never fit, commit 62fb69d).
# The switch is off by default; the plain path is untouched when it is off.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
echo "=== bit gates with GDN_CONV_BA=1 ==="
GDN_CONV_BA=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/convba-window-vs-steps-f16.log"
KV_Q8=1 GDN_CONV_BA=1 cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/convba-window-vs-steps-q8.log"

echo "=== round_profile at 20K, GDN_CONV_BA off / on ==="
cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/convba-profile-20k-base.jsonl" 2>&1 | tee "$OUT/convba-profile-20k-base.log"
GDN_CONV_BA=1 cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/convba-profile-20k-fused.jsonl" 2>&1 | tee "$OUT/convba-profile-20k-fused.log"

echo "=== round_profile at the serving depth, GDN_CONV_BA off / on ==="
cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/convba-profile-240k-base.jsonl" 2>&1 | tee "$OUT/convba-profile-240k-base.log"
GDN_CONV_BA=1 cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/convba-profile-240k-fused.jsonl" 2>&1 | tee "$OUT/convba-profile-240k-fused.log"

echo "=== census: the GDN labels of the 20K runs (off / on) ==="
python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
for name in ("convba-profile-20k-base.jsonl", "convba-profile-20k-fused.jsonl"):
    labels = {}
    for line in open(f"{out}/{name}"):
        d = json.loads(line)
        if d.get("kind") == "width":
            for lab, us, n in d.get("timed_us", []):
                if lab.startswith("window:gdn"):
                    labels.setdefault(lab, [0, 0.0])
                    labels[lab][0] += n
                    labels[lab][1] += us
    print(name)
    for lab, (n, us) in sorted(labels.items()):
        print(f"  {lab:28s} x{n:3d}  {us:9.1f} us")
EOF

echo
echo "STEP 6 done. Send these files back:"
ls -l "$OUT"/convba-*