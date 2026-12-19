#!/usr/bin/env bash
# Step 8 (the future GDN mat-vec project — premise half, cardless): measure before building.
# The GDN theme closed 2026-12-19 with three measured negatives (MV_COLZ, GDN_CONV_BA, 256x2),
# each bit-exact and each rejected by the endpoint referee. What remains of the GDN mass is the
# two mat-vec dispatch bodies:
#   gdn_qkvz — mvd_q5_k, 12288×2048 Q5_K, rpg 64, 256 threads fixed (MVD_RPG / MVD_WAVE knobs)
#   gdn_out  — mvd_q8_0, 2048×4096 Q8_0, rpg 16, wg 256 (MVD8_RPG / MVD8_WG / MVD8_WAVE knobs)
# This step prices both against the round's effective read bandwidth (from the step-7 profiles)
# and census the shaders at every shipped knob shape — the premise check the fusion set's lesson
# demands: premise on paper first, card second, endpoint always.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

echo "=== roofline: the two mat-vec bodies vs the round's effective bandwidth ==="
python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
# Bytes per window pass, 30 GDN layers:
#   qkvz: 12288×2048 Q5_K, 176 B per 256 weights
#   out:   2048×4096 Q8_0,  34 B per  32 weights
QKVZ = 30 * 12288 * 2048 * 176 / 256
OUT = 30 * 2048 * 4096 * 34 / 32
for tag in ("20k", "240k"):
    for line in open(f"{out}/delta-profile-{tag}-base.jsonl"):
        d = json.loads(line)
        if d.get("kind") != "width":
            continue
        gpu = d["gpu_us"]["window"] + d["gpu_us"]["draft"]
        eff = d["bytes"]["round"] / (gpu * 1e-6) / 1e9  # GB/s over the round's GPU spans
        t = {lab: us for lab, us, _ in d["timed_us"]}
        q, o = t.get("window:gdn_qkvz", 0.0), t.get("window:gdn_out", 0.0)
        qb, ob = QKVZ / (q * 1e-6) / 1e9, OUT / (o * 1e-6) / 1e9
        print(f"{tag} cols {d['cols']}: effective {eff:.0f} GB/s | "
              f"qkvz {q:6.0f} us -> {qb:5.0f} GB/s ({100 * qb / eff:3.0f} % of eff) | "
              f"out {o:6.0f} us -> {ob:5.0f} GB/s ({100 * ob / eff:3.0f} % of eff)")
EOF

echo "=== shaderstats census: shipped shapes and knob variants ==="
echo "-- mvd_q5_k (gdn_qkvz), wave32, NCOL 1..4 (256 threads fixed)"
for c in 1 2 3 4; do tools/shaderstats.sh mvd_q5_k 32 $c; done
echo "-- mvd_q8_0 (gdn_out), wave32, NCOL 1..4 × WG 128/256"
for wg in 128 256; do for c in 1 2 3 4; do tools/shaderstats.sh mvd_q8_0 32 $c $wg; done; done
echo "-- the wave64 knob variants (MVD_WAVE / MVD8_WAVE = 64), NCOL 1 and 4"
for c in 1 4; do tools/shaderstats.sh mvd_q5_k 64 $c; tools/shaderstats.sh mvd_q8_0 64 $c 256; done

echo
echo "STEP 8 done (cardless). Read against docs/IDEAS.md's plan update:"
echo "gdn_out near half the effective rate is the project; gdn_qkvz is near read-bound."