#!/usr/bin/env bash
# Step 10 (shapes-sweep follow-up, 2026-12-19): the gates and the endpoint for the GDN pair's
# winner — ssm_out+attn_out on mvd_q8_0 at wave64:wg128:rpg8 (MVD8_WAVE=64 MVD8_WG=128
# MVD8_RPG=8), +11.02 % on the 30×ssm_out + 10×attn_out pair at 3 columns, verdict test-window
# (bench/results/MVD-20261219). The bit gates decide first — the rows kernel must reproduce every
# position at every width — then the endpoint referee: step 8's warm-vs-cold gap (mv_cols' ~396 µs
# for the same product the window labels at ~1194 µs) is the premise the endpoint settles.
# The sweep found no eligible qkvz shape (verdict keep): that knob space is exhausted, consistent
# with the 81–93 %-of-effective read-bound roofline. The exp_down candidate (dedup wave64:wg256:
# rpg128, +3.85 %, test-window) is a separate theme (routed experts), not gated here.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
CAND=(MVD8_RPG=8 MVD8_WG=128 MVD8_WAVE=64)

echo "=== bit gates with the candidate shape ==="
env "${CAND[@]}" cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8-mv-cols.log"
env "${CAND[@]}" cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8-window-vs-steps-f16.log"
KV_Q8=1 env "${CAND[@]}" cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/mvd8-window-vs-steps-q8.log"

echo "=== endpoint: round_profile at 20K, base / candidate ==="
cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/mvd8-profile-20k-base.jsonl" 2>&1 | tee "$OUT/mvd8-profile-20k-base.log"
env "${CAND[@]}" cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
    --out "$OUT/mvd8-profile-20k-win.jsonl" 2>&1 | tee "$OUT/mvd8-profile-20k-win.log"

echo "=== endpoint: round_profile at the serving depth, base / candidate ==="
cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/mvd8-profile-240k-base.jsonl" 2>&1 | tee "$OUT/mvd8-profile-240k-base.log"
env "${CAND[@]}" cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
    --out "$OUT/mvd8-profile-240k-win.jsonl" 2>&1 | tee "$OUT/mvd8-profile-240k-win.log"

echo "=== comparison: round wall, window GPU, every label that moved (base vs candidate) ==="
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
    base, win = rows(f"mvd8-profile-{tag}-base.jsonl"), rows(f"mvd8-profile-{tag}-win.jsonl")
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
            if not lab.startswith("window:"):
                continue
            u, v = tb.get(lab, 0.0), tw.get(lab, 0.0)
            if u + v and abs(v - u) / max(u, 1.0) >= 0.01:
                print(f"                      {lab:26s} {u:8.1f} -> {v:8.1f} us ({100*(v-u)/u:+.2f} %)")
EOF

echo
echo "STEP 10 done. Send these files back:"
ls -l "$OUT"/mvd8-*