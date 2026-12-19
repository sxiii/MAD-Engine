#!/usr/bin/env bash
# Step 13 (the routed-expert theme's opening move): the shapes sweep's exp_down winner and its
# decomposition. The sweep (bench/results/MVD-20261219) gave mvr_q4_k dedup:wave64:wg256:rpg128
# +3.85 % at 3 columns, verdict test-window; the shipped default is slots, wg256, rpg64, wave32.
# Two candidates, because the winner rides two changes:
#   A — the sweep winner as swept: MVR_DEDUP=1 MVR_RPG_Q4K=128 MV_WAVE=64. MV_WAVE is global and
#       bit-neutral by design (the kernels reduce inside 32-lane halves either way), but it also
#       moves the skeleton mat-vecs and gdn_qkvz to wave64 — the endpoint comparison shows the
#       whole family, which is the point.
#   B — the decomposition probe: MVR_DEDUP=1 MVR_RPG_Q4K=128 without the global wave. If B carries
#       the win, A's wave ride-along is noise; if only A wins, the wave64 family matters.
# exp_gate_up rides MVR_DEDUP too (its own sweep winner, rpg16, was not eligible — rpg stays 32).
# Protocol as step 10/11: bit gates first (MV_WAVE=64's neutrality is proven by the gates, not
# assumed), then endpoint pairs at 18K and 240K. A winner gets a repeat pair before any claim.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare
A=(MVR_DEDUP=1 MVR_RPG_Q4K=128 MV_WAVE=64)
B=(MVR_DEDUP=1 MVR_RPG_Q4K=128)

echo "=== bit gates with candidate A (the sweep winner, wave64 riding) ==="
env "${A[@]}" cargo test -p engine --release --test matvec mv_cols -- --ignored --nocapture \
    2>&1 | tee "$OUT/expdown-mv-cols-a.log"
env "${A[@]}" cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/expdown-window-vs-steps-a-f16.log"
KV_Q8=1 env "${A[@]}" cargo test -p engine --release --test window window_vs_steps -- --ignored --nocapture \
    2>&1 | tee "$OUT/expdown-window-vs-steps-a-q8.log"

profile() { # $1 = tag suffix, $2.. = env assignments
    local tag=$1; shift
    env "$@" cargo run -p engine --release --example round_profile -- --depths 18000 --prompt long \
        --out "$OUT/expdown-profile-20k-$tag.jsonl" 2>&1 | tee "$OUT/expdown-profile-20k-$tag.log"
    env "$@" cargo run -p engine --release --example round_profile -- --depths 240000 --prompt long250k --ctx 262144 \
        --out "$OUT/expdown-profile-240k-$tag.jsonl" 2>&1 | tee "$OUT/expdown-profile-240k-$tag.log"
}

echo "=== endpoint: base, then A, then B ==="
profile base
profile a "${A[@]}"
profile b "${B[@]}"

echo "=== comparison: round wall and the family labels, base vs A vs B ==="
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

LABELS = ("window:mvr_q4_k", "window:mvr_iq4_xs", "window:gdn_qkvz",
          "window:mv_q8_0", "window:mv_f32")
for tag in ("20k", "240k"):
    base = rows(f"expdown-profile-{tag}-base.jsonl")
    arms = {n: rows(f"expdown-profile-{tag}-{n}.jsonl") for n in ("a", "b")}
    for key in sorted(base):
        b = base[key]
        bw = b["wall_us"]["round"]
        tb = {lab: us for lab, us, _ in b["timed_us"]}
        line = f"{tag} cols {key[1]}: round {bw:.0f} us"
        for n, w in arms.items():
            ww = w[key]["wall_us"]["round"]
            tw = {lab: us for lab, us, _ in w[key]["timed_us"]}
            fam = " ".join(f"{lab.split(':')[1]} {tw.get(lab, 0) - tb.get(lab, 0):+.0f}"
                           for lab in LABELS)
            line += f"\n     {n}: round {100 * (ww - bw) / bw:+.2f} % | {fam}"
        print(line)
EOF

echo
echo "STEP 13 done. Send these files back:"
ls -l "$OUT"/expdown-*