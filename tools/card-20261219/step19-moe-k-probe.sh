#!/usr/bin/env bash
# Step 19 (MoE-k probe): the quality-and-speed cost of routing fewer experts.
# MAD_MOE_K (moe.rs) makes ranks >= k of the top-8 unrouted — sentinel ids and
# weights renormalised over the first k (moe_route.glsl) — so the routed
# kernels read fewer expert bytes on both the decode and the prefill path.
# k = 8 is byte-for-byte the old model; k < 8 is a measurement, not a shipping
# configuration (it changes the model and the MTP head's acceptance).
#
#   Phase q (quality, greedy temp 0): k in {8, 6, 5, 4} on reason + copy,
#     seeds 1-2, 256 tokens; each row's tokens are compared with k = 8's —
#     the first-divergence position is the sensitivity canary (longer = the
#     pruned model behaves more like the full one). If temp 0 is rejected by
#     the sampler, use --temp 0.01.
#   Phase s (speed, sampled temp 1.0): the same k's on reason + copy, seeds
#     1-5, 512 tokens; median inside tok/s per k and the text_hash rows that
#     moved vs k = 8 (coarse: any logit nudge flips sampled tokens).
#
# Expectations from our own profiles (TODO K3/O2, window ABL): routed experts
# are ~20-26 % of window time and already read at ~690 GB/s, so k 8 -> 5 buys
# single-digit percent at best; this measures whether the quality cost is even
# smaller than that. ~8 min of card: 8 server loads + short runs.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

run_k() { # PHASE K — quality (q) or speed (s)
    local phase=$1 k=$2
    local name="19-$phase-k$k"
    echo "--- $name: MAD_MOE_K=$k ---"
    export MAD_MOE_K=$k
    local extra
    if [[ $phase == q ]]; then
        extra="--temp 0 --seeds 2 --n 256"
    else
        extra="--seeds 5 --n 512"
    fi
    start_server "$name" --round-log "$OUT/$name.rounds.jsonl" \
        --test-token-log "$OUT/$name.tokens.jsonl"
    # shellcheck disable=SC2086
    bench "$name-reason" reason 407 $extra
    # shellcheck disable=SC2086
    bench "$name-copy" copy 1307 $extra
    stop_server
    unset MAD_MOE_K
}

echo "=== 19-q: quality (greedy), first divergence vs k=8 ==="
for k in 8 6 5 4; do run_k q "$k"; done
echo "=== 19-s: speed (sampled), tok/s and moved rows vs k=8 ==="
for k in 8 6 5 4; do run_k s "$k"; done

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
def toks(k):
    got = {}
    with open(f"{out}/19-q-k{k}.tokens.jsonl") as f:
        for r in map(json.loads, f):
            got[(r["prompt_n"], r["seed"])] = r["ids"]
    return got
def rows(name):
    got = []
    for suf in ("reason", "copy"):
        with open(f"{out}/19-s-{name}-{suf}.jsonl") as f:
            got += [r for r in map(json.loads, f) if "seed" in r and not r.get("error")]
    return got
PN = {407: "reason", 1307: "copy"}
print("== quality: greedy first-divergence position vs k=8 (tokens, longer = less sensitive) ==")
base = toks(8)
for k in (6, 5, 4):
    tk = toks(k)
    line = []
    for key in sorted(base):
        b, t = base[key], tk.get(key, [])
        d = next((i for i in range(min(len(b), len(t))) if b[i] != t[i]), min(len(b), len(t)))
        line.append(f"{PN.get(key[0], key[0])}/s{key[1]}: {d}")
    print(f"  k={k}: " + "  ".join(line))
print("== speed: sampled median inside tok/s per k (min..max over seeds) ==")
for k in (8, 6, 5, 4):
    rs = rows(f"s-k{k}")
    for p in ("reason", "copy"):
        v = sorted(r["tok_s"] for r in rs if r["prompt"] == p)
        if v:
            print(f"  k={k} {p:<7} {v[len(v)//2]:>6.1f}  ({v[0]:.1f}..{v[-1]:.1f})")
print("== moved rows vs k=8 (sampled text_hash; coarse) ==")
h8 = {(r["prompt"], r["seed"]): r["text_hash"] for r in rows("s-k8")}
for k in (6, 5, 4):
    moved = sum(1 for r in rows(f"s-k{k}")
                if h8.get((r["prompt"], r["seed"])) != r["text_hash"])
    print(f"  k={k}: {moved}/10 rows moved")
EOF

echo
echo "STEP 19 done. Send these files back:"
ls -l "$OUT"/19-* 2>/dev/null | head -30