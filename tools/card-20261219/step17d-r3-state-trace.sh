#!/usr/bin/env bash
# Step 17d (R3 parity, state-hash trace): the tree arm's tokens diverge from the chain
# arm's 17-33 positions after the first [0, 2] conversion, while every static audit of
# the tree machinery came back clean — so this run hashes the committed state after
# every round (MAD_STATE_TRACE) and lets the first diverging component name the kernel:
#   states/ple  => the col2 lazy-commit path (group A)
#   caches k/v/pooled/ring => the [0, 2] fix-up / ring repair aftermath (group B)
#   everything (except the MTP cells) equal => the pollution rides the hidden rows, not
#   the caches (win_last col2 residual / res_final path)
# Card must be free. Previous step17b outputs are archived with a .r1 suffix first
# (step17b appends to p4b-*).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

for f in "$OUT"/p4b-*; do
    [ -e "$f" ] && mv "$f" "$f.r1"
done
rm -f "$OUT/mad-trace-chain.jsonl" "$OUT/mad-trace-tree.jsonl"

echo "=== 17d-1: chain arm, state trace ==="
export MAD_STATE_TRACE="$OUT/mad-trace-chain.jsonl"
start_server p4b-chain --spec 2 --round-log "$OUT/p4b-chain.rounds.jsonl" \
    --test-token-log "$OUT/p4b-chain.tokens.jsonl"
bench p4b-chain reason 407 --n 128 --seeds 2
stop_server

echo "=== 17d-2: tree arm, state trace ==="
start_server p4b-tree --spec 2 --spec-tree --round-log "$OUT/p4b-tree.rounds.jsonl" \
    --test-token-log "$OUT/p4b-tree.tokens.jsonl"
bench p4b-tree reason 407 --n 128 --seeds 2
stop_server
unset MAD_STATE_TRACE

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]

def segments(name):
    """Trace rows split into generation segments (a pos regression = next seed/warm-up)."""
    segs, cur, prev = [], [], None
    for line in open(f"{out}/mad-trace-{name}.jsonl"):
        r = json.loads(line)
        if prev is not None and r["committed"] < prev - 4:
            segs.append(cur); cur = []
        cur.append(r); prev = r["committed"]
    if cur: segs.append(cur)
    return segs

def classify(r):
    """The tree verdict path from a round-log row."""
    a, r1, a1 = r["accepted"], r["rej1"], r["alt1"]
    if not r.get("tree"): return None
    if a == 2 and r1 == 0: return "[0,1,3]"
    if a == 1 and r1 == 0: return "[0,1]"
    if a == 0: return "[0]"
    if a == 1 and r1 != 0 and r1 == a1: return "[0,2]"
    return f"?acc{a}/rej1{r1}"

def paths(name):
    got = {}
    try:
        for r in map(json.loads, open(f"{out}/p4b-{name}.rounds.jsonl")):
            p = classify(r)
            if p: got.setdefault((r["seed"], r["prompt_n"]), {})[r["pos"]] = p
    except FileNotFoundError:
        pass
    return got

def diff(a, b):
    """Components whose hashes differ between two trace rows."""
    d = []
    for i, (x, y) in enumerate(zip(a["states"], b["states"])):
        if x != y: d.append(f"states[{i}]")
    if a["ple"] != b["ple"]: d.append("ple")
    if a["res"] != b["res"]: d.append("res")
    for i, (x, y) in enumerate(zip(a["caches"], b["caches"])):
        tag = "mtp" if i == len(a["caches"]) - 1 else f"cache[{i}]"
        for f in ("k", "v", "p"):
            if x[f] != y[f]: d.append(f"{tag}.{f}")
        for j, (u, v) in enumerate(zip(x["r"], y["r"])):
            if u != v: d.append(f"{tag}.r[{j}]")
    if a.get("cells") != b.get("cells") or any(
            x.get("cells") != y.get("cells") for x, y in zip(a["caches"], b["caches"])):
        d.append("cells-count")
    return d

ca, ct = segments("chain"), segments("tree")
pt = paths("tree")
print(f"segments: chain {len(ca)} ({[len(s) for s in ca]}), tree {len(ct)} ({[len(s) for s in ct]})")
for k in range(min(len(ca), len(ct))):
    A, B = ca[k], ct[k]
    first = None
    for ra, rb in zip(A, B):
        if ra["committed"] != rb["committed"]:
            print(f"segment {k}: committed grids misaligned at {ra['committed']} vs {rb['committed']}")
            break
        d = diff(ra, rb)
        if d:
            first = (ra, rb, d)
            break
    if first is None:
        print(f"segment {k}: identical through {A[-1]['committed']} ({len(A)} rounds) — no state divergence")
        continue
    ra, rb, d = first
    pos = ra["committed"]
    # tree verdict paths around this position, from every prompt group of the round log
    ctx = []
    for (seed, np_), found in sorted(pt.items()):
        near = {q: v for q, v in sorted(found.items()) if pos - 40 <= q <= pos + 2}
        if near:
            ctx.append(f"seed{seed}/np{np_}: " + " ".join(f"{q}:{v}" for q, v in near.items()))
    print(f"segment {k}: FIRST STATE DIVERGENCE at committed {pos} (pos {ra['pos']}, "
          f"this round tree={ra['tree']}/{rb['tree']}): {', '.join(d)}")
    for line in ctx:
        print(f"  {line}")
EOF

echo "STEP 17d done. Send these files back:"
ls -la "$OUT"/mad-trace-*.jsonl "$OUT"/p4b-*.rounds.jsonl 2>/dev/null