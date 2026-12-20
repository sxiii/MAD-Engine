#!/usr/bin/env bash
# Step 17d (R3 parity, state-hash trace, r2): the tree arm's tokens diverge from the chain
# arm's right at the first [0, 2] conversion, and the whole-plane cache hashes say only "the
# cache diverged" — so this run hashes the state after every round with per-cell granularity
# (MAD_STATE_TRACE): per-cell K/V hashes of the last 16 boundary cells, per-block pooled
# hashes, the raw leading bytes of the boundary cell's K/V planes and ring slot, the step
# words v[0..19] as the trunk read them, and both tkv 4 KiB slots' leading bytes. Together
# these say WHICH cell diverged, whether the [0, 2] fix-up wrote anything into it, and what
# the fix-up gate actually read.
# Each arm traces to its own file (r1 bug: both arms appended to one file).
# Card must be free. Previous step17b/17d outputs are archived with a .r1 suffix first.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

for f in "$OUT"/p4b-*; do
    [ -e "$f" ] && mv -f "$f" "$f.r1"
done
rm -f "$OUT/mad-trace-chain.jsonl" "$OUT/mad-trace-tree.jsonl"

echo "=== 17d-1: chain arm, state trace ==="
export MAD_STATE_TRACE="$OUT/mad-trace-chain.jsonl"
start_server p4b-chain --spec 2 --round-log "$OUT/p4b-chain.rounds.jsonl" \
    --test-token-log "$OUT/p4b-chain.tokens.jsonl"
bench p4b-chain reason 407 --n 128 --seeds 2
stop_server
unset MAD_STATE_TRACE

echo "=== 17d-2: tree arm, state trace ==="
export MAD_STATE_TRACE="$OUT/mad-trace-tree.jsonl"
start_server p4b-tree --spec 2 --spec-tree --round-log "$OUT/p4b-tree.rounds.jsonl" \
    --test-token-log "$OUT/p4b-tree.tokens.jsonl"
bench p4b-tree reason 407 --n 128 --seeds 2
stop_server
unset MAD_STATE_TRACE

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]

def parse(name):
    """Trace rows of one arm, skipping any unparseable line."""
    rows = []
    try:
        for line in open(f"{out}/mad-trace-{name}.jsonl"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except FileNotFoundError:
        pass
    return rows

def segments(rows):
    """Split into generation segments: a pos regression OR an upward jump starts a new one
    (warm-up ends -> a seed restarts at its prompt length)."""
    segs, cur, prev = [], [], None
    for r in rows:
        if prev is not None and (r["committed"] < prev - 4 or r["committed"] > prev + 6):
            segs.append(cur)
            cur = []
        cur.append(r)
        prev = r["committed"]
    if cur:
        segs.append(cur)
    return segs

def classify(r):
    """The tree verdict path from a round-log row."""
    a, r1, a1 = r["accepted"], r["rej1"], r["alt1"]
    if not r.get("tree"):
        return None
    if a == 2 and r1 == 0:
        return "[0,1,3]"
    if a == 1 and r1 == 0:
        return "[0,1]"
    if a == 0:
        return "[0]"
    if a == 1 and r1 != 0 and r1 == a1:
        return "[0,2]"
    return f"?acc{a}/rej1{r1}"

def paths(name):
    got = {}
    try:
        for r in map(json.loads, open(f"{out}/p4b-{name}.rounds.jsonl")):
            p = classify(r)
            if p:
                got.setdefault((r["seed"], r["prompt_n"]), {})[r["pos"]] = p
    except FileNotFoundError:
        pass
    return got

def diff(a, b):
    """(components that differ, per-cache cell/block indices that differ)."""
    d, cells = [], []
    if a["ple"] != b["ple"]:
        d.append("ple")
    if a["res"] != b["res"]:
        d.append("res")
    for i, (x, y) in enumerate(zip(a["states"], b["states"])):
        if x != y:
            d.append(f"states[{i}]")
    for i, (x, y) in enumerate(zip(a["caches"], b["caches"])):
        tag = "mtp" if i == len(a["caches"]) - 1 else f"c{i}"
        if x.get("cells") != y.get("cells"):
            d.append(f"{tag}.cells({x.get('cells')}/{y.get('cells')})")
        for f in ("k", "v", "p"):
            if x[f] != y[f]:
                d.append(f"{tag}.{f}")
        for f in ("kc", "vc", "pc"):
            bad = [j for j, (u, w) in enumerate(zip(x.get(f, []), y.get(f, []))) if u != w]
            if bad:
                if f == "pc":
                    # block indices: report the cells the blocks cover
                    b0 = x.get("cells", 0) // 4 - len(x.get(f, []))
                    cells.append(f"{tag}.pc cells[{4 * (b0 + bad[0])}..{4 * (b0 + bad[-1]) + 3}]")
                else:
                    lo = x.get("cells", 0) - len(x.get(f, []))  # absolute cell index of element 0
                    cells.append(f"{tag}.{f} cells[{lo + bad[0]}..{lo + bad[-1]}]")
        for f in ("kraw", "vraw", "rraw"):
            if x.get(f) != y.get(f):
                d.append(f"{tag}.{f}")
        for j, (u, w) in enumerate(zip(x["r"], y["r"])):
            if u != w:
                d.append(f"{tag}.r[{j}]")
    return d, cells

ca = segments(parse("chain"))
ct = segments(parse("tree"))
pt = paths("tree")
print(f"segments: chain {len(ca)} ({[len(s) for s in ca]}), tree {len(ct)} ({[len(s) for s in ct]})")
for k in range(min(len(ca), len(ct))):
    A, B = ca[k], ct[k]
    first = None
    for ra, rb in zip(A, B):
        if ra["committed"] != rb["committed"]:
            print(f"segment {k}: committed grids misaligned at {ra['committed']} vs {rb['committed']}")
            break
        d, cells = diff(ra, rb)
        if d:
            first = (ra, rb, d, cells)
            break
    if first is None:
        print(f"segment {k}: identical through {A[-1]['committed']} ({len(A)} rounds) — no state divergence")
        continue
    ra, rb, d, cells = first
    pos = ra["committed"]
    print(f"segment {k}: FIRST DIVERGENCE at committed {pos} (pos {ra['pos']}, "
          f"this round tree={ra['tree']}/{rb['tree']}): {', '.join(d)}")
    if cells:
        print(f"  differing cells/blocks: {', '.join(cells)}")
    # boundary-cell raw bytes of the first cache whose plane diverged, both arms
    for i, (x, y) in enumerate(zip(ra["caches"], rb["caches"])):
        if x.get("k") != y.get("k") or x.get("v") != y.get("v"):
            tag = "mtp" if i == len(ra["caches"]) - 1 else f"c{i}"
            for f in ("kraw", "vraw", "rraw"):
                print(f"  {tag}.{f} chain {x.get(f, '')[:32]}…  tree {y.get(f, '')[:32]}…")
            break
    # step words + tkv slots at the divergence round
    if ra.get("sw") != rb.get("sw"):
        print(f"  sw    chain {ra['sw']}")
        print(f"  sw    tree  {rb['sw']}")
    else:
        print(f"  sw (both) {rb.get('sw')}")
    if ra.get("tkv") != rb.get("tkv"):
        print(f"  tkv0  chain {ra['tkv'][0][:32]}…  tree {rb['tkv'][0][:32]}…")
        print(f"  tkv1  chain {ra['tkv'][1][:32]}…  tree {rb['tkv'][1][:32]}…")
    else:
        print(f"  tkv (both) slot0 {rb['tkv'][0][:32]}… slot1 {rb['tkv'][1][:32]}…")
    ctx = []
    for (seed, np_), found in sorted(pt.items()):
        near = {q: v for q, v in sorted(found.items()) if pos - 40 <= q <= pos + 2}
        if near:
            ctx.append(f"seed{seed}/np{np_}: " + " ".join(f"{q}:{v}" for q, v in near.items()))
    for line in ctx:
        print(f"  {line}")

# every [0, 2] in the tree rounds log, with the trace row that first shows divergence after it
conv = []
for (seed, np_), found in sorted(pt.items()):
    conv += [f"seed{seed}/np{np_}@{q}" for q, v in sorted(found.items()) if v == "[0,2]"]
if conv:
    print(f"[0,2] commits (tree rounds log): {' '.join(conv)}")

print("DONE")
EOF

echo "STEP 17d done. Send these files back:"
ls -la "$OUT"/mad-trace-*.jsonl "$OUT"/p4b-*.rounds.jsonl 2>/dev/null