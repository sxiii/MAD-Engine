#!/usr/bin/env bash
# Step 17d (R3 parity, state-hash trace, r2): the tree arm's tokens diverge from the chain
# arm's right at the first [0, 2] conversion, and the whole-plane cache hashes say only "the
# cache diverged" — so this run hashes the state after every round with per-cell granularity
# (MAD_STATE_TRACE): per-cell K/V hashes of the last 16 boundary cells, per-block pooled
# hashes, the raw leading bytes of the boundary cell's K/V planes and ring slot, the step
# words v[0..19] as the trunk read them, and the per-attention-layer tree-stash regions'
# leading bytes (r3 fix: each layer stashes into its own 8 KiB region). Together these say
# WHICH cell diverged, whether the [0, 2] fix-up wrote anything into it, and what the fix-up
# gate actually read.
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
    # join on committed: the arms advance by different amounts per round, so only the
    # rows that reached the same sequence position are comparable
    da = {r["committed"]: r for r in ca[k]}
    db = {r["committed"]: r for r in ct[k]}
    common = sorted(set(da) & set(db))
    skipped_a = sorted(set(da) - set(db))
    skipped_b = sorted(set(db) - set(da))
    first = None
    for c in common:
        d, cells = diff(da[c], db[c])
        if d:
            first = (c, da[c], db[c], d, cells)
            break
    if skipped_a or skipped_b:
        print(f"segment {k}: {len(skipped_a)} chain-only + {len(skipped_b)} tree-only committed rows "
              f"(tree-only: {skipped_b[:12]}{'…' if len(skipped_b) > 12 else ''})")
    if first is None:
        print(f"segment {k}: identical at all {len(common)} common positions through "
              f"{common[-1] if common else '?'} — no state divergence")
        continue
    c, ra, rb, d, cells = first
    print(f"segment {k}: FIRST DIVERGENCE at committed {c} (chain round pos {ra['pos']} tree={ra['tree']}, "
          f"tree round pos {rb['pos']} tree={rb['tree']}): {', '.join(d)}")
    if cells:
        print(f"  differing cells/blocks: {', '.join(cells)}")
    for i, (x, y) in enumerate(zip(ra["caches"], rb["caches"])):
        if x.get("k") != y.get("k") or x.get("v") != y.get("v"):
            tag = "mtp" if i == len(ra["caches"]) - 1 else f"c{i}"
            for f in ("kraw", "vraw", "rraw"):
                print(f"  {tag}.{f} chain {x.get(f, '')[:48]}  tree {y.get(f, '')[:48]}")
    if ra.get("sw") != rb.get("sw"):
        print(f"  sw    chain {ra['sw']}")
        print(f"  sw    tree  {rb['sw']}")
    else:
        print(f"  sw (both) {rb.get('sw')}")
    # stash-vs-cell: the tree stash is PER ATTENTION LAYER now (entry = (lay*2+slot)*3 + off_idx,
    # offs 0=K head, 544=Q8 V head, 3072=raw key). For each diverging cache, does the tree arm's
    # boundary-cell content match its OWN layer's region (healthy) or another layer's (the old
    # shared-slot bug, or a fresh cross-layer leak)?
    tk = rb.get("tkv") or {}
    wstash, rstash = (tk.get("w", []), tk.get("r", [])) if isinstance(tk, dict) else ([], [])
    if wstash:
        offs = (0, 544, 3072)
        onames = {0: "K0", 544: "Q8V", 3072: "kraw"}
        f_oi = {"kraw": 0, "vraw": 1, "rraw": 2}
        par = int(rb["sw"][18], 16) if len(rb.get("sw", [])) > 18 else 0
        nlay = len(wstash) // 6
        def ent(lay, sl, oi):
            return wstash[(lay * 2 + sl) * 3 + oi]
        print(f"  tree host parity v18={par}; per-layer window-arena stash ({nlay} layers):")
        for lay in range(nlay):
            shown = " ".join(f"s{sl}@{onames[o]}:{ent(lay, sl, oi)[:24]}…"
                             for sl in (0, 1) for oi, o in enumerate(offs))
            print(f"    L{lay}: {shown}")
        print(f"  resident-arena tkv @0: {rstash[0][:32] if rstash else '?'}… "
              f"(aliases window layer 0)")
        # automatic match: for each cache whose boundary-cell bytes differ, which layer regions
        # does the tree arm's kraw/vraw/rraw appear in?
        for i, (x, y) in enumerate(zip(ra["caches"], rb["caches"])):
            is_mtp = i == len(ra["caches"]) - 1
            tag = "mtp" if is_mtp else f"c{i}"
            for f in ("kraw", "vraw", "rraw"):
                if x.get(f) and x[f] != y.get(f):
                    val = y.get(f, "")
                    oi = f_oi[f]
                    own = [f"s{sl}/@{offs[oi]}" for sl in (0, 1)
                           if not is_mtp and ent(i, sl, oi) and val.startswith(ent(i, sl, oi)[:24])]
                    others = [f"L{l}/s{sl}/@{offs[oi]}" for l in range(nlay) for sl in (0, 1)
                              if l != i and wstash[(l * 2 + sl) * 3 + oi]
                              and val.startswith(wstash[(l * 2 + sl) * 3 + oi][:24])]
                    if own and not others:
                        verdict = "matches OWN layer"
                    elif others:
                        verdict = "IN STASH: " + ",".join(others) + (" +own" if own else "")
                    elif own:
                        verdict = "IN STASH: " + ",".join(own)
                    else:
                        verdict = "not in stash"
                    print(f"  {tag}.{f} tree {val[:48]}  {verdict}")
    elif ra.get("tkv") != rb.get("tkv"):
        print(f"  tkv0  chain {ra['tkv'][0][:48]}…  tree {rb['tkv'][0][:48]}…")
        print(f"  tkv1  chain {ra['tkv'][1][:48]}…  tree {rb['tkv'][1][:48]}…")
    else:
        print(f"  tkv (both) slot0 {rb['tkv'][0][:48]}… slot1 {rb['tkv'][1][:48]}…")
    if rb.get("host"):
        print(f"  tree host: {rb['host']}")
        print(f"  chain host: {ra.get('host')}")
    ctx = []
    for (seed, np_), found in sorted(pt.items()):
        near = {q: v for q, v in sorted(found.items()) if c - 40 <= q <= c + 2}
        if near:
            ctx.append(f"seed{seed}/np{np_}: " + " ".join(f"{q}:{v}" for q, v in near.items()))
    for line in ctx:
        print(f"  {line}")

# the rounds leading up to each first divergence: verdicts around the committed boundary
conv = []
for (seed, np_), found in sorted(pt.items()):
    conv += [f"seed{seed}/np{np_}@{q}" for q, v in sorted(found.items()) if v == "[0,2]"]
if conv:
    print(f"[0,2] commits (tree rounds log): {' '.join(conv)}")

print("DONE")
EOF

echo "STEP 17d done. Send these files back:"
ls -la "$OUT"/mad-trace-*.jsonl "$OUT"/p4b-*.rounds.jsonl 2>/dev/null