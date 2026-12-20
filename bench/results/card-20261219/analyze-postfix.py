#!/usr/bin/env python3
"""Map the post-fix tree round cluster against the chain reference margins.

The fixes (c39a698) do not touch the chain path (accept() never sets the tree commit word, the
attn_prep repairs require tree commit words), so the pre-fix p4b chain round log is a valid
reference for the post-fix chain arm. Margins: tree logs [mg0, mg0, mg1], chain logs [mg0, mg1].
"""
import json, sys

OUT = "/home/sn/card-20261219"

def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

chain = load(f"{OUT}/p4b-chain.rounds.jsonl")
tree_all = load(f"{OUT}/p4-smoke-tree.rounds.jsonl")

# cluster tree rows by timestamp gaps (> 60 s = new run)
tree_all.sort(key=lambda r: r["t"])
clusters = []
cur = [tree_all[0]]
for r in tree_all[1:]:
    if r["t"] - cur[-1]["t"] > 60:
        clusters.append(cur)
        cur = [r]
    else:
        cur.append(r)
clusters.append(cur)
print(f"tree clusters: {[(len(c), round(c[0]['t'],1), round(c[-1]['t'],1)) for c in clusters]}")

# use the LAST cluster (post-fix)
tree = clusters[-1]

def verdict(r):
    rej1, rej2, acc = r["rej1"], r["rej2"], r["accepted"]
    if rej1 != 0 and rej2 == 0:
        return "[0,2]" if acc >= 2 else "[0]"
    if rej2 != 0:
        return "[0,1]"
    return "[0,1,3]" if acc >= 2 else "[0]"

def mg_cmp(r, c):
    """tree margins [mg0, mg0, mg1] vs chain [mg0, mg1] -> (mg0 ok, mg1 ok)"""
    if not r["margins"] or not c["margins"]:
        return None
    tm, cm = r["margins"], c["margins"]
    a = abs(tm[0] - cm[0]) < 1e-9 if len(tm) > 0 and len(cm) > 0 else None
    b = abs(tm[-1] - cm[-1]) < 1e-9 if len(tm) > 1 and len(cm) > 1 else None
    return (a, b)

for seed in (1, 2):
    tr = [r for r in tree if r["seed"] == seed and r["prompt_n"] == 407]
    ch = [r for r in chain if r["seed"] == seed and r["prompt_n"] == 407]
    ch_by_pos = {r["pos"]: r for r in ch}
    print(f"\n=== seed {seed}: {len(tr)} tree rounds, {len(ch)} chain rounds ===")
    first_diff = None
    prev_verdicts = []
    for r in tr:
        v = verdict(r)
        prev_verdicts.append((r["pos"], v))
        if len(prev_verdicts) > 6:
            prev_verdicts.pop(0)
        c = ch_by_pos.get(r["pos"])
        cmp = mg_cmp(r, c) if c else None
        status = ""
        if cmp is None:
            status = "NO-CHAIN-ROUND"
        elif cmp == (True, True):
            status = "match"
        else:
            status = f"DIFF mg0={cmp[0]} mg1={cmp[1]}"
            if first_diff is None:
                first_diff = r["pos"]
        if status != "match" or v in ("[0,2]", "[0,1,3]"):
            hist = " ".join(f"{p}:{vv}" for p, vv in prev_verdicts[:-1])
            print(f"  pos {r['pos']:4d} {v:8s} acc={r['accepted']} drafts={r['drafted']} "
                  f"margins={r['margins']} | {status} | since-last-diff: {hist}")
    print(f"  first margin diff at pos {first_diff}")
    # verdict census
    from collections import Counter
    print(f"  verdicts: {Counter(verdict(r) for r in tr)}")