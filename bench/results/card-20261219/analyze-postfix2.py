#!/usr/bin/env python3
"""Corrected: [0,2] has accepted==1; [0,1] accepted==1 rej2!=0; [0] accepted==0; FULL accepted==2.
Also dumps the pos sequences of both arms to find the first pos divergence."""
import json
from collections import Counter

OUT = "/home/sn/card-20261219"

def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

chain = load(f"{OUT}/p4b-chain.rounds.jsonl")
tree_all = load(f"{OUT}/p4-smoke-tree.rounds.jsonl")
tree_all.sort(key=lambda r: r["t"])
clusters, cur = [], [tree_all[0]]
for r in tree_all[1:]:
    if r["t"] - cur[-1]["t"] > 60:
        clusters.append(cur); cur = [r]
    else:
        cur.append(r)
clusters.append(cur)
tree = clusters[-1]

def verdict(r):
    rej1, rej2, acc = r["rej1"], r["rej2"], r["accepted"]
    if rej2 != 0:
        return "[0,1]"
    if rej1 != 0:
        return "[0,2]" if acc == 1 else "[0]"
    return "[0,1,3]" if acc == 2 else "[0]"

for seed in (1, 2):
    tr = [r for r in tree if r["seed"] == seed and r["prompt_n"] == 407]
    ch = [r for r in chain if r["seed"] == seed and r["prompt_n"] == 407]
    ch_by_pos = {r["pos"]: r for r in ch}
    tp = [r["pos"] for r in tr]
    cp = [r["pos"] for r in ch]
    print(f"\n=== seed {seed} ===")
    print("tree pos:", tp)
    print("chain pos:", cp)
    # first pos divergence
    first_div = None
    for i in range(min(len(tp), len(cp))):
        if tp[i] != cp[i]:
            first_div = i
            break
    print(f"first pos-seq divergence: tree {tp[first_div] if first_div is not None else '-'} vs "
          f"chain {cp[first_div] if first_div is not None else '-'} (round index {first_div})")
    print("verdicts tree:", Counter(verdict(r) for r in tr))
    # margin comparison at common positions
    first_mdiff = None
    for r in tr:
        c = ch_by_pos.get(r["pos"])
        if not c:
            continue
        tm, cm = r["margins"], c["margins"]
        if not tm or not cm:
            continue
        ok0 = abs(tm[0] - cm[0]) < 1e-9
        ok1 = abs(tm[-1] - cm[-1]) < 1e-9
        if not (ok0 and ok1) and first_mdiff is None:
            first_mdiff = r["pos"]
    print(f"first margin diff (common pos): {first_mdiff}")
    # show rounds around the first pos divergence with verdicts
    if first_div is not None:
        lo = max(0, first_div - 4)
        print(f"rounds around divergence (tree idx {first_div}):")
        for i in range(lo, min(len(tr), first_div + 6)):
            r = tr[i]
            c = ch_by_pos.get(r["pos"])
            cs = f"chain@{r['pos']}: {verdict(c)} acc={c['accepted']} mg={c['margins']}" if c else "chain: --none--"
            print(f"  tree@{r['pos']:4d} {verdict(r):8s} acc={r['accepted']} mg={r['margins']} | {cs}")