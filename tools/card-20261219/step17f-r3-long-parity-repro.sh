#!/usr/bin/env bash
# Step 17f (R3 P4 follow-up): the A/B report's parity gate failed on the long
# class — 3 of 10 rows produced different tokens in the two arms (long80k s5,
# long128k s3, s4; every short/patch/smoke row identical). The long rows are
# exactly where nv > TOP_BLOCKS = 512, so top-k selects a subset of blocks and
# a stale pooled key can change the selection — fb05f81 retired that
# hypothesis only for the smoke workload (nv <= 134, top-k takes everything).
# The diverging rows' first conversions sit at rel pos 8–16 and the arms'
# first draft-side mismatch right behind, which fits the [0, 2] fix-up's
# pooled-block repair; a plain arm tells us whether it is the tree or a
# pre-existing chain/spec bug at long context that moved the tokens.
#
# This probe runs the three failing rows against a plain server (no --spec)
# plus the two spec arms, each with a round log and a token log, and prints:
#   - which arm's tokens differ from plain decoding (and from which token),
#   - the tree/chain rounds around the first difference (conversion cluster?).
# ~10 min of card: 3 arms x (5 seeds of long80k + 4 of long128k).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

# --seeds N runs seeds 1..N: long80k needs seed 5, long128k needs 3 and 4.
run_arm() {
    local name=$1; shift
    start_server "17f-$name" "$@" \
        --round-log "$OUT/17f-$name.rounds.jsonl" \
        --test-token-log "$OUT/17f-$name.tokens.jsonl"
    bench "17f-$name-80k" long80k 65291 --n 512 --seeds 5
    bench "17f-$name-128k" long128k 127998 --n 512 --seeds 4 --no-warmup
    stop_server
}

echo "=== 17f-1: plain decoding (the reference) ==="
run_arm plain
echo "=== 17f-2: chain depth-2 (--spec 2) ==="
run_arm chain --spec 2
echo "=== 17f-3: tree (--spec 2 --spec-tree) ==="
run_arm tree --spec 2 --spec-tree

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
ROWS = [(65291, 5), (127998, 3), (127998, 4)]
def toks(arm):
    got = {}
    with open(f"{out}/17f-{arm}.tokens.jsonl") as f:
        for r in map(json.loads, f):
            got[(r["prompt_n"], r["seed"])] = r["ids"]
    return got
def rounds(arm):
    got = {}
    with open(f"{out}/17f-{arm}.rounds.jsonl") as f:
        for r in map(json.loads, f):
            got.setdefault((r["prompt_n"], r["seed"]), []).append(r)
    return got
def hashes(arm):
    got = {}
    with open(f"{out}/17f-{arm}-80k.jsonl") as f:
        for r in map(json.loads, f):
            if "seed" in r and not r.get("error"): got[(r["prompt"], r["seed"])] = r["text_hash"]
    with open(f"{out}/17f-{arm}-128k.jsonl") as f:
        for r in map(json.loads, f):
            if "seed" in r and not r.get("error"): got[(r["prompt"], r["seed"])] = r["text_hash"]
    return got
P, C, T = toks("plain"), toks("chain"), toks("tree")
RC, RT = rounds("chain"), rounds("tree")
HC, HT = hashes("chain"), hashes("tree")
PN = {65291: "long80k", 127998: "long128k"}
for np_, seed in ROWS:
    p, c, t = P[(np_, seed)], C[(np_, seed)], T[(np_, seed)]
    def first(a, b):
        return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    fc, ft = first(p, c), first(p, t)
    print(f"### {PN[np_]} seed {seed} ({len(p)}/{len(c)}/{len(t)} tokens;"
          f" hashes chain={'ok' if HC.get((PN[np_], seed)) == HT.get((PN[np_], seed)) else 'DIFFER'})")
    if fc is None and ft is None:
        print("  plain == chain == tree — the row does NOT reproduce here")
        continue
    if fc is None:
        print(f"  chain == plain — TREE moved tokens: first difference tree-vs-plain at token {ft}"
              f" (sequence pos {np_ + ft}, nv {(np_ + ft + 1) // 4})")
    elif ft is None:
        print(f"  tree == plain — CHAIN moved tokens: first difference chain-vs-plain at token {fc}"
              f" (sequence pos {np_ + fc}, nv {(np_ + fc + 1) // 4})")
    else:
        print(f"  BOTH arms differ from plain: chain at token {fc}, tree at token {ft}")
    pos = np_ + (ft if ft is not None else fc)
    for tag, rl in (("chain", RC), ("tree", RT)):
        rs = [r for r in rl.get((np_, seed), []) if pos - 12 <= r["pos"] <= pos + 8]
        for r in rs:
            print(f"  {tag} pos {r['pos']}: {'TREE' if r.get('tree') else '    '} rej1 {r['rej1']}"
                  f" rej2 {r.get('rej2', 0)} acc {r['accepted']} region {r['region']}")
EOF

echo
echo "STEP 17f done. Send these files back:"
ls -l "$OUT"/17f-*