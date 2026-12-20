#!/usr/bin/env bash
# Step 17b (R3 P4 parity diagnosis): step17's smoke found the tree moving
# tokens — both seeds' answers differ from the chain arm's although the tree
# rounds ran (103 of them) and produced text. Two probes, card must be free:
#
#   17b-1 the host gate: spec_equals_plain with SPEC_TREE=1 runs back-to-back
#         tree rounds through the same generate() path serving uses and
#         compares the tokens with plain decoding — greedy, sampled and with
#         penalties, with and without forced rejections. The frozen-state
#         gates (tree_attn / tree_gdn / tree_ple / tree_commit) pass, so if
#         this arm also differs the bug is in what a tree round leaves behind
#         for the next one, and the first differing position narrows it.
#   17b-2 serving with --test-token-log on both arms: the first differing
#         answer token and the rounds around it (tree flag, rejections).
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

echo "=== 17b-1: serving token logs, chain vs tree ==="
start_server p4b-chain --spec 2 --round-log "$OUT/p4b-chain.rounds.jsonl" \
    --test-token-log "$OUT/p4b-chain.tokens.jsonl"
bench p4b-chain reason 407 --n 128 --seeds 2
stop_server

start_server p4b-tree --spec 2 --spec-tree --round-log "$OUT/p4b-tree.rounds.jsonl" \
    --test-token-log "$OUT/p4b-tree.tokens.jsonl"
bench p4b-tree reason 407 --n 128 --seeds 2
stop_server

python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
def toks(name):
    return {r["seed"]: (r["prompt_n"], r["ids"])
            for r in map(json.loads, open(f"{out}/{name}.tokens.jsonl"))}
def rounds(name):
    got = {}
    for r in map(json.loads, open(f"{out}/{name}.rounds.jsonl")):
        got.setdefault((r["seed"], r["prompt_n"]), []).append(r)
    return got
a, b = toks("p4b-chain"), toks("p4b-tree")
ra, rb = rounds("p4b-chain"), rounds("p4b-tree")
for seed in sorted(a):
    np, ia = a[seed]
    _, ib = b[seed]
    i = next((k for k in range(min(len(ia), len(ib))) if ia[k] != ib[k]), None)
    if i is None:
        print(f"seed {seed}: identical ({len(ia)} tokens) — the tree did not move tokens here")
        continue
    pos = np + i
    print(f"seed {seed}: first difference at answer token {i} (sequence position {pos})")
    for tag, rl in (("chain", ra), ("tree", rb)):
        rs = [r for r in rl.get((seed, np), []) if pos - 8 <= r["pos"] <= pos]
        for r in rs:
            print(f"  {tag} pos {r['pos']}: {'TREE' if r.get('tree') else '    '} src {r['source']} "
                  f"drafted {r['drafted']} verified {r['verified']} accepted {r['accepted']} "
                  f"rej1 {r['rej1']} rej2 {r.get('rej2', 0)} alt1 {r['alt1']} region {r.get('region')}")
EOF

# The host gate resets the GPU next to the desktop (2026-12-05, TODO-history.md),
# so it only runs from a text console; the serving probe above locates the
# divergence either way.
echo "=== 17b-2: host gate — the tree end to end (SPEC_TREE=1) ==="
compositor=0
for e in /proc/[0-9]*/comm; do
    case $(cat "$e" 2>/dev/null) in
        Hyprland|sway|kwin_wayland|gnome-shell|niri|river|labwc|weston) compositor=1 ;;
    esac
done
if [ "$compositor" = 1 ]; then
    echo "skipped: a Wayland compositor is running (the test guard would abort anyway);"
    echo "run it from a text console when convenient:"
    echo "  SPEC_TREE=1 SPEC_MODES=greedy,sampled,penalties SPEC_DEPTHS=2 SPEC_SUFFIX= \\"
    echo "  SPEC_PROMPTS=reason,copy SPEC_N=192 \\"
    echo "  cargo test -p engine --release --test spec spec_equals_plain -- --ignored --nocapture"
else
    SPEC_TREE=1 SPEC_MODES=greedy,sampled,penalties SPEC_DEPTHS=2 SPEC_SUFFIX= \
    SPEC_PROMPTS=reason,copy SPEC_N=192 \
    cargo test -p engine --release --test spec spec_equals_plain -- --ignored --nocapture \
        2>&1 | tee "$OUT/p4b-host-gate.log"
fi

echo
echo "STEP 17b done. Send these files back:"
ls -l "$OUT"/p4b-* 2>/dev/null