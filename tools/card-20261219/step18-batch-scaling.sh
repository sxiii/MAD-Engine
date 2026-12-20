#!/usr/bin/env bash
# Step 18 (batch scaling + trunk profile): the "1050 tok/s on a friend's card"
# question, measured. 35B-A3B IQ4_XS touches ~1.7-2.0 GB of weights per token;
# 960 GB/s on the XTX caps single-stream decode near ~500 tok/s, so 1050 is
# either a batched total, another card, or another measurement. Two levers the
# engine has: resident seats (--seqs, 1 or 2 only — options.rs dies beyond) and
# tokens per round (spec). This runs every combination of
#   arm ∈ {plain, chain(--spec 2)} × --seqs ∈ {1, 2} × concurrent streams ∈ {1, 2}
# (reason 407 + 512 tokens per stream, one stream = one request, all streams
# identical so the sum is a clean total) and prints:
#   - per-stream and TOTAL outside tok/s per combo (the throughput a client sees),
#   - the seqs=2/concurrency=2 vs concurrency=1 ratio — the verdict on whether
#     seats parallelise or just time-share (the docs say the decoder works on
#     one sequence at a time; this measures what that costs),
#   - the round profile (verify/round ms) per arm from the concurrency-1 logs —
#     the trunk half of the profile, where trunk_wait dominates.
# ~6 min of card: 8 server loads + short runs. A combo whose server dies (the
# seqs=2 budget check, VRAM) is logged as FAILED and the sweep continues.
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

card_prepare

PROMPT=reason
PTOK=407
N=512

# run_combo ARM SEQ CONC — in a subshell at the call site: start_server dies on
# a server that fails its budget check, and one dead combo must not kill the sweep.
run_combo() {
    local arm=$1 seqs=$2 conc=$3
    local name="18-$arm-s$seqs-c$conc"
    local flags=()
    [[ $arm == chain ]] && flags+=(--spec 2)
    start_server "$name" "${flags[@]}" --seqs "$seqs" \
        --round-log "$OUT/$name.rounds.jsonl"
    local pids=()
    for ((i = 1; i <= conc; i++)); do
        target/release/bench-endpoint --url "$URL" --prompts "$PROMPT" \
            --expect-prompt-tokens "$PTOK" --label "CARD $name st$i" \
            --out "$OUT/$name-st$i.jsonl" --n "$N" \
            > "$OUT/$name-st$i.runner.log" 2>&1 &
        pids+=($!)
    done
    local rc=0
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    stop_server
    return $rc
}

for arm in plain chain; do
    for combo in "1 1" "2 1" "2 2" "1 2"; do
        set -- $combo
        echo "=== 18: arm $arm, --seqs $1, $2 concurrent stream(s) ==="
        ( run_combo "$arm" "$1" "$2" ) \
            || echo "combo $arm/seqs$1/conc$2 FAILED (see $OUT/18-$arm-s$1-c$2.server.log)"
    done
done

python3 - "$OUT" <<'EOF'
import glob, json, sys
out = sys.argv[1]
def rows(pat):
    got = []
    for f in glob.glob(pat):
        for r in map(json.loads, open(f)):
            if "seed" in r and not r.get("error"): got.append(r)
    return got
print(f"{'arm':<6} {'seqs':>4} {'conc':>4} {'streams':>8} {'total out tok/s':>15} "
      f"{'per-stream (min..max)':>22} {'TTFT ms':>9} {'wall s':>7}")
base = {}
for arm in ("plain", "chain"):
    for seqs in (1, 2):
        for conc in (1, 2):
            rs = rows(f"{out}/18-{arm}-s{seqs}-c{conc}-st*.jsonl")
            if not rs:
                print(f"{arm:<6} {seqs:>4} {conc:>4} {'—':>8}  (no rows — combo failed?)")
                continue
            tot = sum(r["ext_tok_s"] for r in rs)
            per = sorted(r["ext_tok_s"] for r in rs)
            ttft = sum(r["ttft_ms"] for r in rs) / len(rs)
            wall = max(r["wall_s"] for r in rs)
            print(f"{arm:<6} {seqs:>4} {conc:>4} {len(rs):>8} {tot:>15.1f} "
                  f"{per[0]:>9.1f}..{per[-1]:<8.1f} {ttft:>9.1f} {wall:>7.2f}")
            if conc == 1: base[(arm, seqs)] = tot
for arm in ("plain", "chain"):
    a, b = base.get((arm, 1)), None
    rs = rows(f"{out}/18-{arm}-s2-c2-st*.jsonl")
    if a and rs:
        tot = sum(r["ext_tok_s"] for r in rs)
        print(f"{arm}: seqs=2 conc=2 total {tot:.1f} vs seqs=1 conc=1 {a:.1f} "
              f"= x{tot / a:.2f} — {'SEATS PARALLELISE' if tot / a > 1.6 else 'seats time-share; batching is not a lever'}")
print()
print("== round profile (concurrency 1, ms per round: verify p10 / median / p90) ==")
for arm in ("plain", "chain"):
    rs = [r for r in rows(f"{out}/18-{arm}-s1-c1.rounds.jsonl") if "verify_ms" in r]
    if not rs: continue
    v = sorted(r["verify_ms"] for r in rs)
    rd = sorted(r["round_ms"] for r in rs)
    n = len(rs)
    q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))]
    acc = sum(r["accepted"] for r in rs)
    print(f"{arm:<6} {n} rounds, verify {q(v,.1):.2f} / {q(v,.5):.2f} / {q(v,.9):.2f}, "
          f"round {q(rd,.1):.2f} / {q(rd,.5):.2f} / {q(rd,.9):.2f}, "
          f"accepted {acc}/{n} rounds")
EOF

echo
echo "STEP 18 done. Send these files back:"
ls -l "$OUT"/18-* 2>/dev/null | head -40