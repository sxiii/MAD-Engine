#!/bin/sh
# acceptance-sweep.sh — drafter acceptance A/B for Qwen4-35B-A3B on the XTX.
# One card cycle, one fresh server per drafter configuration, the PROTOCOL.md request
# shape throughout: bench-endpoint copy/long/reason, seeds 1-5, 512 tokens, temp 1.0,
# cold prompts (cache_prompt false), the novel.txt warm-up. The point is the acceptance
# column (draft_n_accepted / draft_n) next to tok/s, so every configuration runs the
# same workloads on the same binary. `serve` runs first and last: the pair is the
# drift check (S5-bar's two consecutive sweeps agreed within 0.3 tok/s).
# Configurations:
#   serve          the serving configuration: --spec 2 --margins 0.5,1 (suffix auto and
#                  --call-margins 0.5,1,2 are the defaults on top of it)
#   bridge         serve + CRIMSON_DRAFT_BRIDGE=1 (upstream's draft bridge: MTP proposals
#                  extended from unambiguous suffixes; never measured on this machine)
#   adaptive       serve + --spec-adaptive (I1's opt-in flag, re-run on the merged build)
#   nosuffix       serve + --no-suffix (suffix off vs the auto default on prose workloads)
#   q4k            serve + --mtp-q4k (the Q5_K -> Q4_K repack; quantify the acceptance dip)
#   tree           serve + --spec-tree (R3's window; measured a loss pre-merge, re-checked)
#   default        no spec flags at all: the automatic XTX selection (depth up to 3,
#                  margins 0.5,1,2) — what a user gets from a bare `mad-engine server`
# Results land under bench/results/acceptance-<stamp>/; summarize with
# tools/acceptance-summary.py DIR. Run inside a tools/card-cycle.sh cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
BENCH=$REPO/target/release/bench-endpoint
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
PORT=${PORT:-18093}
CTX=${CTX:-131072}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/acceptance-$STAMP}
mkdir -p "$OUT" || exit 1

# PROTOCOL.md rules 2/6: record the clock level and the environment block with the results.
cat /sys/class/drm/card1/device/power_dpm_force_performance_level >"$OUT/clocks.txt" 2>&1 || true
cat /sys/class/drm/card1/device/mem_info_vram_used >"$OUT/vram-before.txt" 2>&1 || true
[ -x target/release/bench-env ] && target/release/bench-env >"$OUT/env.txt" 2>&1
git rev-parse HEAD >"$OUT/commit.txt" 2>&1 || true
echo "output: $OUT | engine: $(sha256sum "$ENGINE" | cut -c1-16) | commit: $(cat "$OUT/commit.txt")"

run_sweep() { # $1 label, $2 env prefix ("" for none), rest: extra server args
    label=$1; envs=$2; shift 2
    echo "=== $label: starting engine server ($*) ==="
    env $envs MAD_ENGINE_MODEL=$MODEL "$ENGINE" \
        --host 127.0.0.1 --port "$PORT" --ctx "$CTX" --kv q8 "$@" \
        >"$OUT/server-$label.log" 2>&1 &
    pid=$!
    i=0
    while true; do
        kill -0 "$pid" 2>/dev/null || { echo "$label: server exited before ready"; tail -20 "$OUT/server-$label.log"; return 1; }
        resp=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d.get("data")' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 100 ]; then echo "$label: server failed to become ready"; tail -20 "$OUT/server-$label.log"; kill "$pid" 2>/dev/null; return 1; fi
    done
    echo "=== $label: ready, running the sweep ==="
    "$BENCH" --url "http://127.0.0.1:$PORT" --model mad-engine \
        --prompts copy,long,reason --expect-prompt-tokens 1307,19505,407 \
        --seeds 5 --n 512 --out "$OUT/$label.jsonl" 2>"$OUT/$label.err" \
        || echo "$label: bench-endpoint failed (rc $?)"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 5
}

run_sweep serve "" --spec 2 --margins 0.5,1
run_sweep bridge "CRIMSON_DRAFT_BRIDGE=1" --spec 2 --margins 0.5,1
run_sweep adaptive "" --spec 2 --margins 0.5,1 --spec-adaptive
run_sweep nosuffix "" --spec 2 --margins 0.5,1 --no-suffix
run_sweep q4k "" --spec 2 --margins 0.5,1 --mtp-q4k
run_sweep tree "" --spec 2 --margins 0.5,1 --spec-tree
run_sweep default ""
run_sweep serve2 "" --spec 2 --margins 0.5,1

cat /sys/class/drm/card1/device/mem_info_vram_used >"$OUT/vram-after.txt" 2>&1 || true
python3 "$REPO/tools/acceptance-summary.py" "$OUT" >"$OUT/summary.txt" 2>&1 || true
cat "$OUT/summary.txt"
echo "=== acceptance-sweep done: $OUT ==="