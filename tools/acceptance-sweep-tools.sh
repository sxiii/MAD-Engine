#!/bin/sh
# acceptance-sweep-tools.sh — the acceptance-sweep gap fill: the drafter flags that are
# no-ops on copy/long/reason, measured where they can fire.
#
# Why a second sweep: the 2026-12-22 14:02 sweep (acceptance-20261222-140252) showed
#   * --spec-adaptive changed nothing on copy/long/reason (identical per-seed accept
#     counts): machine/adaptive.rs only enables with tool region markers (Controller::new
#     needs tracks_tools), and those workloads carry no tools;
#   * CRIMSON_DRAFT_BRIDGE=1 and --no-suffix were byte-identical to serve: the bridge
#     extends *suffix* proposals (round.rs bridge_cap), and the suffix never fired on
#     prose/code workloads with no repeated K-token spans.
# The tool-call replays (bench/workloads/qwen-*.json) carry tools and repeated spans, so
# adaptive capping, the suffix and the bridge all have something to act on there.
# multilingual (269 tok, rare-token quoting) rides along as the acceptance canary.
#
# One card cycle, one fresh server per configuration, PROTOCOL.md request shape:
# bench-endpoint qwen-toolcall,qwen-patch,qwen-memory,multilingual, seeds 1-5, 512
# tokens, temp 1.0, cold prompts, the novel.txt warm-up. `serve` runs first and last.
# Configurations:
#   serve        --spec 2 --margins 0.5,1 (the serving configuration)
#   default      no spec flags: automatic XTX selection (depth up to 3, margins 0.5,1,2)
#   adapt2       serve + --spec-adaptive (the flag where it can engage at all)
#   dflt3adapt   --spec 3 --margins 0.5,1,2 --spec-adaptive (auto depth pinned + the cap;
#                an explicit --spec* disables automatic XTX selection, so depth 3 is
#                restated by hand — the same shape a user gets with both flags)
#   bridge       serve + CRIMSON_DRAFT_BRIDGE=1
#   serve2       drift check (serve repeated last)
# Results land under bench/results/acceptance-tools-<stamp>/; summarize with
# tools/acceptance-summary.py DIR. Run inside a tools/card-cycle.sh cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
ENGINE=$REPO/target/release/mad-engine-server
BENCH=$REPO/target/release/bench-endpoint
MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
PORT=${PORT:-18093}
CTX=${CTX:-131072}
PROMPTS=${PROMPTS:-qwen-toolcall,qwen-patch,qwen-memory,multilingual}
EXPECT=${EXPECT:-10534,12549,8405,269}
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$REPO/bench/results/acceptance-tools-$STAMP}
mkdir -p "$OUT" || exit 1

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
        --prompts "$PROMPTS" --expect-prompt-tokens "$EXPECT" \
        --seeds 5 --n 512 --out "$OUT/$label.jsonl" 2>"$OUT/$label.err" \
        || echo "$label: bench-endpoint failed (rc $?)"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 5
}

run_sweep serve "" --spec 2 --margins 0.5,1
run_sweep default ""
run_sweep adapt2 "" --spec 2 --margins 0.5,1 --spec-adaptive
run_sweep dflt3adapt "" --spec 3 --margins 0.5,1,2 --spec-adaptive
run_sweep bridge "CRIMSON_DRAFT_BRIDGE=1" --spec 2 --margins 0.5,1
run_sweep serve2 "" --spec 2 --margins 0.5,1

cat /sys/class/drm/card1/device/mem_info_vram_used >"$OUT/vram-after.txt" 2>&1 || true
python3 "$REPO/tools/acceptance-summary.py" "$OUT" >"$OUT/summary.txt" 2>&1 || true
cat "$OUT/summary.txt"
echo "=== acceptance-sweep-tools done: $OUT ==="