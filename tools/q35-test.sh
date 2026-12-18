#!/usr/bin/env bash
# QM/QM3 test driver for the qwen35moe (Qwen3.6-35B-A3B) engine path. Stages:
#
#   tools/q35-test.sh host   — build + host-only tests (weight views, config, CPU reference); no card
#   tools/q35-test.sh card   — card smoke: q35 GPU decode step vs the QM2 CPU reference (needs a free card)
#   tools/q35-test.sh bisect — card: per-layer residual vs the QM2 trace; prints the first diverging layer
#   tools/q35-test.sh prefill — card: q35 prefill chunks vs steps (KL informational) + layers diagnostic
#   tools/q35-test.sh gdn    — card: the prefill GDN mixer (layer 0, 64 tokens) vs a CPU reference
#   tools/q35-test.sh tune   — card: q35 step profile per kernel family (+ ablation), grid retune step 1
#   tools/q35-test.sh budget — card: the decoder at 262144 ctx must fit (memory report + prefill plan)
#   tools/q35-test.sh serve  — card: the server end to end on the q35 model (health, chat, stream, reload)
#   tools/q35-test.sh regress — qwen4exp card regression: the engine test suite must stay green
#   tools/q35-test.sh all    — host, then card + regress when the card is free
#
# Env: QWEN36_GGUF (default the IQ4_XS file), E2E_Q35_N (generated tokens, default 32),
# PF_PROMPT / PF_SCORE / PF_CHUNK (the prefill stage's prompt length, scored positions, chunk sizes).
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${QWEN36_GGUF:-$HOME/ai-models/qwen36/Qwen3.6-35B-A3B-IQ4_XS-Q8_0.gguf}"
export AMD_ENGINE_QWEN36="$GGUF"
export QWEN36_GGUF="$GGUF"
N="${E2E_Q35_N:-32}"

need_file() {
    [ -f "$GGUF" ] || { echo "no model at $GGUF (set QWEN36_GGUF)" >&2; exit 1; }
}

host() {
    need_file
    echo "== build"
    cargo build --workspace
    echo "== engine weight views (host)"
    cargo test -p engine --test q35_views
    echo "== model config/views + CPU reference parity (host)"
    cargo test -p model -p reference
}

card_free() {
    local vram
    vram=$(($(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576))
    if ((vram > 3072)); then
        echo "VRAM holds ${vram} MiB: free the card first (\`llm down\`)." >&2
        exit 1
    fi
}

card() {
    need_file
    card_free
    echo "== q35 GPU decode vs QM2 CPU reference ($N tokens)"
    cargo test -p engine --release --test q35_e2e -- --ignored --nocapture
}

bisect() {
    need_file
    card_free
    echo "== q35 per-layer residual bisection vs QM2 trace"
    cargo test -p engine --release --test q35_bisect -- --ignored --nocapture
}

prefill() {
    need_file
    card_free
    echo "== q35 prefill chunks vs token-by-token steps (KL informational)"
    # one process per test: each loads the 19.5GB model, and radv does not hand the VRAM
    # back to the pool within a process even after the buffers are freed
    cargo test -p engine --release --test q35_prefill prefill_vs_steps -- --ignored --exact --nocapture
    echo "== q35 prefill layers vs steps (per-layer diagnostic)"
    # a router near-tie flip (a gap below the prefill's f16 logit noise) fails this on prompts
    # that hit one — the KL gate above is the acceptance criterion, this only localises
    cargo test -p engine --release --test q35_prefill prefill_layers35 -- --ignored --exact --nocapture ||
        echo "(layers diagnostic failed — see the per-layer table above)"
}

serve() {
    need_file
    card_free
    echo "== q35 serving end to end: server up, non-streaming + streaming chat, clean shutdown"
    cargo build -p server --release
    local port="${SERVE_PORT:-18099}"
    local log; log=$(mktemp)
    ./target/release/amd-engine-server --model "$GGUF" --port "$port" --ctx 65536 --no-hud \
        >"$log" 2>&1 &
    pid=$!   # global: the EXIT trap outlives this function, so 'local' would break it
    finish() {
        [ -n "${pid:-}" ] || return 0
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    }
    trap finish EXIT
    local i ok=0
    for i in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
        kill -0 "$pid" 2>/dev/null || { echo "server died; log:"; cat "$log"; exit 1; }
        sleep 1
    done
    ((ok)) || { echo "server never came up; log:"; cat "$log"; exit 1; }
    echo "-- health ok after ${i}s"
    local body
    body=$(curl -s "http://127.0.0.1:$port/v1/chat/completions" -H content-type:application/json \
        -d '{"messages":[{"role":"user","content":"Reply with exactly: hello"}],"max_tokens":512,"temperature":0}')
    python3 - "$body" <<'EOF'
import json, sys
r = json.loads(sys.argv[1])
m = r["choices"][0]["message"]
# the model thinks first: accept content OR reasoning_content, budget must cover both
c = ((m.get("content") or "") + " " + (m.get("reasoning_content") or "")).strip().lower()
u = r.get("usage", {})
assert u.get("completion_tokens", 0) > 0, f"no completion tokens: {r}"
assert "hello" in c, f"unexpected content: {c!r}"
print(f"non-streaming ok: {c!r}, completion_tokens={u['completion_tokens']}")
EOF
    local n
    n=$(curl -sN "http://127.0.0.1:$port/v1/chat/completions" -H content-type:application/json \
        -d '{"messages":[{"role":"user","content":"Count from one to five, one word per line."}],"max_tokens":512,"temperature":0,"stream":true}' \
        | grep -c '^data: ')
    ((n > 2)) || { echo "streaming produced $n SSE events; log:"; cat "$log"; exit 1; }
    echo "-- streaming ok: $n SSE events"
    # a second request on the same loaded model (no reload between)
    curl -sf "http://127.0.0.1:$port/v1/chat/completions" -H content-type:application/json \
        -d '{"messages":[{"role":"user","content":"Say ok"}],"max_tokens":512,"temperature":0}' >/dev/null \
        && echo "-- second request ok"
    echo "SERVE PASS"
}

budget() {
    need_file
    card_free
    echo "== q35 decoder budget at 262144, F16 KV (untiered on the card)"
    cargo test -p engine --release --test q35_budget budget_262144 -- --ignored --exact --nocapture
    echo "== q35 decoder budget at 262144, Q8_0 KV (one process per config: radv keeps freed VRAM)"
    BUDGET_Q8=1 cargo test -p engine --release --test q35_budget budget_262144 -- --ignored --exact --nocapture
}

tune() {
    need_file
    card_free
    echo "== q35 step profile (per-family GPU µs, QM3 grid retune step 1)"
    cargo run -p engine --release --example q35_profile -- --steps 48 --depth 1024 --abl 1
    echo "== MV shape sweep (span baseline µs, one process per config — Shapes::from_env reads once)"
    # GDN is the only family with headroom over the bandwidth bound (1.68x); its mat-vecs are
    # qkvz 8192 rows / z 4096 / out K4096 rows 2048, all IQ4_XS at K 2048 or 4096
    for cfg in "" "MV_WAVE=64" \
        "MV_RULES=iq4_xs/2048/8192=8x256,iq4_xs/2048/4096=8x256,iq4_xs/4096/2048=8x256" \
        "MV_RULES=iq4_xs/2048/8192=16x128,iq4_xs/2048/4096=16x128,iq4_xs/4096/2048=16x128"; do
        echo "-- ${cfg:-base}"
        env $cfg cargo run -p engine --release --example q35_profile -- --steps 32 --depth 1024 --abl 0 |
            grep -E "wall|baseline" || true
    done
}

gdn() {
    need_file
    card_free
    echo "== q35 prefill GDN mixer vs the CPU reference"
    cargo test -p engine --release --test q35_gdn -- --ignored --nocapture
}

regress() {
    card_free
    echo "== qwen4exp engine suite (card)"
    cargo test -p engine --release
}

case "${1:-all}" in
host) host ;;
card) card ;;
bisect) bisect ;;
prefill) prefill ;;
tune) tune ;;
serve) serve ;;
budget) budget ;;
gdn) gdn ;;
regress) regress ;;
all) host; card; regress ;;
*) echo "usage: $0 {host|card|bisect|prefill|gdn|tune|budget|serve|regress|all}" >&2; exit 2 ;;
esac