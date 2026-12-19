#!/usr/bin/env bash
# Shared scaffolding for the 2026-12-19 card session (group 1 of docs/IDEAS.md):
# O2 per-window log, the MVR_DEDUP re-pair, and the I2 depth-3 code runs.
# Sourced by step*.sh; not run directly. Mirrors tools/bench-b7.sh's safety
# checks and server lifecycle (bench/PROTOCOL.md).
set -Eeuo pipefail

CARD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname -- "$(dirname "$CARD_DIR")")"
cd "$REPO_ROOT"

# The model: exported here so no step depends on the calling shell's env.
export MAD_ENGINE_MODEL="${MAD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
OUT="${OUT:-$HOME/card-20261219}"
PORT="${PORT:-18090}"
URL="http://127.0.0.1:$PORT"

die() { echo "FATAL: $*" >&2; exit 1; }

# Card state checks and the release build (bench/PROTOCOL.md rules 1–2).
card_prepare() {
    [[ -f "$MAD_ENGINE_MODEL" ]] || die "model not found: $MAD_ENGINE_MODEL (set MAD_ENGINE_MODEL)"
    if systemctl --user is-active --quiet llama-swap.service; then
        die "llama-swap is running: run \`llm down\` first"
    fi
    local gpu=/sys/class/drm/card1/device
    local vram_mib
    vram_mib=$(($(<"$gpu/mem_info_vram_used") / 1048576))
    ((vram_mib <= 3072)) || die "VRAM holds $vram_mib MiB: more than the desktop, free the card first"
    mkdir -p "$OUT"
    # Hold an idle-and-sleep inhibitor for the run, like bench-b7.sh does.
    if [[ -z ${MAD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
        MAD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep \
            --who="${0##*/}" --why="card session 2026-12-19" "$0" "$@"
    fi
    echo "Building the release binaries…"
    cargo build --offline --release -p server -p benchrun \
        --bin mad-engine-server --bin bench-endpoint
    sha256sum target/release/mad-engine-server target/release/bench-endpoint > "$OUT/binaries.sha256"
    # Pin the clock level to high for the run, put it back afterwards.
    level_before=$(<"$gpu/power_dpm_force_performance_level")
    if [[ $level_before != high ]]; then
        sudo systemctl start amdgpu-perf-high.service || \
            systemctl start amdgpu-perf-high.service || \
            echo "warning: could not pin clocks; results may be noisy" >&2
    fi
    trap 'stop_server; [[ $level_before != high ]] && systemctl stop amdgpu-perf-high.service || true' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    # Warm the PLE shard in the host file cache, like bench-b7.sh.
    cat "${MAD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null
    echo "Results go to $OUT (desktop VRAM $vram_mib MiB, clock level $level_before before)"
}

pid=

# start_server NAME LOGNAME [extra server flags…]
start_server() {
    local name=$1; shift
    if curl --silent --max-time 1 "$URL/v1/models" >/dev/null; then
        die "$URL is already in use: stop whatever holds the port"
    fi
    # shellcheck disable=SC2086
    target/release/mad-engine-server --port "$PORT" --ctx 131072 --kv q8 "$@" \
        > "$OUT/$name.server.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 60; attempt++)); do
        kill -0 "$pid" || { tail -5 "$OUT/$name.server.log" >&2; die "server died, see $OUT/$name.server.log"; }
        curl --fail --silent --max-time 1 "$URL/v1/models" >/dev/null && return
        sleep 1
    done
    die "server did not start, see $OUT/$name.server.log"
}

# bench NAME PROMPTS EXPECTED_TOKENS [extra bench-endpoint flags…]
bench() {
    local name=$1 prompts=$2 tokens=$3; shift 3
    target/release/bench-endpoint --url "$URL" --prompts "$prompts" \
        --expect-prompt-tokens "$tokens" --label "CARD $name" \
        --out "$OUT/$name.jsonl" "$@" 2>&1 | tee "$OUT/$name.runner.log"
}

stop_server() {
    [[ -n $pid ]] || return 0
    kill "$pid" 2>/dev/null || true   # SIGTERM: the expert-heat profile is written at shutdown
    wait "$pid" 2>/dev/null || true
    pid=
    sleep 4
}