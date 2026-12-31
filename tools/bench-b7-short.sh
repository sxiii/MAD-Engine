#!/usr/bin/env bash
# Short screening version of bench-b7.sh for GPU tuning sweeps.
#
# Same server config as B7 "serve" (131072 ctx, Q8_0 K/V, --spec 2,
# --margins 0.5,1), same seeds/tokens inside bench-endpoint, but only
# copy,long,reason,long80k. Dropped vs full B7: long128k, qwen-*,
# two-turn mode, and the spec0/spec1/spec2/spec3 configs.
# Estimated ~110 s per run (vs 398 s for the serve phase alone, which
# aborted at two-turn before spec0-3 even started).
#
# Install: cp bench-b7-short.sh ~/ai-models/MAD-Engine/tools/ && chmod +x
# Run:     B7_KEEP_LEVEL=1 ~/ai-models/MAD-Engine/tools/bench-b7-short.sh
#          (KEEP_LEVEL keeps the LACT manual profile being tested;
#           without it the level is pinned to high like in bench-b7.sh)
set -euo pipefail
if [[ -z ${MAD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    MAD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU benchmark" "$0" "$@"
fi
cd "$(dirname "$0")/.."
if [[ ! -f tools/bench-b7.sh ]]; then
    echo "error: $(pwd) does not look like the MAD-Engine repo root (no tools/bench-b7.sh)." >&2
    echo "This script must live in ~/ai-models/MAD-Engine/tools/bench-b7-short.sh" >&2
    exit 1
fi

gpu=/sys/class/drm/card1/device
vram_mib=$(($(<"$gpu/mem_info_vram_used") / 1048576))
if systemctl --user is-active --quiet llama-swap.service; then
    echo "llama-swap is running: \`llm down\` first." >&2
    exit 1
fi
if ((vram_mib > 3072)); then
    echo "VRAM holds $vram_mib MiB: more than the desktop. Free the card first." >&2
    exit 1
fi
level_before=$(<"$gpu/power_dpm_force_performance_level")
if [[ -z ${B7_KEEP_LEVEL:-} && $level_before != high ]]; then
    systemctl start amdgpu-perf-high.service
fi
restore_level() {
    if [[ -z ${B7_KEEP_LEVEL:-} && $level_before != high ]]; then
        systemctl stop amdgpu-perf-high.service || true
    fi
}

export MAD_ENGINE_MODEL=${MAD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
unset PF_MAX_TOK PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV
unset PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
out=bench/results/B7-short-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
echo "Writing results to $out (desktop VRAM $vram_mib MiB, level $level_before before)"
echo "extra server flags: ${B7_SERVER_ARGS:-none}" | tee "$out/server-args.txt"
start=$(date +%s)

cargo build --offline --release -p server -p benchrun --bin mad-engine-server --bin bench-endpoint
target=${CARGO_TARGET_DIR:-target}
server=$target/release/mad-engine-server
runner=$target/release/bench-endpoint
sha256sum "$server" "$runner" > "$out/binaries.sha256"
echo "Warming the PLE shard in the host file cache"
cat "${MAD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null

declare -A tokens=([reason]=407 [copy]=1307 [long]=19505 [long80k]=65291)
counts() {
    local p list=()
    IFS=, read -ra ps <<<"$1"
    for p in "${ps[@]}"; do list+=("${tokens[$p]}"); done
    (IFS=,; echo "${list[*]}")
}

port=${B7_PORT:-18090}
url=http://127.0.0.1:$port
pid=
stop_server() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap 'stop_server; restore_level' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_server() {
    local name=$1
    shift
    if curl --silent --max-time 1 "$url/v1/models" >/dev/null; then
        echo "$url is already in use" >&2
        return 1
    fi
    # shellcheck disable=SC2086  # B7_SERVER_ARGS: extra flags for every server, split on spaces
    "$server" --port "$port" --ctx 131072 --kv q8 ${B7_SERVER_ARGS:-} "$@" > "$out/$name.server.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 "$pid"
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            return
        fi
        sleep 1
    done
    echo "Server did not start. See $out/$name.server.log" >&2
    return 1
}

bench() {
    local name=$1 prompts=$2
    shift 2
    "$runner" --url "$url" --prompts "$prompts" --expect-prompt-tokens "$(counts "$prompts")" \
        --label "B7-short $name" --out "$out/$name.jsonl" "$@" 2>&1 | tee "$out/$name.runner.log"
}

start_server serve --spec 2 --margins 0.5,1 --round-log "$out/serve.rounds.jsonl"
bench serve copy,long,reason,long80k
stop_server

echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"
