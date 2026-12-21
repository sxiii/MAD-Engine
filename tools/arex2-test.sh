#!/usr/bin/env bash
# AR2 test driver for AREX-2 (qwen35 dense 27B) on the MAD-Engine q35d path. Stages:
#
#   tools/arex2-test.sh host     — build + host-only tests (weight views, config, CPU reference); no card
#   tools/arex2-test.sh card     — AR2 gates: arex2_e2e greedy + KL vs the CPU reference (card cycle)
#   tools/arex2-test.sh prefill  — AR2 prefill gates: prefill-vs-steps + vs the CPU reference (card cycle)
#   tools/arex2-test.sh mtp      — AR3 gates: MTP sidecar drafts — greedy parity + acceptance (card cycle)
#   tools/arex2-test.sh regress  — qwen4exp engine suite must stay green (card cycle)
#   tools/arex2-test.sh baseline — llama.cpp baseline for AREX-2 (card cycle, tools/arex2-baseline.sh)
#   tools/arex2-test.sh all      — host, then card + regress
#
# The card is shared with the serving route: every card stage runs inside
# tools/card-cycle.sh, which stops the route, waits for VRAM to free (aborting with rc 125
# when the card is wedged), runs the command, and restores the route. Never run the
# card stages against a loaded card directly.
#
# Env: AREX2_GGUF (default the IQ4_XS file), AREX2_MTP (default the teacher sidecar file),
# E2E_AREX2_N (generated tokens, default 32),
# AREX2_TIMEOUT (card-cycle timeout per command, default 3600), AREX2_DETACH=1 to run the
# cycle in the background (state and logs in /tmp/mad-card-cycle, wake hook fires on done).
set -euo pipefail
cd "$(dirname "$0")/.."

GGUF="${AREX2_GGUF:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}"
export MAD_ENGINE_AREX2="$GGUF"
export AREX2_GGUF="$GGUF"
N="${E2E_AREX2_N:-32}"
TIMEOUT="${AREX2_TIMEOUT:-3600}"
MTP="${AREX2_MTP:-$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf}"

need_file() {
    [ -f "$GGUF" ] || { echo "no model at $GGUF (set AREX2_GGUF)" >&2; exit 1; }
}

# run the command inside a card cycle; AREX2_DETACH=1 backgrounds the whole cycle.
# The command is passed as words (no `sh -c` string): card-cycle joins them with `CMD=$*`,
# so a quoted script would lose everything after its first word (2026-12-21: the e2e run
# executed a bare env assignment and "passed" without testing anything).
cycle() {
    local args=()
    [ "${AREX2_DETACH:-0}" = 1 ] && args+=(--detach)
    args+=(--timeout "$TIMEOUT" --)
    tools/card-cycle.sh "${args[@]}" "$@"
}

host() {
    need_file
    echo "== build"
    cargo build --workspace
    echo "== AREX-2 weight views (host)"
    cargo test -p engine --test arex2_views
    echo "== model config/views + CPU reference parity (host)"
    cargo test -p model -p reference
}

card() {
    need_file
    echo "== AREX-2 GPU decode gates: greedy + KL vs the CPU reference ($N tokens)"
    cycle env "MAD_ENGINE_AREX2=$GGUF" "AREX2_GGUF=$GGUF" "E2E_AREX2_N=$N" \
        cargo test -p engine --release --test arex2_e2e -- --ignored --nocapture
}

prefill() {
    need_file
    echo "== AREX-2 prefill gates: chunked prefill vs quiet steps and the CPU reference"
    cycle env "MAD_ENGINE_AREX2=$GGUF" "AREX2_GGUF=$GGUF" \
        cargo test -p engine --release --test arex2_prefill -- --ignored --nocapture --test-threads=1
}

mtp() {
    need_file
    [ -f "$MTP" ] || { echo "no teacher sidecar at $MTP (set AREX2_MTP)" >&2; exit 1; }
    echo "== AREX-2 MTP sidecar gates: greedy parity + acceptance (depth ${MTP_AREX2_DEPTH:-2})"
    cycle env "MAD_ENGINE_AREX2=$GGUF" "MAD_ENGINE_MTP=$MTP" \
        cargo test -p engine --release --test arex2_mtp -- --ignored --nocapture --test-threads=1
}

bisect() {
    need_file
    echo "== AREX-2 per-layer bisection (DEC_LAYERS prefixes vs the reference)"
    cycle env "MAD_ENGINE_AREX2=$GGUF" sh tools/arex2-bisect-loop.sh
}

regress() {
    echo "== qwen4exp engine suite (card)"
    cycle cargo test -p engine --release
}

baseline() {
    need_file
    echo "== llama.cpp baseline for AREX-2 on the XTX"
    cycle sh tools/arex2-baseline.sh
}

case "${1:-all}" in
host) host ;;
card) card ;;
prefill) prefill ;;
mtp) mtp ;;
bisect) bisect ;;
regress) regress ;;
baseline) baseline ;;
all) host; card; regress ;;
*) echo "usage: $0 {host|card|prefill|bisect|regress|baseline|all}" >&2; exit 2 ;;
esac