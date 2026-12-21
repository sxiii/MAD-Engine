#!/bin/sh
# run-qwen4-route-262k.sh — the user's serving route (autostart configuration of 2026-12-21)
# plus --hud so the control center draws in this terminal (tools/card-cycle.sh runs it inside
# the screen session `mad-engine`; reconnect with tools/attach-mad-server.sh).
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
export MAD_ENGINE_MODEL=$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
exec "$REPO_ROOT/target/release/mad-engine-server" \
    --host 0.0.0.0 \
    --port "${PORT:-18090}" \
    --ctx "${CTX:-262144}" \
    --kv "${KV:-q8}" \
    --spec "${SPEC:-2}" \
    --margins "${MARGINS:-0.5,1}" \
    --mmproj "$HOME/ai-models/qwen4/mmproj-BF16.gguf" \
    --hud \
    --web