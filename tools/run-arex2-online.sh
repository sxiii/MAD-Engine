#!/bin/sh
# run-arex2-online.sh — the AREX-2 (BAAI dense 27B, arch `qwen35`) serving route with the TUI
# (the control-center screen, --hud) and the web dashboard + chat page (--web) up.
# Works from anywhere: the repo root is one level up from tools/.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$SCRIPT_DIR/.." || exit 1

MODEL=${MAD_ENGINE_AREX2:-$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf}
DRAFT=${AREX2_DRAFT:-$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf}
ENGINE=$REPO_ROOT/target/release/mad-engine-server

# ── Configuration ────────────────────────────────────────
PORT="${PORT:-18092}"          # the q35 route's port (the qwen4 route on 18090 stays separate)
WEB_PORT="${WEB_PORT:-$((PORT + 1))}"
CTX="${CTX:-131072}"           # 262144 does NOT fit with the sidecar: the q35 path refuses a KV ring,
                               # so the whole cache is untiered on the card and doubling ctx adds ~2.5 GiB
                               # (weights 15.2 + KV + sidecar + scratch vs the ~22.7 GiB device budget;
                               # 262144+sidecar died 0.3-0.8 GiB short, 131072 measured at 23329 MiB VRAM
                               # in the 2026-12-22 bench). Re-measure before raising this again.
KV="${KV:-q8}"                 # auto above ctx 65536; pinned for comparability
SPEC="${SPEC:-2}"              # depth-2 teacher MTP: 56-68 tok/s measured (bench 2026-12-22, ctx 131072)
MARGINS="${MARGINS:-0.5,1}"
PREFILL="${PREFILL:-f16}"      # the dense path's measured format

[ -x "$ENGINE" ] || { echo "missing $ENGINE; cargo build --release -p server" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "missing model $MODEL" >&2; exit 1; }
[ -f "$DRAFT" ] || { echo "missing MTP sidecar $DRAFT" >&2; exit 1; }

export MAD_ENGINE_MODEL=$MODEL

echo "================================================"
echo " MAD Engine / AREX-2 (qwen35 dense 27B)"
echo "================================================"
echo "Model:       $(basename "$MODEL")"
echo "MTP draft:   $(basename "$DRAFT") (teacher sidecar)"
echo "Backend:     Vulkan / Radeon RX 7900 XTX"
echo "Context:     $CTX   KV: $KV   Spec: $SPEC (margins $MARGINS)"
echo "API:         http://0.0.0.0:$PORT   (TUI: --hud below)"
echo "Web UI:      http://127.0.0.1:$WEB_PORT  (stats + chat)"
echo "================================================"
echo

exec "$ENGINE" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --ctx "$CTX" \
    --kv "$KV" \
    --spec "$SPEC" \
    --margins "$MARGINS" \
    --mtp-sidecar "$DRAFT" \
    --prefill "$PREFILL" \
    --hud \
    --web \
    --web-port "$WEB_PORT"