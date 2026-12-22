#!/bin/sh
# AR4 post-fix gate battery (handoff #3 step 1): KL gates + the long-prompt repro that used to
# hang 5/5, now with the PF_FLUSH_K=512 default fix in. One card cycle.
set -u
REPO=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO" || exit 1
export MAD_ENGINE_AREX2=$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf
[ -f "$MAD_ENGINE_AREX2" ] || { echo "missing model"; exit 1; }

echo "=== 1. KL gates: arex2_prefill (flush must not change math) ==="
cargo test -p engine --release --test arex2_prefill -- --ignored --nocapture 2>&1 | tail -12
echo "rc=$?"

echo "=== 2. repro, hanging shape (PF_CTX=131072 chunk 2048, 64-token tail chunk) ==="
PF_CTX=131072 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 KV_Q8=1 \
    timeout 300 cargo test -p engine --release --test arex2_long_repro -- --ignored --nocapture 2>&1 | tail -8
echo "rc=$?"

echo "=== 3. control: same shape with PF_FLUSH_K=0 (expected to HANG; timeout 240 kills it) ==="
PF_FLUSH_K=0 PF_CTX=131072 PF_CHUNK=2048 PF_PROMPT=2112 PF_LAYERS=32 KV_Q8=1 \
    timeout 240 cargo test -p engine --release --test arex2_long_repro -- --ignored --nocapture 2>&1 | tail -5
echo "rc=$? (124 = hung as expected)"

echo "=== 4. whole-file prompt, default flush (the real AR4 shape) ==="
PF_CTX=131072 KV_Q8=1 timeout 900 \
    cargo test -p engine --release --test arex2_long_repro -- --ignored --nocapture 2>&1 | tail -8
echo "rc=$?"

echo "=== done ==="