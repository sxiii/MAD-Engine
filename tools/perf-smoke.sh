#!/usr/bin/env bash
# Performance smoke before dangerous runs (bench/PROTOCOL.md, "Perf smoke before
# dangerous runs"): a quick bench-endpoint pass against the live serving route,
# recorded under bench/results/smoke-<stamp>/. It is the canary and the "before"
# snapshot for risky card work (QM5 devcoredump capture, sustained-load soak,
# bisect reruns); repeat it after the run and compare. The smoke measures the
# serving configuration, so the route must be up — it is not a replacement for
# the frozen-baseline protocol.
set -euo pipefail
cd "$(dirname "$0")/.."

url=${PERF_SMOKE_URL:-http://127.0.0.1:18090}
seeds=${PERF_SMOKE_SEEDS:-3}
stamp=$(date +%Y%m%d-%H%M)
dir="bench/results/smoke-$stamp"
mkdir -p "$dir"

if ! curl -sf --max-time 5 "$url/v1/models" >/dev/null; then
    echo "no server at $url: this smoke measures the serving route; start it first." >&2
    exit 1
fi

cargo build --offline --release -p benchrun --bin bench-endpoint

# The runner writes the JSONL itself (--out) and the summary to stderr.
./target/release/bench-endpoint --url "$url" --model mad-engine --seeds "$seeds" \
    --out "$dir/smoke.jsonl" 2> "$dir/smoke.err"

cat "$dir/smoke.err"
echo "smoke recorded under $dir/"