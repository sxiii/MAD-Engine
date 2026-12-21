#!/bin/sh
# arex2-mtp-groundtruth.sh — llama.cpp draft-mtp on the engine's own parity prompts, with the
# completion text captured (the first run's inline report() PARSE_FAILed and lost the texts).
# Greedy (temperature 0), depth 2, same prompts as mtp_draft_parity, so the acceptances and the
# greedy streams are directly comparable with the engine's.
# Run inside a tools/card-cycle.sh cycle (the card is free when this starts).
set -u
LLAMA=$HOME/llama.cpp-rdna3/build/bin
MODEL=$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf
DRAFT=$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf
PORT=18091
CTX=${CTX:-8192}
N=${N:-32}
OUT=${OUT:-/tmp/gt-resp}
GTLOG=${GTLOG:-/tmp/gt-resp/llama-server.log}

mkdir -p "$OUT"
echo "=== starting llama-server with the teacher MTP sidecar ==="
"$LLAMA/llama-server" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
    -ngl 99 -c "$CTX" -fa on --jinja -np 1 --no-cache-idle-slots \
    -md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 \
    >"$GTLOG" 2>&1 &
pid=$!
i=0
while true; do
    curl -s "http://127.0.0.1:$PORT/v1/completions" \
        -d '{"prompt":"hi","max_tokens":8,"temperature":0}' >"$OUT/ready.json" 2>/dev/null
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))["timings"]' "$OUT/ready.json" >/dev/null 2>&1 && break
    sleep 3; i=$((i+1))
    if [ $i -gt 150 ]; then echo "server failed to become ready"; tail -5 "$GTLOG"; kill $pid 2>/dev/null; exit 1; fi
done

n=0
for prompt in "The capital of France is" "List three prime numbers:" "Столица России —"; do
    n=$((n+1))
    python3 -c "import json,sys; open(sys.argv[2],'w').write(json.dumps({'prompt':sys.argv[1],'max_tokens':int(sys.argv[3]),'temperature':0,'cache_prompt':False}))" "$prompt" "$OUT/body$n.json" "$N"
    curl -s "http://127.0.0.1:$PORT/v1/completions" -d @"$OUT/body$n.json" >"$OUT/resp$n.json" 2>/dev/null
    python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
t=d.get("timings",{})
txt=(d.get("choices") or [{}])[0].get("text","")
print(f"prompt {sys.argv[2]}: predict={t.get(\"predicted_per_second\",0):.1f} tok/s draft={t.get(\"draft_n\",\"-\")} accepted={t.get(\"draft_n_accepted\",\"-\")}", flush=True)
print(f"  text: {txt!r}", flush=True)
' "$OUT/resp$n.json" "$n" || echo "resp$n PARSE_FAIL (raw: $(head -c 200 "$OUT/resp$n.json"))"
done

kill $pid 2>/dev/null; wait $pid 2>/dev/null
sleep 5
echo "=== arex2-mtp-groundtruth done ==="