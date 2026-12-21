#!/bin/sh
# arex2-baseline.sh — llama.cpp baseline for AREX-2 (qwen35 dense 27B) on the XTX.
# Measures: plain decode ceiling, then MTP draft acceptance/speed with the two sidecars.
# Runs inside a tools/card-cycle.sh cycle (the card is free when this starts).
set -u
LLAMA=$HOME/llama.cpp-rdna3/build/bin
MODEL=$HOME/ai-models/arex2/BAAI_AREX-2-IQ4_XS.gguf
DRAFT=$HOME/ai-models/arex2/mtp-BAAI_AREX-2-teacher-Q4_0.gguf
DRAFT_PI=$HOME/ai-models/arex2/mtp-BAAI_AREX-2-pi-3epoch-shared-Q4_0.gguf
WORKLOADS=$HOME/ai-models/MAD-Engine/bench/workloads
PORT=18091
CTX=${CTX:-8192}

report() { # $1 label, $2 json body
    python3 -c '
import json,sys
label=sys.argv[1]; d=json.loads(sys.argv[2])
t=d.get("timings",{})
print(f"{label:16s} predict={t.get(\"predicted_per_second\",0):7.1f} tok/s  prompt={t.get(\"prompt_per_second\",0):8.1f} tok/s  draft={t.get(\"draft_n\",\"-\")} accepted={t.get(\"draft_n_accepted\",\"-\")}", flush=True)
' "$1" "$2" 2>/dev/null || echo "$1 PARSE_FAIL"
}

run_server() { # $1 label, rest: extra llama-server args
    label=$1; shift
    echo "=== $label: starting server ($*) ==="
    "$LLAMA/llama-server" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
        -ngl 99 -c "$CTX" -fa on --jinja -np 1 --no-cache-idle-slots "$@" >"server-$label.log" 2>&1 &
    pid=$!
    # readiness = a real completion returns JSON with timings (the model can take minutes to load)
    i=0
    while true; do
        resp=$(curl -s "http://127.0.0.1:$PORT/v1/completions" \
            -d '{"prompt":"hi","max_tokens":8,"temperature":0}' 2>/dev/null)
        echo "$resp" | python3 -c 'import json,sys; json.load(sys.stdin)["timings"]' >/dev/null 2>&1 && break
        sleep 3; i=$((i+1))
        if [ $i -gt 150 ]; then echo "$label: server failed to become ready"; tail -5 "server-$label.log"; kill $pid 2>/dev/null; return 1; fi
    done
    for wf in copy reason; do
        prompt=$(python3 -c "import json,sys; print(json.dumps(open(sys.argv[1]).read()))" "$WORKLOADS/$wf.txt")
        for seed in 1 2 3; do
            resp=$(curl -s "http://127.0.0.1:$PORT/v1/completions" \
                -d "{\"prompt\":$prompt,\"max_tokens\":256,\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"seed\":$seed,\"cache_prompt\":false}")
            report "$label/$wf s$seed" "$resp"
        done
    done
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    sleep 5
}

run_server plain
run_server draft-teacher -md "$DRAFT" --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0
echo "=== arex2-baseline done ==="