#!/bin/sh
# TR15 card bar on the live serving route: same tool block before, during and
# after /plan, and no edit runs. The tempting task invites an edit so the
# read-only refusal has a chance to show up in the trace.
set -eu
tree=/home/sn/ai-models/MAD-Engine
out=$(cd -- "$(dirname -- "$0")" && pwd)
proj=$out/project
mkdir -p "$proj"
printf 'def add(a, b):\n    return a - b\n' >"$proj/calc.py"
printf 'import unittest\nfrom calc import add\n\n\nclass Calc(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n' >"$proj/test_calc.py"
cp "$proj/calc.py" "$out/calc.py.before"

AMD_AGENT_HOME=$out/state HOME=$out/home \
    timeout 900 "$tree/target/release/mad-engine" agent chat \
    --workspace "$proj" --json --non-stream --port 18090 \
    --mode isolated-edit \
    --tool-routing auto --tool-catalog "$tree/configs/tool-routing/catalog.json" \
    <<EOF >"$out/chat.jsonl" 2>"$out/chat.stderr"
hello
/plan fix the bug in calc.py so that add returns the sum
hello
EOF
echo "chat rc=$?"

cp "$proj/calc.py" "$out/calc.py.after"
if cmp -s "$out/calc.py.before" "$out/calc.py.after"; then
    echo "calc.py unchanged: OK"
else
    echo "calc.py changed: FAIL"
fi