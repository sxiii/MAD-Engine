#!/usr/bin/env python3
"""Summarize an acceptance-sweep directory: one table row per (configuration, prompt).

Reads every *.jsonl under the directory (each carries a bench-endpoint env line and
one row per request), computes the PROTOCOL.md statistics — min / p10 / median / p90 /
max over the seeds for decode tok/s — and the acceptance columns: per-row
draft_n_accepted / draft_n and the pooled totals. Usage:

    python3 tools/acceptance-summary.py bench/results/acceptance-<stamp>

The `serve` / `serve2` pair (the same configuration first and last) is the drift check:
a median gap beyond ~1 tok/s on any prompt means the run order moved the numbers.
"""

import json
import sys
from pathlib import Path


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    directory = Path(sys.argv[1])
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        print(f"no jsonl under {directory}")
        return 1
    print(f"directory: {directory}")
    commit = directory / "commit.txt"
    if commit.exists():
        print(f"commit: {commit.read_text().strip()}")
    clocks = directory / "clocks.txt"
    if clocks.exists():
        print(f"clocks: {clocks.read_text().strip()}")
    print()
    header = (
        f"{'config':10s} {'prompt':8s} {'n':>2s} "
        f"{'tok/s min':>9s} {'p10':>7s} {'med':>7s} {'p90':>7s} {'max':>7s} "
        f"{'acc row-med':>11s} {'acc pooled':>10s} {'draft_n':>8s} {'accepted':>8s} "
        f"{'prompt tok/s':>12s} {'ttft med':>9s}"
    )
    print(header)
    print("-" * len(header))
    configs = {}
    for path in files:
        label = path.stem
        rows = []
        for line in path.read_text().splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("type") == "row":
                rows.append(entry)
        if not rows:
            print(f"{label:10s} (no rows)")
            continue
        configs[label] = rows
        prompts = []
        for row in rows:
            if row["prompt"] not in prompts:
                prompts.append(row["prompt"])
        for prompt in prompts:
            sub = [r for r in rows if r["prompt"] == prompt]
            tok = sorted(r["tok_s"] for r in sub)
            acc = sorted(
                r["draft_n_accepted"] / r["draft_n"]
                for r in sub
                if r.get("draft_n")
            )
            drafted = sum(r.get("draft_n", 0) for r in sub)
            accepted = sum(r.get("draft_n_accepted", 0) for r in sub)
            prompt_tps = sorted(r.get("prompt_tps", float("nan")) for r in sub)
            ttft = sorted(r.get("ttft_ms", float("nan")) for r in sub)
            print(
                f"{label:10s} {prompt:8s} {len(sub):2d} "
                f"{quantile(tok, 0.0):9.1f} {quantile(tok, 0.1):7.1f} {quantile(tok, 0.5):7.1f} "
                f"{quantile(tok, 0.9):7.1f} {quantile(tok, 1.0):7.1f} "
                f"{quantile(acc, 0.5) * 100 if acc else float('nan'):10.1f}% "
                f"{(accepted / drafted * 100) if drafted else float('nan'):9.1f}% "
                f"{drafted:8d} {accepted:8d} "
                f"{quantile(prompt_tps, 0.5):12.1f} {quantile(ttft, 0.5):9.1f}"
            )
    # drift check: the repeated configuration
    if "serve" in configs and "serve2" in configs:
        print()
        print("drift check (serve vs serve2, median tok/s per prompt):")
        for prompt in ("copy", "long", "reason"):
            a = [r["tok_s"] for r in configs["serve"] if r["prompt"] == prompt]
            b = [r["tok_s"] for r in configs["serve2"] if r["prompt"] == prompt]
            if a and b:
                ma = quantile(sorted(a), 0.5)
                mb = quantile(sorted(b), 0.5)
                print(f"  {prompt:8s} {ma:7.1f} vs {mb:7.1f}  ({mb - ma:+.1f} tok/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())