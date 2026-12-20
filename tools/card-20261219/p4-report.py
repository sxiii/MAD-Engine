#!/usr/bin/env python3
"""P4 report: the chain (--spec 2) vs tree (--spec 2 --spec-tree) A/B.

Reads the bench-endpoint JSONL and the round logs a step17 run left in the
card output directory (default ~/card-20261219) and answers the three P4
questions:

  1. parity — the tree's tokens cannot move: every (prompt, seed)'s
     text_hash must match across the arms (bench-endpoint rows carry the
     hash; a mismatch means the tree moved a produced token, a hard fail).
  2. wall — per class, decode tok/s per arm (min / median / max over seeds)
     and the tree's delta; the 4-column window costs ~+17 % wall per round,
     the headroom says +3.5 % tokens pooled, so the classes will disagree.
  3. conversion — from the round logs: tree rounds, the conversion rate
     (rej1 != 0 on a tree round: draft 1 rejected, d1' taken) and the
     committed tokens per round, chain against tree, per prompt.

Usage: p4-report.py [OUT_DIR]
"""
import json
import os
import statistics
import sys

# prompt_n of the rendered workloads (bench/PROTOCOL.md, I2's table); the
# warm-up's novel.txt is unknown-length and reported as "other".
NAMES = {1307: "copy", 19505: "long", 407: "reason", 65291: "long80k",
         127998: "long128k", 12549: "qwen-patch"}
CLASSES = ["long", "patch", "short"]


def bench_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "seed" in r and not r.get("error"):
                rows.append(r)
    return rows


def arm_of(name):
    """p4-chain-long -> (chain, long); p4-smoke-tree -> (tree, smoke)."""
    stem = name[len("p4-"):-len(".jsonl")]
    if stem.startswith("smoke-"):
        return stem.split("-", 1)[1], "smoke"
    arm, cls = stem.rsplit("-", 1)
    return arm, cls


def pct(a, b):
    return 100.0 * (a - b) / b if b else 0.0


def parity(out, classes):
    print("== parity: same seed must produce the same tokens ==")
    failed = False
    for cls in classes:
        arms = {}
        for f in sorted(os.listdir(out)):
            if f.startswith("p4-") and f.endswith(".jsonl") and "rounds" not in f:
                arm, c = arm_of(f)
                if c == cls:
                    arms[arm] = {(r["prompt"], r["seed"]): r for r in bench_rows(f"{out}/{f}")}
        if len(arms) != 2:
            print(f"{cls}: skipped (found arms {sorted(arms)})")
            continue
        (na, a), (nb, b) = arms.items()
        keys = sorted(set(a) & set(b))
        bad = [k for k in keys if a[k]["text_hash"] != b[k]["text_hash"]]
        moved = [k for k in keys if a[k]["predicted_n"] != b[k]["predicted_n"]]
        status = "OK" if not bad else f"FAIL ({len(bad)} rows differ)"
        print(f"{cls}: {na} vs {nb}, {len(keys)} rows — {status}")
        for k in bad[:5]:
            print(f"  {k[0]} seed {k[1]}: {a[k]['predicted_n']} vs {b[k]['predicted_n']} tokens")
        failed = failed or bool(bad)
    if failed:
        print("PARITY FAILED — the tree moved produced tokens; do not ship, investigate.")
    return not failed


def wall(out):
    print("\n== wall: decode tok/s per class (min / median / max over seeds) ==")
    print(f"{'class':<8} {'prompt':<12} {'arm':<6} {'med':>7} {'min':>7} {'max':>7} "
          f"{'delta':>7} {'acc':>6} {'tokens':>7}")
    for cls in CLASSES:
        arms = {}
        for f in sorted(os.listdir(out)):
            if f.startswith("p4-") and f.endswith(".jsonl") and "rounds" not in f:
                arm, c = arm_of(f)
                if c == cls:
                    arms[arm] = bench_rows(f"{out}/{f}")
        if len(arms) != 2:
            continue
        prompts = sorted({r["prompt"] for rows in arms.values() for r in rows})
        for p in prompts:
            meds = {}
            for arm, rows in sorted(arms.items()):
                rs = [r for r in rows if r["prompt"] == p]
                ts = [r["tok_s"] for r in rs if r.get("tok_s")]
                if ts:
                    meds[arm] = statistics.median(ts)
            # the delta is always tree against chain
            chain = next((a for a in arms if "chain" in a), None)
            for arm, rows in sorted(arms.items()):
                rs = [r for r in rows if r["prompt"] == p]
                ts = [r["tok_s"] for r in rs if r.get("tok_s")]
                if not ts:
                    continue
                acc = sum(r["draft_n_accepted"] for r in rs) / max(sum(r["draft_n"] for r in rs), 1)
                tok = statistics.median(r["predicted_n"] for r in rs)
                d = pct(statistics.median(ts), meds[chain]) if chain in meds else 0.0
                print(f"{cls:<8} {p:<12} {arm:<6} {statistics.median(ts):>7.1f} {min(ts):>7.1f} "
                      f"{max(ts):>7.1f} {d:>+6.2f}% {acc:>6.1%} {tok:>7.0f}")


def rounds(out, arm, tag):
    """Per-prompt round stats from one arm's round log."""
    path = f"{out}/{arm}.rounds.jsonl"
    groups = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            g = groups.setdefault(r["prompt_n"], [0, 0, 0, 0])  # rounds, tokens, tree, conv
            g[0] += 1
            g[1] += r["accepted"] + 1
            if r.get("tree"):
                g[2] += 1
                if r["rej1"] != 0:
                    g[3] += 1
    print(f"\n== round log: {tag} ({arm}.rounds.jsonl) ==")
    print(f"{'prompt':<12} {'rounds':>7} {'tok/round':>9} {'tree%':>6} {'conv':>6} {'conv/rej':>8}")
    for np in sorted(groups):
        n, tok, tree, conv = groups[np]
        name = NAMES.get(np, f"other({np})")
        print(f"{name:<12} {n:>7} {tok / n:>9.3f} {100 * tree / n:>5.1f}% {conv:>6} "
              f"{(100 * conv / tree if tree else 0):>7.1f}%")
    tot = [sum(g[i] for g in groups.values()) for i in range(4)]
    print(f"{'total':<12} {tot[0]:>7} {tot[1] / tot[0]:>9.3f} {100 * tot[2] / tot[0]:>5.1f}% "
          f"{tot[3]:>6} {(100 * tot[3] / tot[2] if tot[2] else 0):>7.1f}%")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/card-20261219")
    if not os.path.isdir(out):
        sys.exit(f"no directory {out}")
    ok = parity(out, ["smoke"] + CLASSES)
    wall(out)
    for arm in ("p4-chain", "p4-tree"):
        if os.path.exists(f"{out}/{arm}.rounds.jsonl"):
            rounds(out, arm, arm)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()