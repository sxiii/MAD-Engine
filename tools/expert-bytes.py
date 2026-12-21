#!/usr/bin/env python3
"""Is the round expert-byte-bound? The arXiv:2610.34440 step-time model on the
bench `per_window` expert dump (TODO O2 / R3 diagnosis, host-only).

The paper (Speculative Decoding for MoE: Expert Bytes, Kernel Bandwidth and the
Best Draft Length) writes a spec step's time as bytes-over-effective-bandwidth
plus a fixed term, fits the bandwidth on one layer alone, and predicts the
dedup saving and the best draft length from routing traces — predictions made
after the measurements, inside the error bound. MAD's side of that input already
exists: `bench --expert-every` dumps `per_window` (taken, trunk/round µs, the
40-layer distinct-expert vector per sampled window, in round order; docs/IDEAS.md
fourth pass). This tool closes the loop on the host:

    tools/expert-bytes.py FILE.jsonl [...]

Accepts both input shapes: the bench harness dump (`experts.*.per_window`, from
`bench --expert-every`) and the serving server's `--expert-windows` log (one JSON
line per sampled window — top-level `distinct` / `round_ms` / `cols` / `prompt_n`,
written by crates/server/src/rounds.rs). The server log is what an O2/R3 serving-
length run produces, so the same fit answers it without a bench re-run.

For every window-width series (`cols1`…`cols4`) it least-squares fits

    round_us = fixed_us + expert_bytes_mb / bandwidth_gb_s

with expert_bytes_mb = Σ_layers distinct[il] × mb_per_expert (default 1.704 MB
= 17.448 GB / 40 layers / 256 experts, `research/00`; override with
--mb-expert when the per-layer byte vector is known — the bench's aggregate
`expert_mb_per_round` is the exact reference to check against). It reports the
implied effective bandwidth against the card's ~960 GB/s ceiling, the fixed
per-round term, the Pearson r of bytes vs time, and the share of the mean round
the expert bytes explain. Read it as O2's pre-question: if the fitted byte term
explains most of the round and the implied bandwidth sits far under the ceiling,
the round is expert-load-bound and the warming/retune knobs (O2, item 18) have
room; if the fixed term dominates, they do not.

What it cannot answer, and why it is not faked here: the paper's per-slot vs
dedup crossover needs per-slot engine timings MAD never measured (the engine
only ever ran deduplicated, `MVR_DEDUP`), and its draft-length staircase needs
a variable-width verify MAD does not have (columns are fixed specialisations).
Both stay card-session questions; this tool is the host half of the O2 bar.
"""
import argparse
import json
import math
import sys

MB_DEFAULT = 17.448e3 / 40 / 256  # research/00: routed experts 17.448 GB, 40 × 256


def load_series(paths):
    """{(cols, prompt): [(round_us, distinct_sum), …]} from bench JSONL rows."""
    out = {}
    for path in paths:
        for lineno, line in enumerate(open(path), 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # Serving server's `--expert-windows` log (crates/server/src/rounds.rs
            # write_experts): one JSON line per sampled window with top-level
            # distinct / round_ms / cols / prompt_n. Auto-detected by the top-level
            # `distinct` list; the bench harness nests the same 40-layer vector under
            # experts.*.per_window instead, so the two formats never collide.
            if isinstance(r.get("distinct"), list) and "round_ms" in r:
                key = "cols{}".format(r.get("cols", "?"))
                prompt = "p{}".format(r.get("prompt_n", "?"))
                rows = out.setdefault((key, prompt), [])
                rows.append((r["round_ms"] * 1000.0, sum(r["distinct"])))
                continue
            exp = r.get("experts")
            if not exp:
                continue
            prompt = r.get("prompt", "?")
            for key, series in exp.items():
                pw = series.get("per_window")
                if not pw:
                    print(f"{path}:{lineno}: {key} has no per_window "
                          "(log of a build before the fourth pass)", file=sys.stderr)
                    continue
                rows = out.setdefault((key, prompt), [])
                for w in pw:
                    rows.append((w["round_us"], sum(w["distinct"])))
    return out


def fit(points, mb_expert):
    """Least-squares t = a + b·bytes; returns (a, b, r, n, mean_t, byte_share)."""
    n = len(points)
    xs = [d * mb_expert for _, d in points]  # MB
    ys = [t for t, _ in points]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    b = sxy / sxx
    a = my - b * mx
    r = sxy / math.sqrt(sxx * syy)
    byte_share = (b * mx) / my if my > 0.0 else float("nan")
    return a, b, r, n, my, byte_share


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="bench JSONL files with experts.per_window")
    ap.add_argument("--mb-expert", type=float, default=MB_DEFAULT,
                    help=f"MB per routed expert (default {MB_DEFAULT:.3f}, research/00)")
    ap.add_argument("--ceiling", type=float, default=960.0,
                    help="card bandwidth ceiling GB/s for the ratio (default 960)")
    args = ap.parse_args()

    series = load_series(args.files)
    if not series:
        sys.exit("no experts.per_window or --expert-windows rows found — run bench with "
                 "--expert-every, or serve with --expert-windows FILE, on a build that "
                 "carries the per-window expert dump")

    print(f"{'series':<14} {'n':>6} {'fixed_us':>9} {'bytes/round':>12} "
          f"{'BW GB/s':>8} {'vs ceil':>8} {'r':>7} {'byte share':>10}")
    for (key, prompt), points in sorted(series.items()):
        f = fit(points, args.mb_expert)
        if f is None:
            print(f"{key + ' ' + prompt:<14} {len(points):>6}  constant bytes or time — no fit")
            continue
        a, b, r, n, my, share = f
        bw = 1000.0 / b if b > 0 else float("inf")  # b is µs/MB; 1 MB/µs = 1000 GB/s
        mean_mb = sum(d for _, d in points) / n * args.mb_expert
        print(f"{key + ' ' + prompt:<14} {n:>6} {a:>9.1f} {mean_mb:>10.1f} MB "
              f"{bw:>8.1f} {100 * bw / args.ceiling:>7.1f} % {r:>7.3f} {100 * share:>9.1f} %")
    print("\nbyte share ≈ 1 with BW near the ceiling: expert-load-bound (O2/item 18 have room).")
    print("fixed term dominating: the round is not expert bytes — look elsewhere before warming.")


if __name__ == "__main__":
    main()