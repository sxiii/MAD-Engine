#!/usr/bin/env python3
"""Routing-locality report for an `--expert-heat FILE` profile (TODO O2 input).

Reads the JSON the server writes at shutdown (`--expert-heat FILE`, every 8th
window sampled: per layer, the 256 experts as `[id, picks]` pairs sorted by
picks) and answers, on the host, what a warming dispatch or a resident-expert
policy could exploit:

  * how concentrated each layer's routing is (share of the top-K experts,
    effective expert count = exp(entropy), the participation ratio);
  * how much of the traffic a per-layer resident set would cover;
  * how much the hot sets of neighbouring layers overlap (a warming dispatch
    that follows the trunk order can name its targets from the previous
    layer's router without waiting for the next one);
  * the cross-window repeat floor: the aggregate counts cannot see round-to-round
    repeats, so the report says what it cannot answer (O2's card half).

The point of the paper behind `--expert-heat` (arXiv:2610.38981, cited in
`research/04`): on fine-grained MoE the verified tokens of a window overlap in
routing, so a window reads fewer unique experts than tokens x k. The profile on
disk answers the aggregate half of that question; the per-window unique count
needs the sampler to log it (not built).

Usage:
    python3 tools/heat-report.py heat.json [--topk 8 16 32 64] [--hot 32]
"""

import argparse
import json
import math
import sys


def load(path):
    with open(path) as f:
        d = json.load(f)
    if "layers" not in d or "windows" not in d:
        sys.exit(f"{path}: not an expert-heat profile (no `layers`/`windows`)")
    return d


def entropy_stats(counts):
    """Effective expert count and participation ratio of one layer's picks."""
    total = sum(counts)
    if total == 0:
        return 0.0, 0.0
    # Effective count: exp of the Shannon entropy of the pick distribution.
    h = -sum((c / total) * math.log(c / total) for c in counts if c)
    # Participation ratio: 1 / sum p^2 — the number of experts a uniform draw
    # would "feel"; low when a few experts carry the traffic.
    pr = 1.0 / sum((c / total) ** 2 for c in counts if c)
    return math.exp(h), pr


def topk_share(sorted_counts, k):
    total = sum(sorted_counts)
    return sum(sorted_counts[:k]) / total if total else 0.0


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile", help="the JSON written by --expert-heat")
    ap.add_argument("--topk", type=int, nargs="+", default=[8, 16, 32, 64],
                    help="K for the share-of-traffic column (default 8 16 32 64)")
    ap.add_argument("--hot", type=int, default=32,
                    help="per-layer resident-set size for the neighbour "
                         "overlap columns (default 32)")
    args = ap.parse_args()

    d = load(args.profile)
    windows, layers = d["windows"], d["layers"]
    print(f"profile: {windows} sampled windows, {len(layers)} layers, "
          f"{len(layers[0])} entries per layer")
    if windows == 0:
        sys.exit("no sampled windows — nothing to report")

    per_layer = []
    for layer in layers:
        pairs = sorted(layer, key=lambda p: -p[1])
        counts = [c for _, c in pairs]
        ids = [i for i, _ in pairs]
        per_layer.append((ids, counts))

    print()
    hdr = "layer  total    " + "  ".join(f"top<{k:<2d}" for k in args.topk) \
        + "   eff   part  hot-neighbour Jaccard (prev / next)"
    print(hdr)
    hot = [set(ids[: args.hot]) for ids, _ in per_layer]
    for li, (ids, counts) in enumerate(per_layer):
        eff, pr = entropy_stats(counts)
        share = "  ".join(f"{topk_share(counts, k):.3f}" for k in args.topk)
        nb = ""
        if li + 1 < len(per_layer):
            jp = jaccard(hot[li], hot[li + 1])
            jn = jaccard(hot[li], hot[li - 1]) if li else float("nan")
            nb = f"{jp:.3f} / {jn:.3f}" if li else f"{jp:.3f} /   -  "
        elif li:
            nb = f"   -  / {jaccard(hot[li], hot[li - 1]):.3f}"
        print(f"{li:5d}  {sum(counts):7d}  {share}  {eff:5.1f}  {pr:5.1f}  {nb}")

    # What a per-layer resident set would cover, pooled.
    print()
    for k in args.topk:
        covered = sum(topk_share(c, k) for _, c in per_layer) / len(per_layer)
        print(f"a resident top-{k} per layer covers {covered:.1%} of all picks "
              f"(of {len(per_layer[0][1])} experts; {k} x {len(per_layer)} "
              f"= {k * len(per_layer)} slots)")

    # The verdict O2 asked for, as far as the aggregate can carry it.
    mean_eff = sum(entropy_stats(c)[0] for _, c in per_layer) / len(per_layer)
    print()
    print(f"mean effective experts per layer: {mean_eff:.1f} of {len(per_layer[0][1])}")
    print("reading:")
    print("  * top shares well above k/256 mean routing is concentrated — a")
    print("    warming dispatch or a resident set has something to hold on to;")
    print("  * the neighbour Jaccard says whether the next layer's hot set can")
    print("    be predicted from this one's (a low Jaccard means a warming")
    print("    dispatch must read the router, not guess from the layer order);")
    print("  * this file is aggregate over sampled windows: it cannot answer")
    print("    round-to-round repeats (O2's real question) or the per-window")
    print("    unique-expert count (arXiv:2610.38981). Those need a card run:")
    print("    a per-window log beside --expert-heat, or --round-log with the")
    print("    expert ids of every column.")


if __name__ == "__main__":
    main()