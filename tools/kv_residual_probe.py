#!/usr/bin/env python3
"""RK0: the residual structure of real K/V cells (TODO RK0, ResidualKV/DeltaKV, arxiv 2602.08005).

Input: a directory from `cargo run -p engine --release --example kv_dump` (`meta.json` plus
`kv-<i>.bin`: K plane then V plane, F16 `[cell][2][256]`).

Per layer and plane the probe answers the three questions the paper's premise rests on, on our
model's own cells:

1. Global similarity — for each token, the cosine nearest neighbours outside a recent window
   (self and +/- W excluded). The paper claims distant tokens share substantial KV structure;
   the percentiles say whether ours do.
2. Residuals — references at a fixed stride R; every other token keeps the mean of its M most
   similar references (same recency exclusion). Reports ||residual|| / ||token|| and the share of
   the top-8 PCA energy of the raw cells against the residuals: the paper says subtraction removes
   the shared high-energy directions.
3. Bytes — simulated symmetric per-32-value-block quantisation (f16 scale in front, as the
   cache's Q8_0 layout): raw Q8 (144 B per 256-value head) against residual+Q4 (72 B per head)
   and residual+Q8, with the reconstruction MSE against the F16 cells and the bytes per token
   including the uncompressed Q8 references.

Bar (docs/TODO.md RK0): residual bytes per token at most half of the Q8_0 bytes with a
reconstruction MSE no worse than the raw Q8_0 cell against F16. The script prints pass/fail per
layer and a pooled verdict; it changes nothing.

    python3 tools/kv_residual_probe.py bench/results/RK0-<stamp> [--refs 32] [--top 4]
        [--window 64]
"""

import argparse
import json
import os
import sys

import numpy as np


def read_planes(path, tokens):
    raw = np.fromfile(path, dtype="<u2")
    n = tokens * 2 * 256
    assert raw.size >= 2 * n, f"{path}: {raw.size} values, need {2 * n}"
    # .view, not .astype: the cells are f16 bits, not u16 integers to convert
    a = raw[:n].view(np.float16).astype(np.float32).reshape(tokens, 2, 256)
    b = raw[n : 2 * n].view(np.float16).astype(np.float32).reshape(tokens, 2, 256)
    return a, b


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def recency_mask(tokens, window):
    """True where a pair (i, j) is outside the recent +/- window."""
    d = np.abs(np.arange(tokens)[:, None] - np.arange(tokens)[None, :])
    return d > window


def similarity(x, mask):
    """Mean-over-heads cosine similarity with the recent window masked to -inf."""
    T = x.shape[0]
    s = np.zeros((T, T), dtype=np.float32)
    for h in range(x.shape[1]):
        uh = unit(x[:, h])
        s += uh @ uh.T
    s /= x.shape[1]
    s[~mask] = -np.inf
    return s


def references(tokens, stride):
    ref = np.arange(tokens) % stride == 0
    return np.flatnonzero(ref), np.flatnonzero(~ref)


def residual_stats(x, s, ref_idx, other_idx, top_m, window):
    """Residual of every non-reference token against the mean of its top-M references."""
    sub = s[np.ix_(other_idx, ref_idx)].copy()
    # recency: a reference inside the window of the token is not a candidate
    d = np.abs(other_idx[:, None] - ref_idx[None, :])
    sub[d <= window] = -np.inf
    pick = np.argpartition(-sub, top_m, axis=1)[:, :top_m]
    for i in range(len(pick)):  # keep the M closest, order inside the set does not matter
        order = np.argsort(-sub[i, pick[i]])
        pick[i] = pick[i][order]
    mean = x[ref_idx[pick]].mean(axis=1)  # [N, 2, 256]
    res = x[other_idx] - mean
    return res, ref_idx[pick]


def pca_energy(x, k=8):
    """Share of the energy in the top-k singular directions (centred, on a sample)."""
    n = min(4096, x.shape[0])
    step = max(1, x.shape[0] // n)
    y = x[::step].reshape(n, -1)
    y = y - y.mean(axis=0)
    sv = np.linalg.svd(y, compute_uv=False)
    e = sv**2
    return e[:k].sum() / e.sum()


def quant_mse(x, bits):
    """Symmetric per-32-value-block quantisation, f16 scale in front; MSE against x."""
    T, H, D = x.shape
    v = x.reshape(-1, 32)
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(v).max(axis=1, keepdims=True) / qmax
    scale = np.maximum(scale, 1e-12)
    q = np.clip(np.round(v / scale), -qmax - 1, qmax)
    return float(((q * scale - v) ** 2).mean()), qmax, scale


def bytes_per_head(bits):
    """Bytes of one 256-value head vector: 8 blocks of (f16 scale + packed values)."""
    return 8 * (2 + 32 * bits / 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--refs", type=int, default=32, help="reference stride")
    ap.add_argument("--top", type=int, default=4, help="references averaged per token")
    ap.add_argument("--window", type=int, default=64, help="recency exclusion")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.dump, "meta.json")))
    tokens, layers = meta["tokens"], meta["layers"]
    mask = recency_mask(tokens, a.window)
    ref_idx, other_idx = references(tokens, a.refs)
    print(
        f"# RK0 probe | {a.dump} | {tokens} tokens | stride {a.refs} top {a.top} window {a.window}"
    )
    print(
        f"{'layer':>5} {'pl':>2} {'nn_sim p50':>10} {'p90':>6} {'topM_sim':>8} "
        f"{'||r||/||x||':>11} {'pca8 raw':>8} {'pca8 res':>8} "
        f"{'mse q8':>10} {'mse r+q4':>10} {'bytes q8':>9} {'bytes r+q4':>10} {'ratio':>6} {'verdict':>7}"
    )
    fails = 0
    for i, trunk in enumerate(layers):
        k, v = read_planes(os.path.join(a.dump, f"kv-{i}.bin"), tokens)
        for name, x in (("K", k), ("V", v)):
            s = similarity(x, mask)
            finite = s[np.isfinite(s)]
            p50, p90 = np.percentile(finite, [50, 90])
            topm = np.partition(finite, -a.top)[-a.top:].mean()
            res, _ = residual_stats(x, s, ref_idx, other_idx, a.top, a.window)
            ratio_norm = np.linalg.norm(res) / np.linalg.norm(x[other_idx])
            e_raw, e_res = pca_energy(x[other_idx]), pca_energy(res)
            mse_q8, _, _ = quant_mse(x, 8)
            mse_r4, _, _ = quant_mse(res, 4)
            b_q8 = 2 * bytes_per_head(8)  # K + V plane, per cell
            # residual+Q4 for every non-reference cell, references stay uncompressed Q8
            frac = len(other_idx) / tokens
            b_r4 = frac * 2 * bytes_per_head(4) + (1 - frac) * bytes_per_head(8) * 2
            verdict = "PASS" if (b_r4 <= b_q8 / 2 and mse_r4 <= mse_q8) else "fail"
            fails += verdict == "fail"
            print(
                f"{trunk:>5} {name:>2} {p50:>10.3f} {p90:>6.3f} {topm:>8.3f} "
                f"{ratio_norm:>11.3f} {e_raw:>8.3f} {e_res:>8.3f} "
                f"{mse_q8:>10.2e} {mse_r4:>10.2e} {b_q8:>9} {b_r4:>10.1f} "
                f"{b_r4 / b_q8:>6.3f} {verdict:>7}"
            )
    print(f"# {'all planes pass the RK0 bar' if fails == 0 else f'{fails} plane(s) fail the RK0 bar'}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())