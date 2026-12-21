#!/usr/bin/env python3
"""RK0 follow-up: sweep the training-free reference strategy on the dumped K/V cells.

CPU only; reads the same dump as `kv_residual_probe.py` (examples/kv_dump). The cosine
similarity of a plane is computed once; every (window, stride, top-M) configuration then
re-selects references from it, rebuilds the residuals, quantises them per-32-block at Q4
(references stay Q8_0) and reports, pooled over the 20 planes:

  - bytes ratio against the Q8_0 baseline (the RK0 bar wants <= 0.5);
  - reconstruction MSE against F16 and the share of planes where it is no worse than the
    Q8_0 cell's MSE (the RK0 bar's second half);
  - mean cosine between the original cell and its reconstruction: direction preservation,
    which is what attention scores actually read — the element-wise MSE is only a proxy.

Prints the pooled table, then the per-layer rows of the configuration with the best
(bytes ratio, then MSE), then the RK0 verdict per configuration.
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
    a = raw[:n].view(np.float16).astype(np.float32).reshape(tokens, 2, 256)
    b = raw[n : 2 * n].view(np.float16).astype(np.float32).reshape(tokens, 2, 256)
    return a, b


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cosine_raw(x):
    """Mean-over-heads cosine similarity, no recency masking yet."""
    T = x.shape[0]
    s = np.zeros((T, T), dtype=np.float32)
    for h in range(x.shape[1]):
        uh = unit(x[:, h])
        s += uh @ uh.T
    return s / x.shape[1]


def quant(x, bits):
    """Symmetric per-32-value-block quantisation; returns the reconstruction."""
    T, H, D = x.shape
    v = x.reshape(-1, 32)
    qmax = 2 ** (bits - 1) - 1
    scale = np.maximum(np.abs(v).max(axis=1, keepdims=True) / qmax, 1e-12)
    q = np.clip(np.round(v / scale), -qmax - 1, qmax)
    return (q * scale).reshape(T, H, D)


def mse_and_cos(orig, rec):
    mse = float(((rec - orig) ** 2).mean())
    o = orig.reshape(orig.shape[0], -1)
    r = rec.reshape(rec.shape[0], -1)
    num = (o * r).sum(axis=1)
    den = np.linalg.norm(o, axis=1) * np.linalg.norm(r, axis=1)
    cos = float((num / np.maximum(den, 1e-12)).mean())
    return mse, cos


def bytes_per_head(bits):
    return 8 * (2 + 32 * bits / 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--strides", default="16,32,64")
    ap.add_argument("--tops", default="2,4,8")
    ap.add_argument("--windows", default="32,64,128")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.dump, "meta.json")))
    tokens, layers = meta["tokens"], meta["layers"]
    strides = [int(x) for x in a.strides.split(",")]
    tops = [int(x) for x in a.tops.split(",")]
    windows = [int(x) for x in a.windows.split(",")]
    configs = [(w, st, tp) for w in windows for st in strides for tp in tops]

    # pooled per config: list of (trunk, plane, mse, cos, mse_q8, bytes_ratio)
    pool = {c: [] for c in configs}
    print(f"# RK0 sweep | {a.dump} | {tokens} tokens | {len(configs)} configs", flush=True)
    for i, trunk in enumerate(layers):
        k, v = read_planes(os.path.join(a.dump, f"kv-{i}.bin"), tokens)
        for name, x in (("K", k), ("V", v)):
            s = cosine_raw(x)
            mse_q8, cos_q8 = mse_and_cos(x, quant(x, 8))
            d_all = np.abs(np.arange(tokens)[:, None] - np.arange(tokens)[None, :])
            for window in windows:
                for stride in strides:
                    ref_idx = np.flatnonzero(np.arange(tokens) % stride == 0)
                    other_idx = np.flatnonzero(np.arange(tokens) % stride != 0)
                    sub = s[np.ix_(other_idx, ref_idx)].copy()
                    sub[d_all[np.ix_(other_idx, ref_idx)] <= window] = -np.inf
                    m = max(tops)
                    mk = min(m, len(ref_idx))
                    part = np.argpartition(-sub, mk - 1, axis=1)[:, :mk]
                    order = np.argsort(-np.take_along_axis(sub, part, axis=1), axis=1)
                    pickM = part[np.arange(len(part))[:, None], order]
                    frac_ref = len(ref_idx) / tokens
                    b_ratio = (
                        (1 - frac_ref) * 2 * bytes_per_head(4) + frac_ref * 2 * bytes_per_head(8)
                    ) / (2 * bytes_per_head(8))
                    for top in tops:
                        sel = pickM[:, :top]
                        mean = x[ref_idx[sel]].mean(axis=1)
                        res = x[other_idx] - mean
                        mse, cos = mse_and_cos(x[other_idx], quant(res, 4) + mean)
                        pool[(window, stride, top)].append(
                            (trunk, name, mse, cos, mse_q8, cos_q8, b_ratio)
                        )
        print(f"# layer {trunk} done", flush=True)

    print(
        f"\n{'window':>6} {'stride':>6} {'top':>3} {'bytes':>6} {'medMSE':>9} "
        f"{'medMSEq8':>9} {'MSEok':>5} {'medCos':>7} {'bar':>5}"
    )
    best = None
    for c in sorted(configs, key=lambda c: (pool[c][0][6], -np.median([r[2] for r in pool[c]]))):
        rows = pool[c]
        med_mse = float(np.median([r[2] for r in rows]))
        med_q8 = float(np.median([r[4] for r in rows]))
        ok = sum(r[2] <= r[4] for r in rows)
        med_cos = float(np.median([r[3] for r in rows]))
        b_ratio = rows[0][6]
        bar = "PASS" if (b_ratio <= 0.5 and ok == len(rows)) else "fail"
        w, st, tp = c
        print(
            f"{w:>6} {st:>6} {tp:>3} {b_ratio:>6.3f} {med_mse:>9.2e} {med_q8:>9.2e} "
            f"{ok:>2}/{len(rows):<2} {med_cos:>7.4f} {bar:>5}"
        )
        if best is None and bar == "PASS":
            best = c
    if best is None:
        # best by bytes then MSE, for the report
        best = min(configs, key=lambda c: (pool[c][0][6], -np.median([r[2] for r in pool[c]])))
        print(f"\n# no configuration passes the RK0 bar; showing the least-bad: {best}")
    w, st, tp = best
    print(f"\n# per-plane rows of window={w} stride={st} top={tp}:")
    print(f"{'layer':>5} {'pl':>2} {'MSE':>9} {'MSEq8':>9} {'ratio':>6} {'cos':>7} {'cosQ8':>7}")
    for trunk, name, mse, cos, mse_q8, cos_q8, b_ratio in sorted(pool[best]):
        print(
            f"{trunk:>5} {name:>2} {mse:>9.2e} {mse_q8:>9.2e} {b_ratio:>6.3f} "
            f"{cos:>7.4f} {cos_q8:>7.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())