#!/usr/bin/env python3
"""What should the spec depth be? Measured and predicted draft-length tables, host-only.

Two papers converged on the same operator discipline this week (docs/IDEAS.md twelfth pass):
HybridSpec (arXiv:2611.04055 — the GDN+MoE sibling, Qwen3.6-35B-A3B) makes the
verification length the central speculative knob and warns that on GDN+MoE hybrids
verify time grows much faster with length than on dense models (+71 % from length 4
to 16 vs 4–6 % dense), and TableTune (arXiv:2610.38968) measures the step time at
every draft length and ships a table instead of a guess. MAD already measures both
halves and keeps them in files:

  * free-run round logs — one JSON line per round with `source`, `drafted`,
    `verified`, `accepted`, `margins`, `draft_ms`, `verify_ms`, `round_ms`
    (`spec::RoundLog`; written by the server's `rounds.rs` and the bench example;
    `bench-local-rounds.jsonl` is one such log);
  * per-depth endpoint sweeps — `bench/results/<run>/spec{0,1,2,3}.jsonl`, one row
    per prompt × seed with `tok_s`, `draft_n`, `draft_n_accepted`.

This tool turns those files into the table, without the card:

    tools/draft-table.py PREDICT FILE.jsonl [...]
        For every depth D = 1 … D_max+2: expected tokens/round, predicted round ms
        and predicted tok/s, from the MTP rounds of the log. Acceptance is
        reconstructed per round — a round observed with accepted prefix `a`
        contributes min(a, D) + 1 tokens at every D (the rejection of draft a+1
        carries over to shorter and equal depths; censoring by the margin gate is
        reported, and predictions past the observed `verified` are flagged). Round
        time is a fit: draft step = median(draft_ms / drafted), verify = v0 + vc ×
        verified (least squares over the log's widths), host = median residual.
        Read the table as a screening estimate only — item 69's transfer rule
        stands: a predicted gain is not a tok/s gain until a free-running bench
        reproduces it at unchanged acceptance, and HybridSpec's super-linear GDN+MoE
        verify growth means the linear vc term underestimates deep windows.

        --verify-cost MS,MS,... replaces that fitted term with the measured one:
        one verify-window cost per width, in ms, starting at width 1 (the
        `window_ab` / `round_profile` widths, e.g. "5.70,6.85,7.70,9.40"). Widths
        past the list fall back to the linear fit and are flagged. Use this when
        the log's own widths are narrow or its build differs from the one whose
        window cost was measured: the cost curve is then from another run, so the
        row says which depths carry a measured cost and which a fitted one, and
        the two are not on the same clock. R3's depth question and I2's are asked
        of this table (docs/IDEAS.md twenty-seventh pass, item 158).

    tools/draft-table.py MEASURED DIR [DIR ...]
        The measured half: for every bench-results directory, group the endpoint
        rows by prompt × spec depth (depth from the file name — `spec<N>`,
        `depth<N>` — or from the env line's `spec_depth`), median `tok_s` and draft
        acceptance per cell, and print one table per prompt with the best depth
        marked. This is TableTune's "measure the table instead of guessing it",
        at MAD's batch-1 serving shape.

Neither mode touches the engine, the card or the model; both read files only.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from statistics import median


def read_rows(paths):
    for path in paths:
        with open(path) as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield path, lineno, json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"{path}:{lineno}: bad JSON ({e}); skipped", file=sys.stderr)


def least_squares(xs, ys):
    """y = a + b x; returns (a, b, r2). Degenerate (one x value) → b = 0."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return my, 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, (1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def parse_vcost(text):
    """`--verify-cost` → the per-width verify cost in ms, width 1 first. Empty list = fit."""
    out = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            v = float(part)
        except ValueError:
            raise SystemExit(f"--verify-cost: {part!r} is not a number in ms")
        if not v > 0.0:
            raise SystemExit(f"--verify-cost: {v} ms is not a positive cost")
        out.append(v)
    if len(out) > 1 and any(b < a for a, b in zip(out, out[1:])):
        print("# note: the verify-cost curve is not monotone — a narrow window cheaper than a "
              "wider one is possible, but check the two runs' conditions", file=sys.stderr)
    return out


def predict(paths, d_max=None, vcost=None):
    mtp, suffix, plain, bad = [], 0, 0, 0
    for path, lineno, r in read_rows(paths):
        if r.get("type") == "env" or "round_ms" not in r:
            continue
        src = r.get("source")
        if src == "mtp" and r.get("drafted", 0) > 0:
            mtp.append(r)
        elif src == "suffix":
            suffix += 1
        elif src == "none":
            plain += 1
        else:
            bad += 1
    if not mtp:
        print("no MTP rounds found in the input(s)", file=sys.stderr)
        return 1

    v_max = max(r["verified"] for r in mtp)
    d_conf = max(r["drafted"] for r in mtp)
    censored = sum(1 for r in mtp if r["verified"] < r["drafted"])
    top = d_max or min(v_max + 2, 8)

    # Round-time model.
    draft_step = median(r["draft_ms"] / r["drafted"] for r in mtp)
    v0, vc, r2 = least_squares([r["verified"] for r in mtp], [r["verify_ms"] for r in mtp])
    host = median(r["round_ms"] - r["draft_ms"] - r["verify_ms"] for r in mtp)

    # Acceptance reconstruction.
    # Empirical (D ≤ v_max): tokens(D) = mean(min(accepted, D) + 1) over the MTP rounds.
    # Modelled (D > v_max): chain model with per-position pass rates over uncensored
    #   rounds (verified == drafted); a censored draft was never given its chance, so
    #   rates come only from rounds that ran their full draft count.
    emp = {}
    for d in range(1, v_max + 1):
        emp[d] = sum(min(r["accepted"], d) + 1 for r in mtp) / len(mtp)
    unc = [r for r in mtp if r["verified"] >= r["drafted"]]
    q = []
    for i in range(1, d_conf + 1):
        elig = [r for r in unc if r["verified"] >= i]
        if not elig:
            q.append(None)
            continue
        passed = sum(1 for r in elig if r["accepted"] >= i)
        before = sum(1 for r in elig if r["accepted"] >= i - 1)
        q.append(passed / before if before else None)

    def tokens(d):
        if d in emp:
            return emp[d]
        if d > len(q):
            return None  # drafts beyond the observed count were never seen
        # chain model: E[tokens] = 1 + Σ_i Π_{j≤i} q_j
        tot, prod = 0.0, 1.0
        for i in range(1, d + 1):
            if q[i - 1] is None:
                return None
            prod *= q[i - 1]
            tot += prod
        return 1.0 + tot

    measured_tok = sum(r["accepted"] + 1 for r in mtp)
    measured_ms = sum(r["round_ms"] for r in mtp)
    print(f"# MTP rounds {len(mtp)} (suffix {suffix}, plain {plain}, unusable {bad}); "
          f"depths seen: verified ≤ {v_max}, drafted ≤ {d_conf}; "
          f"margin-gate-censored {censored} ({100.0 * censored / len(mtp):.0f} %)")
    print(f"# fit: draft step {draft_step:.3} ms, verify = {v0:.3} + {vc:.3} × width ms "
          f"(r² {r2:.3}), host overhead {host:.3} ms")
    if vcost:
        curve = ", ".join(f"w{d} {c:.3f}" for d, c in enumerate(vcost, 1))
        print(f"# verify cost: measured curve [{curve}] ms — widths past {len(vcost)} fall back "
              f"to the fit above; the curve is another run's, not this log's")
    print(f"# measured over these rounds: {measured_tok / measured_ms * 1e3:.1f} tok/s "
          f"({measured_tok} tokens / {measured_ms:.0f} ms)")
    print(f"{'depth':>5} {'tokens/round':>12} {'round ms':>9} {'tok/s':>7}  note")
    rows, best, best_v = [], None, -1.0
    for d in range(1, top + 1):
        tok = tokens(d)
        if vcost and d <= len(vcost):
            vms, cost_note = vcost[d - 1], "measured cost"
        else:
            vms, cost_note = max(v0 + vc * d, 0.0), "fitted cost"
        ms = d * draft_step + vms + host
        if tok is None:
            rows.append((d, None, ms, "drafts never observed at this count"))
            continue
        note = ["empirical" if d in emp else "modelled (chain)", cost_note]
        if d > v_max:
            note.append("past observed width" + ("" if vcost and d <= len(vcost)
                                                 else " — linear vc may underestimate (HybridSpec)"))
        rows.append((d, tok, ms, "; ".join(note)))
        if 1e3 * tok / ms > best_v:
            best, best_v = d, 1e3 * tok / ms
    for d, tok, ms, note in rows:
        if tok is None:
            print(f"{d:>5} {'—':>12} {ms:>9.3f} {'—':>7}  {note}")
        else:
            mark = f"  ← best d={best}" if d == best else ""
            print(f"{d:>5} {tok:>12.3f} {ms:>9.3f} {1e3 * tok / ms:>7.1f}  {note}{mark}")
    if best is not None:
        print(f"# predicted best depth {best} at {best_v:.1f} tok/s — item 69's transfer rule: "
              f"a predicted gain is not a tok/s gain until a bench run reproduces it")
    return 0


def depth_of(path, env_depth):
    m = re.search(r"(?:spec|depth)[-_]?(\d+)", os.path.basename(path))
    if m:
        return int(m.group(1))
    return env_depth


def measured(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.jsonl"))))
        else:
            files.append(p)
    cells = defaultdict(list)  # (prompt, depth) → [(tok_s, acc_frac or None)]
    skipped = 0
    for path in files:
        env_depth = None
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("type") == "env":
                    sd = r.get("spec_depth")
                    if sd is not None:
                        env_depth = int(sd)
                    continue
                if r.get("type") != "row" or "tok_s" not in r:
                    continue
                d = depth_of(path, env_depth)
                if d is None:
                    skipped += 1
                    continue
                drafted = r.get("draft_n") or 0
                acc = (r["draft_n_accepted"] / drafted) if drafted else None
                cells[(r.get("prompt", "?"), d)].append((r["tok_s"], acc))
    if not cells:
        print("no bench rows with an inferable spec depth found", file=sys.stderr)
        return 1
    prompts = sorted({p for p, _ in cells})
    depths = sorted({d for _, d in cells})
    print(f"{'prompt':<14}" + "".join(f"{'d=' + str(d):>12}" for d in depths) + "   best")
    for p in prompts:
        row, best, best_v = [], None, -1.0
        for d in depths:
            v = cells.get((p, d))
            if not v:
                row.append(f"{'—':>12}")
                continue
            med = median(x[0] for x in v)
            row.append(f"{med:>12.1f}")
            if med > best_v:
                best, best_v = d, med
        line = f"{p:<14}" + "".join(row)
        print(line + (f"   d={best} ({best_v:.1f} tok/s)" if best is not None else ""))
    if skipped:
        print(f"# {skipped} rows skipped: no depth inferable from file name or env", file=sys.stderr)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["PREDICT", "MEASURED"],
                    help="PREDICT: draft-length table from free-run round logs; "
                         "MEASURED: aggregate per-depth endpoint sweeps")
    ap.add_argument("--verify-cost", metavar="MS,MS,...", default=None,
                    help="PREDICT: the measured verify-window cost per width in ms, width 1 "
                         "first (e.g. 5.70,6.85,7.70,9.40); widths past the list use the fit")
    ap.add_argument("paths", nargs="+", help="round-log JSONL files, or bench-results directories")
    args = ap.parse_args()
    if args.mode == "MEASURED" and args.verify_cost:
        ap.error("--verify-cost belongs to PREDICT")
    return (predict(args.paths, vcost=parse_vcost(args.verify_cost))
            if args.mode == "PREDICT" else measured(args.paths))


if __name__ == "__main__":
    sys.exit(main())