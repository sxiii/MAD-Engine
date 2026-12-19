#!/usr/bin/env python3
"""TODO R3 step 1 (the O1 follow-up): split MTP draft rejections by the column position that lost them.

    tools/tree-position.py <rounds.jsonl> [...]   (--round-log files of server runs; any build)

The window is `[id, d1, d2, ...]`. A round "rejects at position p" when the first draft the trunk
rejected was draft p:

- position 1 (drafted >= 1, accepted == 0): the chain committed only the trunk token. The O1
  question — did the trunk's token land on draft 1's own second candidate (`rej1 == alt1`)? — is
  the position-1 conversion a `[id, d1, d1', d2]` window would make; each conversion commits one
  more token. `tools/tree-headroom.py` reports the same conversion without the split.
- position 2 (verified >= 2, accepted == 1): the chain committed d1 and stopped at d2. The
  `alt2`/`rej2` fields (R3 step 1, builds from 2026-12-19 on) carry the head's second candidate
  at position 2 and the trunk's token when d2 was the first rejection: `rej2 == alt2` is the
  conversion a `[id, d1, d1', d2, d2']` tree would make on top of the position-1 one. On logs
  without the fields the tool reports the position-2 draft margin (`margins[1]`) as the
  weak-position proxy instead.

Rounds the margin gate cut before draft 2 (`verified < drafted`) count as position-1 rounds — the
chain never saw d2 — and rounds with no drafts (`drafted == 0`) are reported, not split.
`alt2`/`rej2` exist only in logs of builds from R3 step 1 (2026-12-19) on.

`alt1`/`rej1` exist only in logs of builds from O1 (2026-12-16) on; on older logs the split is
still reported and the conversion marked unavailable. Suffix and plain rounds are counted beside
the MTP rounds and never enter the split. Host-only: reads a file, touches no engine code.
"""
import json
import sys


def pct(a, b):
    return f"{100.0 * a / b:.1f} %" if b else "n/a"


def quant(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1))))) ]


def scan(path):
    mtp = plain = suffix = p1 = p1_nodraft = p2 = both = cut = 0
    conv = conv2 = tokens = 0
    has_o1 = has_o1b = False
    m2, m1_of_p1, m1_of_p2 = [], [], []
    weaker = 0
    regions = {}
    for line in open(path):
        r = json.loads(line)
        tokens += r["accepted"] + 1
        src = r.get("source")
        if src == "suffix":
            suffix += 1
            continue
        if src != "mtp":
            plain += 1
            continue
        mtp += 1
        has_o1 = has_o1 or "rej1" in r
        has_o1b = has_o1b or "rej2" in r
        reg = r.get("region") or "-"
        d = regions.setdefault(reg, [0, 0, 0])
        d[0] += 1
        drafted, verified, accepted = r["drafted"], r["verified"], r["accepted"]
        margins = r.get("margins") or []
        if drafted == 0:
            p1_nodraft += 1
        elif accepted == 0:
            p1 += 1
            d[1] += 1
            if has_o1 and r.get("rej1", 0) != 0 and r.get("rej1") == r.get("alt1", 0):
                conv += 1
            if margins:
                m1_of_p1.append(margins[0])
        elif verified >= 2 and accepted == 1:
            p2 += 1
            d[2] += 1
            if has_o1b and r.get("rej2", 0) != 0 and r.get("rej2") == r.get("alt2", 0):
                conv2 += 1
            if len(margins) >= 2:
                m2.append(margins[1])
                if margins[1] < margins[0]:
                    weaker += 1
                m1_of_p2.append(margins[0])
        elif verified < drafted:
            cut += 1
        else:
            both += 1
    return dict(mtp=mtp, plain=plain, suffix=suffix, p1=p1, p1_nodraft=p1_nodraft, p2=p2,
                both=both, cut=cut, conv=conv, conv2=conv2, tokens=tokens, has_o1=has_o1,
                has_o1b=has_o1b, m2=m2, m1_of_p1=m1_of_p1, m1_of_p2=m1_of_p2, weaker=weaker,
                regions=regions)


def report(tag, s):
    print(f"{tag}: {s['mtp']} MTP rounds (+{s['suffix']} suffix, +{s['plain']} plain), "
          f"{s['tokens']} committed tokens")
    print(f"  position 1 (draft 1 rejected): {s['p1']} ({pct(s['p1'], s['mtp'])} of MTP rounds); "
          f"{s['p1_nodraft']} rounds drafted nothing, {s['cut']} cut before draft 2")
    if s["has_o1"]:
        gain = 100.0 * s["conv"] / s["tokens"] if s["tokens"] else 0.0
        print(f"    of those, landed on draft 1's second candidate (rej1 == alt1): {s['conv']} "
              f"({pct(s['conv'], s['p1'])}) → {gain:+.2f} % committed tokens/round "
              f"if a [id, d1, d1', d2] window converted them all")
    else:
        print("    conversion n/a — log has no alt1/rej1 (pre-O1 build); re-run with a current "
              "build for the tree-headroom number")
    if s["m1_of_p1"]:
        q = lambda p: quant(s["m1_of_p1"], p)
        print(f"    draft-1 margin at those rejections: p10 {q(0.1):.3f} / median {q(0.5):.3f} "
              f"/ p90 {q(0.9):.3f}")
    print(f"  position 2 (draft 1 accepted, draft 2 rejected): {s['p2']} "
          f"({pct(s['p2'], s['mtp'])} of MTP rounds)")
    if s["has_o1b"]:
        gain2 = 100.0 * s["conv2"] / s["tokens"] if s["tokens"] else 0.0
        print(f"    of those, landed on draft 2's second candidate (rej2 == alt2): {s['conv2']} "
              f"({pct(s['conv2'], s['p2'])}) → {gain2:+.2f} % more committed tokens/round for a "
              f"[id, d1, d1', d2, d2'] tree on top of the position-1 conversion")
    if s["m2"]:
        q = lambda p: quant(s["m2"], p)
        print(f"    draft-2 margin there: p10 {q(0.1):.3f} / median {q(0.5):.3f} / p90 {q(0.9):.3f}; "
              f"weaker than draft 1 in {s['weaker']} of {len(s['m2'])} — the proxy for where a "
              f"position-2 alternative would pay")
    print(f"  both drafts accepted: {s['both']} ({pct(s['both'], s['mtp'])})")
    if len(s["regions"]) > 1 or (s["regions"] and "-" not in s["regions"]):
        print("  per region (rounds / position-1 / position-2):")
        for reg, (n, a, b) in sorted(s["regions"].items(), key=lambda kv: -kv[1][0]):
            print(f"    {reg}: {n} / {a} / {b}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        try:
            report(path, scan(path))
        except KeyError as e:
            sys.exit(f"{path}: round log missing field {e}")


if __name__ == "__main__":
    main()