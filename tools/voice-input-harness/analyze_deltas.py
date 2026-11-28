#!/usr/bin/env python3
"""Show where a variant differs from the baseline, per category/duration.

    python3 analyze_deltas.py results/en-libri-2/summary.json greedy
    python3 analyze_deltas.py results/en-tts-2/summary.json q4_k --baseline baseline
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    return {r["config"]: r for r in data if "error" not in r}


def category(cid: str) -> str:
    if cid.startswith("ls_"):
        return "librispeech"
    parts = cid.split("_")
    if len(parts) >= 2 and parts[0] in ("en", "ml"):
        return parts[1]
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("variant")
    ap.add_argument("--baseline", default="baseline")
    args = ap.parse_args()

    run = load(Path(args.summary))
    if args.baseline not in run or args.variant not in run:
        raise SystemExit("baseline or variant not found")
    base, var = run[args.baseline], run[args.variant]
    b = {x["id"]: x for x in base["per_clip"]}
    v = {x["id"]: x for x in var["per_clip"]}
    ids = sorted(set(b) & set(v))

    buckets: dict[str, list[tuple[int, int, int, int]]] = defaultdict(list)
    for i in ids:
        x, y = b[i], v[i]
        buckets[category(i)].append((x["edits"], y["edits"], x["ref_words"], y["ref_words"]))

    print(f"{args.variant} vs {args.baseline}: {args.summary}")
    print(f"{'group':24s} {'n':>4} {'base WER':>9} {'var WER':>9} {'delta':>8}")
    for g in sorted(buckets):
        rows = buckets[g]
        be = sum(r[0] for r in rows); ve = sum(r[1] for r in rows)
        bw = sum(r[2] for r in rows); vw = sum(r[3] for r in rows)
        print(f"{g:24s} {len(rows):4d} {be/max(1,bw)*100:8.2f}% {ve/max(1,vw)*100:8.2f}% "
              f"{(ve/max(1,vw)-be/max(1,bw))*100:+7.2f} pp")

    # Duration buckets by audio length.
    print("\nby duration")
    durs = defaultdict(list)
    for i in ids:
        x, y = b[i], v[i]
        d = x["duration_s"]
        key = "<2s" if d < 2 else ("2-5s" if d < 5 else ("5-10s" if d < 10 else ">=10s"))
        durs[key].append((x["edits"], y["edits"], x["ref_words"], y["ref_words"]))
    for g in ("<2s", "2-5s", "5-10s", ">=10s"):
        rows = durs.get(g)
        if not rows:
            continue
        be = sum(r[0] for r in rows); ve = sum(r[1] for r in rows)
        bw = sum(r[2] for r in rows); vw = sum(r[3] for r in rows)
        print(f"{g:24s} {len(rows):4d} {be/max(1,bw)*100:8.2f}% {ve/max(1,vw)*100:8.2f}% "
              f"{(ve/max(1,vw)-be/max(1,bw))*100:+7.2f} pp")

    print("\nflips (variant fixed / broke):")
    fixed = [i for i in ids if v[i]["edits"] < b[i]["edits"]]
    broke = [i for i in ids if v[i]["edits"] > b[i]["edits"]]
    print(f"  fixed {len(fixed)}, broke {len(broke)}")
    for i in broke[:10]:
        print(f"  BROKE {i}: {b[i]['ref']!r} -> {v[i]['hyp']!r}")
    for i in fixed[:10]:
        print(f"  FIXED {i}: {b[i]['hyp']!r} -> {v[i]['hyp']!r}")


if __name__ == "__main__":
    main()
