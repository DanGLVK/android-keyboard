#!/usr/bin/env python3
"""Paired comparison of benchmark configs with bootstrap confidence intervals.

Usage:
    python3 compare.py results/en-tts-1/summary.json
    python3 compare.py runA/summary.json runB/summary.json --baseline baseline

Each summary.json is one suite run.  Configs are matched per clip id, so the
same corpus must be used.  The bootstrap resamples clips (not words), which
keeps the correlation between edits within a clip.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    return {r["config"]: r for r in data if "error" not in r}


def bootstrap_delta(base: dict, other: dict, n: int = 10000, seed: int = 7) -> tuple[float, float]:
    """Return (95% CI low, high) for other.wer - base.wer, resampling clips."""
    b = {x["id"]: x for x in base["per_clip"]}
    o = {x["id"]: x for x in other["per_clip"]}
    ids = sorted(set(b) & set(o))
    if not ids:
        return (0.0, 0.0)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        eb = sum(b[i]["edits"] for i in sample)
        rb = sum(b[i]["ref_words"] for i in sample)
        eo = sum(o[i]["edits"] for i in sample)
        ro = sum(o[i]["ref_words"] for i in sample)
        deltas.append(eo / max(1, ro) - eb / max(1, rb))
    deltas.sort()
    return deltas[int(0.025 * n)], deltas[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--out")
    args = ap.parse_args()

    runs: list[tuple[str, dict[str, dict]]] = []
    for p in args.summaries:
        path = Path(p)
        runs.append((path.parent.name, load(path)))

    # Use the first run that has the requested baseline.
    base_name, base_run = None, None
    for name, run in runs:
        if args.baseline in run:
            base_name, base_run = name, run[args.baseline]
            break
    if base_run is None:
        raise SystemExit(f"baseline '{args.baseline}' not found in any summary")

    rows = []
    for run_name, run in runs:
        for cfg, r in run.items():
            if cfg == args.baseline and run_name == base_name:
                continue
            if cfg in run and base_run:
                # Match against the baseline of this run if present.
                b = run.get(args.baseline, base_run)
                lo, hi = bootstrap_delta(b, r)
                dwer = r["wer"] - b["wer"]
                rows.append({
                    "run": run_name, "config": cfg,
                    "wer": r["wer"], "dwer": dwer, "ci_low": lo, "ci_high": hi,
                    "rtf": r["rtf_median"], "drtf": r["rtf_median"] - b["rtf_median"],
                    "peak_mb": r["peak_rss_mb"], "dpeak": r["peak_rss_mb"] - b["peak_rss_mb"],
                    "n": r["n"], "exact": r["exact"],
                })

    rows.sort(key=lambda x: (x["run"], x["dwer"]))
    header = ("| run | config | WER | ΔWER (95% CI) | RTF | ΔRTF | peak MB | Δpeak |\n"
              "|---|---|---:|---|---:|---:|---:|---:|")
    lines = [header]
    for x in rows:
        sig = "*" if (x["ci_low"] > 0 or x["ci_high"] < 0) else " "
        lines.append(
            f"| {x['run']} | {x['config']} | {x['wer']*100:.2f}% | "
            f"{x['dwer']*100:+.2f} pp [{x['ci_low']*100:+.2f}, {x['ci_high']*100:+.2f}]{sig} | "
            f"{x['rtf']:.2f} | {x['drtf']:+.2f} | {x['peak_mb']:.0f} | {x['dpeak']:+.0f} |")
    lines.append("\n`*` = 95% bootstrap CI excludes zero. CI is over clips; "
                 "small corpora will still have wide intervals.")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
