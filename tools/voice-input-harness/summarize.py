#!/usr/bin/env python3
"""Combine several run_bench summaries into one cross-corpus table.

    python3 summarize.py results/en-libri-2/summary.json results/en-tts-2/summary.json

Reports weighted WER (total edits / total reference words) per corpus and
combined, total RTF (total runtime / total audio), peak RSS, and language
detection accuracy when the harness emitted a detected language.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    return {r["config"]: r for r in data if "error" not in r}


def expected_language(cid: str, manifest_langs: dict[str, str]) -> str:
    if cid in manifest_langs:
        return manifest_langs[cid]
    if cid.startswith("ml_") or cid.startswith("mlf_"):
        return cid.split("_")[1]
    if cid.startswith("en_") or cid.startswith("ls_"):
        return "en"
    return ""


def load_manifests(corpus: Path) -> dict[str, str]:
    langs: dict[str, str] = {}
    for path in corpus.glob("*.tsv"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 4:
                langs[cols[0]] = cols[3]
    return langs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--corpus", default=str(Path(__file__).resolve().parents[2] /
                                            "build/voice-input-harness/corpus"))
    ap.add_argument("--out")
    args = ap.parse_args()

    manifest_langs = load_manifests(Path(args.corpus))
    runs = [(Path(p).parent.name, load(Path(p))) for p in args.summaries]

    configs = sorted({c for _, run in runs for c in run})
    rows = []
    for cfg in configs:
        per_run = {}
        for name, run in runs:
            r = run.get(cfg)
            if not r:
                continue
            per_run[name] = r
        if not per_run:
            continue
        edits = sum(r["wer"] * sum(x["ref_words"] for x in r["per_clip"]) for r in per_run.values())
        words = sum(sum(x["ref_words"] for x in r["per_clip"]) for r in per_run.values())
        ms = sum(r["total_ms"] for r in per_run.values())
        audio = sum(r["total_audio_s"] for r in per_run.values())
        det_n = det_ok = 0
        for r in per_run.values():
            for x in r["per_clip"]:
                exp = expected_language(x["id"], manifest_langs)
                if exp and x.get("language"):
                    det_n += 1
                    det_ok += int(x["language"] == exp)
        rows.append({
            "config": cfg,
            "per_run": per_run,
            "wer": edits / max(1, words),
            "rtf": ms / max(1e-9, audio * 1000.0),
            "peak": max(r["peak_rss_mb"] for r in per_run.values()),
            "model_mb": max(r["model_mb"] for r in per_run.values()),
            "detect": (det_ok / det_n) if det_n else None,
        })

    run_names = [n for n, _ in runs]
    header = ["| config |"] + [f" {n} WER | {n} RTF |" for n in run_names] + \
             [" combined WER | combined RTF | model MB | peak MB | detect |",
              "|---|" + "---:|---:|" * len(run_names) + "---:|---:|---:|---:|---:|"]
    lines = header
    # Put baseline first.
    rows.sort(key=lambda x: (x["config"] != "baseline", x["config"]))
    for row in rows:
        cells = [row["config"]]
        for n in run_names:
            r = row["per_run"].get(n)
            cells.append(f"{r['wer']*100:.2f}%" if r else "")
            cells.append(f"{r['rtf_median']:.2f}" if r else "")
        cells += [
            f"{row['wer']*100:.2f}%",
            f"{row['rtf']:.2f}",
            f"{row['model_mb']:.0f}",
            f"{row['peak']:.0f}",
            f"{row['detect']*100:.1f}%" if row["detect"] is not None else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
