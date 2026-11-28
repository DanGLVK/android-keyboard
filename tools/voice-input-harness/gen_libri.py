#!/usr/bin/env python3
"""Turn a LibriSpeech split into a small real-speech validation manifest.

Usage:
    python3 gen_libri.py [--split dev-clean] [--limit 40]

The downloaded split is expected under
build/voice-input-harness/data/LibriSpeech/<split>/.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "voice-input-harness"
DATA = BUILD / "data" / "LibriSpeech"
CORPUS = BUILD / "corpus"
AUDIO = CORPUS / "audio"
TMP = CORPUS / "tmp"


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev-clean")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=10.0)
    args = ap.parse_args()

    split_dir = DATA / args.split
    if not split_dir.exists():
        raise SystemExit(f"missing {split_dir}; download and extract dev-clean first")

    transcripts: dict[str, str] = {}
    for trans in split_dir.rglob("*.trans.txt"):
        for line in trans.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            uid, text = line.split(" ", 1)
            transcripts[uid] = text

    flacs = sorted(split_dir.rglob("*.flac"))
    # One clip per speaker, spread across the split, then fill if needed.
    by_speaker: dict[str, list[Path]] = {}
    for f in flacs:
        by_speaker.setdefault(f.parent.parent.name, []).append(f)

    rng = random.Random(42)
    chosen: list[Path] = []
    speakers = sorted(by_speaker)
    rng.shuffle(speakers)
    queues: dict[str, list[Path]] = {}
    for spk in speakers:
        files = sorted(by_speaker[spk])
        rng.shuffle(files)
        queues[spk] = files
    idx = 0
    while len(chosen) < args.limit:
        added = False
        for spk in speakers:
            if idx < len(queues[spk]):
                chosen.append(queues[spk][idx])
                added = True
                if len(chosen) >= args.limit:
                    break
        if not added:
            break
        idx += 1

    AUDIO.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, Path, str]] = []
    meta: list[dict] = []

    for f in chosen:
        uid = f.stem
        text = transcripts.get(uid)
        if not text:
            continue
        cid = f"ls_{uid}"
        out = AUDIO / f"{cid}.wav"
        raw = TMP / f"{cid}.raw.wav"
        subprocess.run(["sox", str(f), "-r", "16000", "-c", "1", "-b", "16", str(raw)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["sox", str(raw), str(out), "pad", "0.25", "0.25", "gain", "-n", "-3"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw.unlink(missing_ok=True)
        d = wav_duration(out)
        if not (args.min_s <= d <= args.max_s + 0.5):
            out.unlink(missing_ok=True)
            continue
        rows.append((cid, out, text))
        meta.append({"id": cid, "engine": "librispeech", "voice": uid[:0] or "human",
                     "lang": "en", "category": "librispeech",
                     "duration_s": round(d, 3), "text": text, "path": str(out)})

    manifest = CORPUS / "en_libri.tsv"
    with manifest.open("w", encoding="utf-8") as f:
        f.write("# id\twav\treference\n")
        for cid, path, ref in rows:
            f.write(f"{cid}\t{path.relative_to(BUILD)}\t{ref}\n")
    (CORPUS / "en_libri_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} clips to {manifest}")


if __name__ == "__main__":
    main()
