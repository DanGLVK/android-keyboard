#!/usr/bin/env python3
"""Build a multilingual real-speech manifest from FLEURS dev splits.

Download the per-language `audio/dev.tar.gz` and `dev.tsv` from
https://huggingface.co/datasets/google/fleurs into
build/voice-input-harness/data/fleurs/<lang>/ first.  The script selects a
balanced subset, converts to 16 kHz mono PCM16 with 250 ms padding and writes:

    corpus/ml_fleurs.tsv          id <TAB> wav <TAB> reference <TAB> language
    corpus/mlf_<lang>.tsv         per-language subsets
"""
from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "voice-input-harness"
DATA = BUILD / "data" / "fleurs"
CORPUS = BUILD / "corpus"
AUDIO = CORPUS / "audio"
TMP = CORPUS / "tmp"

LANGS = {
    "es": "es_419",
    "de": "de_de",
    "fr": "fr_fr",
    "it": "it_it",
    "pt": "pt_br",
    "ru": "ru_ru",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "tr": "tr_tr",
}


def duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lang", type=int, default=8)
    ap.add_argument("--min-s", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=10.0)
    args = ap.parse_args()

    AUDIO.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, Path, str, str]] = []
    meta: list[dict] = []

    for lang, folder in LANGS.items():
        d = DATA / folder
        tsv = d / "dev.tsv"
        if not tsv.exists():
            raise SystemExit(f"missing {tsv}")
        candidates = []
        for line in tsv.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) < 6:
                continue
            uid, fname, text, raw, chars, num_samples = cols[:6]
            n = int(num_samples)
            sec = n / 16000.0
            if args.min_s <= sec <= args.max_s:
                candidates.append((uid, fname, text, sec, cols[6] if len(cols) > 6 else ""))
        # Spread across the split, alternate gender where possible.
        candidates.sort(key=lambda x: x[0])
        step = max(1, len(candidates) // max(1, args.per_lang * 3))
        picked = candidates[::step][: args.per_lang * 2]
        by_gender: dict[str, list] = {}
        for c in picked:
            by_gender.setdefault(c[4], []).append(c)
        selected = []
        while len(selected) < args.per_lang and any(by_gender.values()):
            for g in sorted(by_gender):
                if by_gender[g] and len(selected) < args.per_lang:
                    selected.append(by_gender[g].pop(0))
        selected = selected[: args.per_lang]

        for uid, fname, text, sec, gender in selected:
            src = d / "dev" / fname
            if not src.exists():
                src = d / "dev" / f"{uid}.wav"
            if not src.exists():
                print(f"  missing audio {src}")
                continue
            cid = f"mlf_{lang}_{uid}"
            raw = TMP / f"{cid}.raw.wav"
            out = AUDIO / f"{cid}.wav"
            subprocess.run(["sox", str(src), "-r", "16000", "-c", "1", "-b", "16", str(raw)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["sox", str(raw), str(out), "pad", "0.25", "0.25", "gain", "-n", "-3"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw.unlink(missing_ok=True)
            rows.append((cid, out, text, lang))
            meta.append({
                "id": cid, "engine": "fleurs", "voice": gender, "lang": lang,
                "category": "fleurs", "duration_s": round(duration(out), 3),
                "text": text, "path": str(out),
            })

    def write(path: Path, data: list[tuple[str, Path, str, str]], with_lang: bool) -> None:
        with path.open("w", encoding="utf-8") as f:
            f.write("# id\twav\treference\tlanguage\n" if with_lang else "# id\twav\treference\n")
            for cid, wav, ref, lang in data:
                assert "\t" not in ref and "\n" not in ref
                rel = wav.relative_to(BUILD)
                f.write(f"{cid}\t{rel}\t{ref}" + (f"\t{lang}" if with_lang else "") + "\n")

    write(CORPUS / "ml_fleurs.tsv", rows, True)
    for lang in LANGS:
        subset = [r for r in rows if r[3] == lang]
        write(CORPUS / f"mlf_{lang}.tsv", subset, False)
    (CORPUS / "ml_fleurs_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"wrote {len(rows)} clips ({sum(m['duration_s'] for m in meta):.1f}s)")
    for lang in LANGS:
        n = sum(1 for r in rows if r[3] == lang)
        print(f"  {lang}: {n}")


if __name__ == "__main__":
    main()
