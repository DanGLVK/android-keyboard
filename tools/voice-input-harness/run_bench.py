#!/usr/bin/env python3
"""Run the voice-input harness over a manifest and score WER/CER/speed.

Examples
--------
    ./run_bench.py --suite en
    ./run_bench.py --suite en --only baseline,greedy
    ./run_bench.py --suite ml --configs configs/ml-extra.json

Results are cached per (config, manifest, model mtime) under
build/voice-input-harness/results/, so re-running a suite is cheap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "voice-input-harness"
DEFAULT_HARNESS = BUILD / "cmake-native" / "voice-input-harness"
HARNESS = Path(os.environ.get("VOICE_HARNESS", DEFAULT_HARNESS))
RESULTS = BUILD / "results"
CORPUS = BUILD / "corpus"
MODELS = BUILD / "models"

# ------------------------------------------------------------------ normalise

APOSTROPHES = {"\u2018": "'", "\u2019": "'", "\u02bc": "'", "\u201b": "'"}
PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
MULTISPACE_RE = re.compile(r"\s+")

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ((" " + ONES[n % 10]) if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + ((" " + int_to_words(n % 100)) if n % 100 else "")
    if n < 1_000_000:
        return int_to_words(n // 1000) + " thousand" + ((" " + int_to_words(n % 1000)) if n % 1000 else "")
    return str(n)


def digits_to_words(tok: str) -> str:
    """Normalise numeric tokens the way Whisper tends to render them.

    - 9:30 / 9.30 -> nine thirty
    - 42 -> forty two
    - 3.14 -> three point one four
    - 2026 -> two thousand twenty six
    """
    if not re.fullmatch(r"\d+(?:[:.,]\d+)*", tok):
        return tok
    parts = re.split(r"[:.,]", tok)
    if len(parts) == 2 and ":" in tok:
        h, m = parts
        hw = int_to_words(int(h))
        mi = int(m)
        if 0 <= mi < 10:
            return f"{hw} oh {int_to_words(mi)}"
        return f"{hw} {int_to_words(mi)}"
    if len(parts) == 2:
        return f"{int_to_words(int(parts[0]))} point " + " ".join(int_to_words(int(c)) for c in parts[1])
    if len(parts) > 2:
        return " ".join(int_to_words(int(p)) for p in parts)
    return int_to_words(int(parts[0]))


def normalise(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    for a, b in APOSTROPHES.items():
        text = text.replace(a, b)
    text = PUNCT_RE.sub(" ", text)
    text = text.replace("_", " ")
    tokens = [t.strip("'") for t in MULTISPACE_RE.sub(" ", text).strip().split(" ")]
    tokens = [t for t in tokens if t]
    out: list[str] = []
    for t in tokens:
        if re.fullmatch(r"\d+(?:[:.,]\d+)*", t):
            out.extend(digits_to_words(t).split())
        else:
            out.append(t)
    return out


def levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(ref: str, hyp: str) -> tuple[float, float, bool]:
    r, h = normalise(ref), normalise(hyp)
    edits = levenshtein(r, h)
    wer = edits / max(1, len(r))
    cer = levenshtein(list(" ".join(r)), list(" ".join(h))) / max(1, len(" ".join(r)))
    return wer, cer, r == h


# --------------------------------------------------------------------- configs

@dataclass
class Config:
    name: str
    model: str
    manifest: str
    args: list[str] = field(default_factory=list)
    repeat: int = 1
    warmup: int = 0

    def key(self, model_path: Path, manifest_path: Path) -> str:
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(str(model_path.stat().st_mtime_ns).encode())
        h.update(str(model_path.stat().st_size).encode())
        h.update(str(manifest_path.stat().st_mtime_ns).encode())
        h.update(manifest_path.read_bytes())
        h.update(" ".join(self.args).encode())
        h.update(f"{self.repeat}/{self.warmup}".encode())
        h.update(str(HARNESS.stat().st_mtime_ns).encode())
        # Audio files can change without touching the manifest.
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            p = Path(cols[1])
            if not p.is_absolute():
                p = BUILD / p
            if p.exists():
                st = p.stat()
                h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()[:16]


def model(name: str) -> str:
    return str(MODELS / name)


def en_configs() -> list[Config]:
    base = model("voice-input-english-244.bin")
    m = "corpus/en.tsv"
    noisy = "corpus/en_all.tsv"
    common = ["--min-audio-ctx", "160", "--audio-ctx-pad", "32"]

    return [
        Config("baseline", base, noisy, ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
        Config("greedy", base, noisy, ["--beam", "0", "--audio-ctx", "auto", *common], repeat=1),
        Config("beam2", base, noisy, ["--beam", "2", "--audio-ctx", "auto", *common], repeat=1),
        Config("beam3", base, noisy, ["--beam", "3", "--audio-ctx", "auto", *common], repeat=1),
        Config("ctxpad8", base, noisy, ["--beam", "5", "--audio-ctx", "auto",
                                        "--min-audio-ctx", "160", "--audio-ctx-pad", "8"], repeat=1),
        Config("ctxmin128", base, noisy, ["--beam", "5", "--audio-ctx", "auto",
                                          "--min-audio-ctx", "128", "--audio-ctx-pad", "32"], repeat=1),
        Config("ctxmin112", base, noisy, ["--beam", "5", "--audio-ctx", "auto",
                                          "--min-audio-ctx", "112", "--audio-ctx-pad", "32"], repeat=1),
        Config("ctxmin96", base, noisy, ["--beam", "5", "--audio-ctx", "auto",
                                         "--min-audio-ctx", "96", "--audio-ctx-pad", "32"], repeat=1),
        Config("ctx112_pad8", base, noisy, ["--beam", "5", "--audio-ctx", "auto",
                                            "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("greedy_ctx112_pad8", base, noisy, ["--beam", "0", "--audio-ctx", "auto",
                                                   "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("beam3_ctx112_pad8", base, noisy, ["--beam", "3", "--audio-ctx", "auto",
                                                  "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("trim55", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-55", *common], repeat=1),
        Config("trim40", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-40", *common], repeat=1),
        Config("trim35", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-35", *common], repeat=1),
        Config("greedy_trim40", base, noisy, ["--beam", "0", "--audio-ctx", "auto",
                                             "--trim-silence-db", "-40", *common], repeat=1),
        Config("q5_k", model("voice-input-english-244-q5_k.bin"), noisy,
               ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
        Config("q5_1", model("voice-input-english-244-q5_1.bin"), noisy,
               ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
        Config("q4_k", model("voice-input-english-244-q4_k.bin"), noisy,
               ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
        Config("threads1", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--threads", "1", *common], repeat=1),
        Config("threads2", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--threads", "2", *common], repeat=1),
        Config("threads8", base, noisy, ["--beam", "5", "--audio-ctx", "auto", "--threads", "8", *common], repeat=1),
        Config("q6_k", model("voice-input-english-244-q6_k.bin"), noisy,
               ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
        Config("q5_1", model("voice-input-english-244-q5_1.bin"), noisy,
               ["--beam", "5", "--audio-ctx", "auto", *common], repeat=1),
    ]


def en_libri_configs() -> list[Config]:
    base = model("voice-input-english-244.bin")
    m = "corpus/en_libri.tsv"
    return [
        Config("baseline", base, m, ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
        Config("greedy", base, m, ["--beam", "0", "--audio-ctx", "auto"], repeat=1),
        Config("beam2", base, m, ["--beam", "2", "--audio-ctx", "auto"], repeat=1),
        Config("beam3", base, m, ["--beam", "3", "--audio-ctx", "auto"], repeat=1),
        Config("ctxpad8", base, m, ["--beam", "5", "--audio-ctx", "auto", "--audio-ctx-pad", "8"], repeat=1),
        Config("ctxmin112", base, m, ["--beam", "5", "--audio-ctx", "auto", "--min-audio-ctx", "112"], repeat=1),
        Config("ctx112_pad8", base, m, ["--beam", "5", "--audio-ctx", "auto",
                                        "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("beam3_ctx112_pad8", base, m, ["--beam", "3", "--audio-ctx", "auto",
                                              "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("greedy_ctx112_pad8", base, m, ["--beam", "0", "--audio-ctx", "auto",
                                               "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("trim40", base, m, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-40"], repeat=1),
        Config("trim55", base, m, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-55"], repeat=1),
        Config("q5_k", model("voice-input-english-244-q5_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
        Config("q4_k", model("voice-input-english-244-q4_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
        Config("q4_k_ctx112_pad8", model("voice-input-english-244-q4_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto",
                "--min-audio-ctx", "112", "--audio-ctx-pad", "8"], repeat=1),
        Config("q6_k", model("voice-input-english-244-q6_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
        Config("q5_1", model("voice-input-english-244-q5_1.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
    ]


def en_final_configs(manifest: str) -> list[Config]:
    """Combinations of the individually promising knobs."""
    base = model("voice-input-english-244.bin")
    ctx = ["--min-audio-ctx", "112", "--audio-ctx-pad", "8"]
    return [
        Config("baseline", base, manifest, ["--beam", "5", "--audio-ctx", "auto"], repeat=1),
        Config("beam3_ctx", base, manifest, ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("greedy_ctx", base, manifest, ["--beam", "0", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q4_k_beam3_ctx", model("voice-input-english-244-q4_k.bin"), manifest,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q5_1_beam3_ctx", model("voice-input-english-244-q5_1.bin"), manifest,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q6_k_beam3_ctx", model("voice-input-english-244-q6_k.bin"), manifest,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q4_k_beam3", model("voice-input-english-244-q4_k.bin"), manifest,
               ["--beam", "3", "--audio-ctx", "auto"], repeat=1),
        Config("q5_1_beam3", model("voice-input-english-244-q5_1.bin"), manifest,
               ["--beam", "3", "--audio-ctx", "auto"], repeat=1),
        Config("threads1", base, manifest, ["--beam", "5", "--audio-ctx", "auto", "--threads", "1"], repeat=1),
        Config("threads2", base, manifest, ["--beam", "5", "--audio-ctx", "auto", "--threads", "2"], repeat=1),
        Config("threads8", base, manifest, ["--beam", "5", "--audio-ctx", "auto", "--threads", "8"], repeat=1),
    ]


def ml_fleurs_configs() -> list[Config]:
    base = model("voice-input-multilingual-244.bin")
    m = "corpus/ml_fleurs.tsv"
    common = ["--beam", "5", "--audio-ctx", "auto", "--language", "per-clip"]
    ctx = ["--min-audio-ctx", "112", "--audio-ctx-pad", "8", "--language", "per-clip"]
    return [
        Config("baseline", base, m, common, repeat=1),
        Config("beam3", base, m, ["--beam", "3", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("greedy", base, m, ["--beam", "0", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("ctx112_pad8", base, m, ["--beam", "5", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("beam3_ctx112_pad8", base, m, ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("greedy_ctx112_pad8", base, m, ["--beam", "0", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("auto_detect", base, m, ["--beam", "5", "--audio-ctx", "auto", "--language", "auto"], repeat=1),
        Config("q5_k", model("voice-input-multilingual-244-q5_k.bin"), m,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q6_k", model("voice-input-multilingual-244-q6_k.bin"), m,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
        Config("q4_k", model("voice-input-multilingual-244-q4_k.bin"), m,
               ["--beam", "3", "--audio-ctx", "auto", *ctx], repeat=1),
    ]


def ml_configs() -> list[Config]:
    base = model("voice-input-multilingual-244.bin")
    m = "corpus/ml.tsv"
    common = ["--beam", "5", "--audio-ctx", "auto", "--language", "per-clip"]
    return [
        Config("baseline", base, m, common, repeat=1),
        Config("greedy", base, m, ["--beam", "0", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("beam2", base, m, ["--beam", "2", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("beam3", base, m, ["--beam", "3", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("ctxpad8", base, m, ["--beam", "5", "--audio-ctx", "auto", "--audio-ctx-pad", "8", "--language", "per-clip"], repeat=1),
        Config("ctxmin112", base, m, ["--beam", "5", "--audio-ctx", "auto", "--min-audio-ctx", "112", "--language", "per-clip"], repeat=1),
        Config("ctx112_pad8", base, m, ["--beam", "5", "--audio-ctx", "auto",
                                        "--min-audio-ctx", "112", "--audio-ctx-pad", "8", "--language", "per-clip"], repeat=1),
        Config("greedy_ctx112_pad8", base, m, ["--beam", "0", "--audio-ctx", "auto",
                                               "--min-audio-ctx", "112", "--audio-ctx-pad", "8", "--language", "per-clip"], repeat=1),
        Config("beam3_ctx112_pad8", base, m, ["--beam", "3", "--audio-ctx", "auto",
                                              "--min-audio-ctx", "112", "--audio-ctx-pad", "8", "--language", "per-clip"], repeat=1),
        Config("trim55", base, m, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-55", "--language", "per-clip"], repeat=1),
        Config("trim40", base, m, ["--beam", "5", "--audio-ctx", "auto", "--trim-silence-db", "-40", "--language", "per-clip"], repeat=1),
        Config("auto_detect", base, m, ["--beam", "5", "--audio-ctx", "auto", "--language", "auto"], repeat=1),
        Config("q5_k", model("voice-input-multilingual-244-q5_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("q4_k", model("voice-input-multilingual-244-q4_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
        Config("q4_k_ctx112_pad8", model("voice-input-multilingual-244-q4_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto",
                "--min-audio-ctx", "112", "--audio-ctx-pad", "8", "--language", "per-clip"], repeat=1),
        Config("q6_k", model("voice-input-multilingual-244-q6_k.bin"), m,
               ["--beam", "5", "--audio-ctx", "auto", "--language", "per-clip"], repeat=1),
    ]


def ml_language_configs() -> list[Config]:
    """Multilingual model, language forced per clip from the manifest id."""
    base = model("voice-input-multilingual-244.bin")
    out: list[Config] = []
    for beam in (5, 0):
        for lang in ("es", "de", "fr", "it", "pt", "ru", "nl", "pl", "tr"):
            manifest = CORPUS / f"ml_{lang}.tsv"
            if manifest.exists():
                out.append(Config(f"{lang}_beam{beam}", base, str(manifest),
                                  ["--beam", str(beam), "--audio-ctx", "auto",
                                   "--language", lang], repeat=1))
    return out


# ------------------------------------------------------------------- execution

def run_config(cfg: Config, no_cache: bool = False) -> dict:
    model_path = Path(cfg.model)
    if not model_path.is_absolute():
        model_path = BUILD / model_path
    manifest_path = Path(cfg.manifest)
    if not manifest_path.is_absolute():
        manifest_path = BUILD / manifest_path
    if not model_path.exists():
        return {"config": cfg.name, "error": f"missing model {model_path}"}
    if not manifest_path.exists():
        return {"config": cfg.name, "error": f"missing manifest {manifest_path}"}

    out_dir = RESULTS / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{cfg.name}-{cfg.key(model_path, manifest_path)}.jsonl"

    if no_cache and cache.exists():
        cache.unlink()
    if not cache.exists():
        cmd = [
            str(HARNESS), "--model", str(model_path), "--manifest", str(manifest_path),
            "--warmup", str(cfg.warmup), "--repeat", str(cfg.repeat),
            *cfg.args,
        ]
        t0 = time.time()
        with cache.open("wb") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            return {"config": cfg.name, "error": proc.stderr.decode()[-2000:], "wall_s": time.time() - t0}

    rows = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    if not rows:
        return {"config": cfg.name, "error": "no results"}

    per_clip = []
    for r in rows:
        ref_tokens = normalise(r.get("reference", ""))
        hyp_tokens = normalise(r.get("text", ""))
        edits = levenshtein(ref_tokens, hyp_tokens)
        wer = edits / max(1, len(ref_tokens))
        cer = levenshtein(list(" ".join(ref_tokens)), list(" ".join(hyp_tokens))) / max(1, len(" ".join(ref_tokens)))
        per_clip.append({
            "id": r["id"], "wer": wer, "cer": cer, "exact": ref_tokens == hyp_tokens,
            "edits": edits, "ref_words": len(ref_tokens),
            "ref": r.get("reference", ""), "hyp": r.get("text", ""),
            "duration_s": r.get("duration_s", 0.0),
            "median_ms": r.get("median_ms", 0.0), "rtf": r.get("rtf", 0.0),
            "avg_token_p": r.get("avg_token_p", 0.0),
            "audio_ctx": r.get("audio_ctx", 0),
            "language": r.get("language", ""),
            "rss_kb": r.get("rss_after_load_kb", 0),
            "peak_rss_kb": r.get("peak_rss_kb", 0),
        })

    ref_words = sum(x["ref_words"] for x in per_clip)
    edits = sum(x["edits"] for x in per_clip)
    total_audio = sum(x["duration_s"] for x in per_clip)

    def group_of(cid: str) -> str:
        if cid.startswith("en_"):
            return cid.split("_")[1]
        if cid.startswith("ls_"):
            return "librispeech"
        if cid.startswith("ml_") or cid.startswith("mlf_"):
            return cid.split("_")[1]
        return "other"

    groups: dict[str, dict] = {}
    for x in per_clip:
        g = groups.setdefault(group_of(x["id"]), {"n": 0, "ref_words": 0, "edits": 0})
        g["n"] += 1
        g["ref_words"] += x["ref_words"]
        g["edits"] += x["edits"]
    for g in groups.values():
        g["wer"] = g["edits"] / max(1, g["ref_words"])

    return {
        "config": cfg.name,
        "n": len(per_clip),
        "wer": edits / max(1, ref_words),
        "wer_mean": statistics.mean(x["wer"] for x in per_clip),
        "wer_median": statistics.median(x["wer"] for x in per_clip),
        "cer": statistics.mean(x["cer"] for x in per_clip),
        "exact": statistics.mean(1.0 if x["exact"] else 0.0 for x in per_clip),
        "rtf_median": statistics.median(x["rtf"] for x in per_clip),
        "rtf_mean": statistics.mean(x["rtf"] for x in per_clip),
        "total_ms": sum(x["median_ms"] for x in per_clip),
        "total_audio_s": total_audio,
        "avg_ctx": statistics.mean(x["audio_ctx"] for x in per_clip),
        "avg_token_p": statistics.mean(x["avg_token_p"] for x in per_clip),
        "model_mb": model_path.stat().st_size / 1048576.0,
        "rss_mb": statistics.median(x["rss_kb"] for x in per_clip) / 1024.0,
        "peak_rss_mb": max(x["peak_rss_kb"] for x in per_clip) / 1024.0,
        "groups": groups,
        "per_clip": per_clip,
        "cache": str(cache),
    }


def write_report(results: list[dict], suite: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))

    lines = [f"# Voice input benchmark: {suite}", "",
             f"Harness: `{HARNESS}`", "",
             "| config | n | WER | CER | exact | RTF | avg ctx | token p | model MB | peak RSS MB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['config']} | | error | | | | | | | |")
            continue
        lines.append(
            f"| {r['config']} | {r['n']} | {r['wer']*100:.2f}% | {r['cer']*100:.2f}% | "
            f"{r['exact']*100:.1f}% | {r['rtf_median']:.2f} | {r['avg_ctx']:.0f} | "
            f"{r['avg_token_p']:.3f} | {r['model_mb']:.0f} | {r['peak_rss_mb']:.0f} |")
    lines.append("")
    lines.append("## Per-group WER")
    lines.append("")
    groups = sorted({g for r in results if "groups" in r for g in r["groups"]})
    if groups:
        lines.append("| config | " + " | ".join(groups) + " |")
        lines.append("|---|" + "---:|" * len(groups))
        for r in results:
            if "error" in r:
                continue
            cells = []
            for g in groups:
                v = r.get("groups", {}).get(g)
                cells.append(f"{v['wer']*100:.2f}%" if v else "")
            lines.append(f"| {r['config']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("WER is corpus-level (total edits / total reference words). "
                 "RTF = median runtime / audio duration; lower is faster.")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["en", "en-libri", "en-final", "en-libri-final", "ml", "ml-fleurs", "ml-lang"], default="en")
    ap.add_argument("--only", help="comma-separated config names")
    ap.add_argument("--configs", help="JSON file with a list of config objects")
    ap.add_argument("--out", help="output directory (default results/<timestamp>-<suite>)")
    ap.add_argument("--harness", help="path to the harness binary")
    ap.add_argument("--no-cache", action="store_true", help="re-run instead of reusing cached JSONL")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    global HARNESS
    if args.harness:
        HARNESS = Path(args.harness)

    if args.configs:
        raw = json.loads(Path(args.configs).read_text())
        configs = [Config(**c) for c in raw]
    elif args.suite == "en":
        configs = en_configs()
    elif args.suite == "en-libri":
        configs = en_libri_configs()
    elif args.suite == "en-final":
        configs = en_final_configs("corpus/en_all.tsv")
    elif args.suite == "en-libri-final":
        configs = en_final_configs("corpus/en_libri.tsv")
    elif args.suite == "ml":
        configs = ml_configs()
    elif args.suite == "ml-fleurs":
        configs = ml_fleurs_configs()
    else:
        configs = ml_language_configs()

    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        configs = [c for c in configs if c.name in wanted]
        missing = wanted - {c.name for c in configs}
        if missing:
            sys.exit(f"unknown config(s): {', '.join(sorted(missing))}")

    if args.list:
        for c in configs:
            print(c.name, c.model, c.manifest, " ".join(c.args))
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else (RESULTS / f"{stamp}-{args.suite}")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {cfg.name} ...", flush=True)
        t0 = time.time()
        r = run_config(cfg, no_cache=args.no_cache)
        r["wall_s"] = time.time() - t0
        results.append(r)
        if "error" in r:
            print(f"    ERROR: {r['error'][:300]}", flush=True)
        else:
            print(f"    WER {r['wer']*100:.2f}%  RTF {r['rtf_median']:.2f}  "
                  f"ctx {r['avg_ctx']:.0f}  peak {r['peak_rss_mb']:.0f} MB  "
                  f"({r['wall_s']:.1f}s)", flush=True)

    path = write_report(results, args.suite, out_dir)
    print(f"\nreport: {path}")
    for r in results:
        if "error" not in r:
            print(f"{r['config']:16s} WER {r['wer']*100:6.2f}%  "
                  f"RTF {r['rtf_median']:5.2f}  ctx {r['avg_ctx']:5.0f}  "
                  f"peak {r['peak_rss_mb']:5.0f} MB")


if __name__ == "__main__":
    main()
