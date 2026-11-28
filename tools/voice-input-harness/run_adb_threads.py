#!/usr/bin/env python3
"""Run thread-count benchmarks on a connected Android device over adb.

Builds the host harness for arm64 with the NDK, pushes it together with a
model and a subset of a corpus, runs a beam/thread matrix, and prints a
summary table. Two builds are supported so the effect of the ARMv8.2
dot-product kernels can be measured separately:

    ./run_adb_threads.py                      # dotprod build (matches the app)
    ./run_adb_threads.py --no-dotprod         # generic arm64 build

Device access is deliberately limited to creating the benchmark directory,
pushing files, executing the harness, and pulling its JSONL output. The
script does not inspect device properties.

Example:

    python3 tools/voice-input-harness/run_adb_threads.py \
        --model build/voice-input-harness/models/voice-input-english-244-q5_k.bin \
        --manifest build/voice-input-harness/corpus/en_libri.tsv \
        --clips 8 --threads 2,4,6,8 --beams 3 --repeat 2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import NoReturn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_bench import levenshtein, normalise  # noqa: E402


def die(msg: str) -> NoReturn:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def find_ndk(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    for env in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        value = os.environ.get(env)
        if value:
            return Path(value)
    sdk = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if sdk:
        ndks = [
            p for p in (Path(sdk) / "ndk").glob("*")
            if (p / "build" / "cmake" / "android.toolchain.cmake").exists()
        ]
        if ndks:
            def version_key(p: Path):
                return [int(x) if x.isdigit() else 0 for x in re.split(r"[.-]", p.name)]
            return sorted(ndks, key=version_key)[-1]
    die("could not find the NDK; pass --ndk")


def adb_run(serial: str | None, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["adb"] + (["-s", serial] if serial else []) + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if check and proc.returncode != 0:
        die(f"adb failed: {' '.join(shlex.quote(c) for c in cmd)}\n{proc.stdout}{proc.stderr}")
    return proc


def build_harness(ndk: Path, variant: str, dotprod: bool) -> Path:
    build_dir = REPO_ROOT / "build" / f"voice-input-harness-android-{variant}"
    configure = [
        "cmake", "-S", str(REPO_ROOT / "tools" / "voice-input-harness"),
        "-B", str(build_dir),
        f"-DCMAKE_TOOLCHAIN_FILE={ndk / 'build' / 'cmake' / 'android.toolchain.cmake'}",
        "-DANDROID_ABI=arm64-v8a",
        "-DANDROID_PLATFORM=android-24",
        "-DANDROID_STL=c++_static",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if dotprod:
        flags = "-march=armv8.2-a+dotprod -mtune=cortex-a76 -flto=thin"
        configure += [
            f"-DCMAKE_C_FLAGS={flags}",
            f"-DCMAKE_CXX_FLAGS={flags}",
            "-DCMAKE_EXE_LINKER_FLAGS=-flto=thin",
        ]
    print(f"[build] {variant}")
    subprocess.run(configure, check=True)
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "voice-input-harness", "-j"],
        check=True,
    )
    binary = build_dir / "voice-input-harness"
    if not binary.exists():
        die(f"build did not produce {binary}")
    return binary


def read_manifest(path: Path, limit: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 3:
                continue
            row = {"id": fields[0], "wav": fields[1], "reference": fields[2]}
            if len(fields) > 3 and fields[3]:
                row["language"] = fields[3]
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        die(f"no clips found in {path}")
    return rows


def resolve_wav(row: dict[str, str], manifest: Path) -> Path:
    wav = Path(row["wav"])
    if wav.is_absolute():
        return wav
    for base in (Path.cwd(), manifest.parent, manifest.parent.parent):
        candidate = (base / wav).resolve()
        if candidate.exists():
            return candidate
    die(f"cannot resolve {row['wav']} from {manifest}")


def push_file(serial: str | None, source: Path, remote: str) -> None:
    adb_run(serial, ["push", str(source), remote])


def run_config(
    serial: str | None,
    device_dir: str,
    beam: int,
    threads: int,
    language: str,
    repeat: int,
    warmup: int,
    extra_args: list[str],
    local_dir: Path,
) -> Path:
    remote_name = f"results-b{beam}-t{threads}.jsonl"
    harness_args = [
        "./voice-input-harness",
        "--model", "model.bin",
        "--manifest", "manifest.tsv",
        "--language", language,
        "--beam", str(beam),
        "--threads", str(threads),
        "--repeat", str(repeat),
        "--warmup", str(warmup),
        "--output", remote_name,
        *extra_args,
    ]
    command = f"cd {shlex.quote(device_dir)} && " + shlex.join(harness_args)
    proc = adb_run(serial, ["shell", command], check=False)
    if proc.returncode != 0:
        die(
            f"benchmark failed (beam={beam}, threads={threads})\n"
            f"{proc.stdout}{proc.stderr}"
        )
    local_path = local_dir / remote_name
    adb_run(serial, ["pull", f"{device_dir}/{remote_name}", str(local_path)])
    return local_path


def summarize(path: Path) -> dict[str, float]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        die(f"empty result file: {path}")
    total_ms = sum(float(r["median_ms"]) for r in records)
    total_audio_s = sum(float(r["duration_s"]) for r in records)

    edits = 0
    ref_words = 0
    for record in records:
        reference = normalise(record.get("reference", ""))
        hypothesis = normalise(record.get("text", ""))
        if reference:
            edits += levenshtein(reference, hypothesis)
            ref_words += len(reference)

    return {
        "clips": float(len(records)),
        "audio_s": total_audio_s,
        "total_ms": total_ms,
        "rtf": total_ms / (total_audio_s * 1000.0) if total_audio_s > 0 else 0.0,
        "wer": (edits / ref_words) if ref_words else None,
        "peak_mb": max(float(r["peak_rss_kb"]) for r in records) / 1024.0,
        "load_ms": float(records[0].get("load_ms", 0.0)),
    }


def print_table(results: list[dict], reference_threads: int) -> None:
    baseline = None
    for item in results:
        if item["threads"] == reference_threads:
            baseline = item
            break
    print()
    print("| beam | threads | clips | audio s | total s | RTF | WER | peak MB | vs max threads |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in sorted(results, key=lambda x: (x["beam"], x["threads"])):
        stats = item["stats"]
        delta = ""
        if baseline and item is not baseline:
            delta = f"{(stats['rtf'] / baseline['stats']['rtf'] - 1.0) * 100:+.1f}%"
        elif item is baseline:
            delta = "baseline"
        wer = "—" if stats["wer"] is None else f"{stats['wer'] * 100:.2f}%"
        print(
            f"| {item['beam']} | {item['threads']} | {stats['clips']:.0f} | "
            f"{stats['audio_s']:.1f} | {stats['total_ms'] / 1000.0:.2f} | "
            f"{stats['rtf']:.3f} | {wer} | {stats['peak_mb']:.0f} | {delta} |"
        )
    print()
    print(f"RTF is total median inference time / total audio duration. "
          f"Reference is {reference_threads} threads (app default on this device).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--serial", help="adb serial (default: the only connected device)")
    parser.add_argument("--ndk", help="NDK root (default: ANDROID_NDK_HOME or newest under ANDROID_HOME/ndk)")
    parser.add_argument("--model", default="dist/voice-input-q5/voice-input-english-244-q5_k.bin",
                        help="model file to push (default: English Q5_K)")
    parser.add_argument("--manifest", default="build/voice-input-harness/corpus/en_libri.tsv",
                        help="corpus manifest (default: generated LibriSpeech manifest)")
    parser.add_argument("--clips", type=int, default=8, help="clips to use, 0 = all (default: 8)")
    parser.add_argument("--threads", default="2,4,6,8", help="comma-separated thread counts")
    parser.add_argument("--beams", default="3", help="comma-separated beam widths")
    parser.add_argument("--language", default="en", help="harness --language value (default: en)")
    parser.add_argument("--min-audio-ctx", type=int, help="harness --min-audio-ctx (app default: 160)")
    parser.add_argument("--audio-ctx-pad", type=int, help="harness --audio-ctx-pad (app default: 32)")
    parser.add_argument("--audio-ctx", help="harness --audio-ctx (auto, full, or a frame count)")
    parser.add_argument("--extra-arg", action="append", default=[], help="extra harness argument (repeatable)")
    parser.add_argument("--repeat", type=int, default=2, help="measured runs per clip (default: 2)")
    parser.add_argument("--warmup", type=int, default=1, help="discarded runs per clip (default: 1)")
    parser.add_argument("--no-dotprod", action="store_true",
                        help="build without -march=armv8.2-a+dotprod for comparison")
    parser.add_argument("--device-dir", help="device working directory (default: /data/local/tmp/voice-input-bench[-generic])")
    parser.add_argument("--tag", help="results subdirectory name (default: timestamp)")
    parser.add_argument("--skip-build", action="store_true", help="reuse the existing harness binary")
    args = parser.parse_args()

    variant = "generic" if args.no_dotprod else "dotprod"
    device_dir = args.device_dir or f"/data/local/tmp/voice-input-bench-{variant}"
    tag = args.tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    local_dir = REPO_ROOT / "build" / "voice-input-harness-android-results" / variant / tag
    local_dir.mkdir(parents=True, exist_ok=True)

    model = Path(args.model).expanduser()
    manifest = Path(args.manifest).expanduser()
    if not model.is_file():
        die(f"model not found: {model}")
    if not manifest.is_file():
        die(f"manifest not found: {manifest}")

    ndk = find_ndk(args.ndk)
    binary = REPO_ROOT / "build" / f"voice-input-harness-android-{variant}" / "voice-input-harness"
    if not args.skip_build:
        binary = build_harness(ndk, variant, dotprod=not args.no_dotprod)
    elif not binary.exists():
        die(f"{binary} does not exist; run without --skip-build first")

    threads = [int(x) for x in args.threads.split(",") if x.strip()]
    beams = [int(x) for x in args.beams.split(",") if x.strip()]
    if not threads or not beams:
        die("--threads and --beams must not be empty")

    extra_args = list(args.extra_arg)
    if args.min_audio_ctx is not None:
        extra_args += ["--min-audio-ctx", str(args.min_audio_ctx)]
    if args.audio_ctx_pad is not None:
        extra_args += ["--audio-ctx-pad", str(args.audio_ctx_pad)]
    if args.audio_ctx is not None:
        extra_args += ["--audio-ctx", args.audio_ctx]

    rows = read_manifest(manifest, args.clips)
    wavs = [(row, resolve_wav(row, manifest)) for row in rows]

    print(f"[device] {device_dir}")
    print(f"[results] {local_dir}")
    adb_run(args.serial, ["shell", f"mkdir -p {shlex.quote(device_dir + '/audio')}"])
    push_file(args.serial, binary, f"{device_dir}/voice-input-harness")
    adb_run(args.serial, ["shell", f"chmod 755 {shlex.quote(device_dir + '/voice-input-harness')}"])
    push_file(args.serial, model, f"{device_dir}/model.bin")

    device_manifest = ["# id\twav\treference"]
    for row, wav in wavs:
        remote_wav = f"audio/{wav.name}"
        push_file(args.serial, wav, f"{device_dir}/{remote_wav}")
        line = f"{row['id']}\t{remote_wav}\t{row['reference']}"
        if row.get("language"):
            line += f"\t{row['language']}"
        device_manifest.append(line)
    manifest_path = local_dir / "manifest.tsv"
    manifest_path.write_text("\n".join(device_manifest) + "\n", encoding="utf-8")
    push_file(args.serial, manifest_path, f"{device_dir}/manifest.tsv")

    results = []
    for beam in beams:
        for thread_count in threads:
            print(f"[bench] beam={beam} threads={thread_count} clips={len(wavs)}", flush=True)
            path = run_config(
                args.serial, device_dir, beam, thread_count, args.language,
                args.repeat, args.warmup, extra_args, local_dir,
            )
            results.append({
                "beam": beam,
                "threads": thread_count,
                "stats": summarize(path),
            })

    print_table(results, reference_threads=max(threads))
    print(f"Raw JSONL and the device manifest are in {local_dir}")
    print(f"Files remain on the device in {device_dir}")


if __name__ == "__main__":
    main()
