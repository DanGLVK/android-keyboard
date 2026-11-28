# Voice-input benchmark harness

Host-side and on-device harness for the FUTO Keyboard Whisper models. It
mirrors the inference parameters in
`native/jni/org_futo_voiceinput_WhisperGGML.cpp` and scores a manifest of WAV
files with WER/CER, latency, RTF, and RSS. The same harness can be cross-built
for arm64 and driven over adb to measure real phone timings.

Everything here is test tooling; it is not part of the Android build.

## Models

| model | URL | size | architecture |
|---|---|---:|---|
| English | https://keyboard.futo.org/voice-input-english-244.bin | 253 MiB | Whisper small, 12/12 layers, 768 state, Q8_0 |
| Multilingual | https://keyboard.futo.org/voice-input-multilingual-244.bin | 253 MiB | Whisper small, 12/12 layers, 768 state, 51865 vocab, Q8_0 |

Download them into `build/voice-input-harness/models/` (the whole `build/`
tree is gitignored):

```sh
mkdir -p build/voice-input-harness/models
curl -L -o build/voice-input-harness/models/voice-input-english-244.bin \
  https://keyboard.futo.org/voice-input-english-244.bin
curl -L -o build/voice-input-harness/models/voice-input-multilingual-244.bin \
  https://keyboard.futo.org/voice-input-multilingual-244.bin
```

## Build

Two builds are useful:

```sh
# Portable build: comparable to an Android build without extra ISA flags.
cmake -S tools/voice-input-harness -B build/voice-input-harness/cmake \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build/voice-input-harness/cmake -j"$(nproc)"

# Native build: enables AVX2/FMA/F16C on x86 and is what run_bench.py uses
# by default.  Absolute numbers are desktop CPU numbers; relative differences
# for beam/context/trim carry over to ARM, absolute RTF does not.
cmake -S tools/voice-input-harness -B build/voice-input-harness/cmake-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS='-march=native' -DCMAKE_CXX_FLAGS='-march=native'
cmake --build build/voice-input-harness/cmake-native -j"$(nproc)"
```

Binaries:

* `build/voice-input-harness/cmake/voice-input-harness` — current backend
  (`native/jni/whisper`, whisper.cpp v1.7.6 + CPU ggml)
* `build/voice-input-harness/cmake/voice-input-harness-legacy` — previous
  backend (`native/jni/src/ggml/whisper.cpp`) for A/B comparisons
* `build/voice-input-harness/cmake/requantize`

## Quick run

```sh
H=build/voice-input-harness/cmake-native/voice-input-harness
M=build/voice-input-harness/models

# One file, app defaults (beam 5, app audio_ctx, English):
$H --model $M/voice-input-english-244.bin --wav some.wav --beam 5 --audio-ctx auto

# A manifest, writing JSONL:
$H --model $M/voice-input-multilingual-244.bin \
   --manifest build/voice-input-harness/corpus/ml.tsv \
   --language per-clip --repeat 1 --warmup 0
```

`--audio-ctx auto` uses the app formula
`max(160, min(1500, ceil(n_samples / 320) + 32))`. `--min-audio-ctx` and
`--audio-ctx-pad` override its two constants. `--trim-silence-db -40` trims
leading/trailing silence before inference (100 ms pad by default).

Manifest format (TSV, one clip per line):

```
# id	wav	reference	language
clip1	corpus/audio/clip1.wav	Hello world	en
```

The language column is only read with `--language per-clip`.

## Corpus

`gen_corpus.py` builds ~200 deterministic TTS clips:

* English: Piper `lessac`/`alan`/`ryan` (US/UK, male/female), plus espeak-ng
  for deliberately different prosody.
* English categories: isolated words, short sentences, tricky words,
  numbers/times, long 15–25 s dictation.
* Noise variants: white noise at 20 dB and 10 dB SNR, and a 300–3400 Hz
  telephone band.
* Multilingual: es (`espeak`), de, fr, it, pt, ru, nl (Piper), pl, tr, plus the
  English sentences through the multilingual checkpoint.
* All clips are 16 kHz mono PCM16, peak-normalised to -3 dBFS, and have 250 ms
  of silence at each end (Whisper returns empty text for isolated words without
  a little leading silence).
```sh
python3 tools/voice-input-harness/gen_corpus.py          # reuse existing WAVs
python3 tools/voice-input-harness/gen_corpus.py --force  # regenerate
```

Piper is downloaded separately; see `gen_corpus.py` for the expected
`build/voice-input-harness/tools/piper/` layout. The 2023 Piper binary cannot
phonemise several newer voice configs (multi-codepoint IPA), so those languages
use espeak-ng.

`gen_libri.py` adds real human speech from LibriSpeech dev-clean (33–120
clips), which is a better accuracy check than synthetic prosody:

```sh
curl -L -o build/voice-input-harness/data/dev-clean.tar.gz \
  https://www.openslr.org/resources/12/dev-clean.tar.gz
tar xzf build/voice-input-harness/data/dev-clean.tar.gz \
  -C build/voice-input-harness/data
python3 tools/voice-input-harness/gen_libri.py --limit 120
```

For multilingual real speech, `gen_fleurs.py` uses the FLEURS dev splits
(9 languages). Download each language's `audio/dev.tar.gz` and `dev.tsv` into
`build/voice-input-harness/data/fleurs/<lang>/`, then:

```sh
python3 tools/voice-input-harness/gen_fleurs.py --per-lang 8
```

This writes `corpus/ml_fleurs.tsv` (72 clips) and per-language manifests.
FLEURS is real human speech, unlike the espeak multilingual fallback in
`gen_corpus.py`, and gives much more meaningful WER numbers.

## Runner

```sh
python3 tools/voice-input-harness/run_bench.py --suite en-libri
python3 tools/voice-input-harness/run_bench.py --suite en
python3 tools/voice-input-harness/run_bench.py --suite ml
python3 tools/voice-input-harness/run_bench.py --suite ml-fleurs
python3 tools/voice-input-harness/run_bench.py --suite ml-lang
```

`run_bench.py` has the variant list in `en_configs()` / `en_libri_configs()` /
`ml_configs()`. Results are cached per config + model mtime + manifest +
audio mtimes, under `build/voice-input-harness/results/raw/`. A Markdown
table and full per-clip JSON are written to the `--out` directory.

Metrics:

* **WER** is corpus-level: total word edits / total reference words, after
  Unicode NFKC, case folding, punctuation removal, and digit→word
  normalisation (`9:30` and `nine thirty` both become `nine thirty`).
* **CER** is the same on characters.
* **RTF** is median runtime / audio duration. Below 1.0 is faster than
  real time.
* **peak RSS** is the harness's `VmHWM`; ~253 MB of that is the Q8_0 model.

## Android device benchmarks

`run_adb_threads.py` cross-builds the harness with the NDK, pushes it (plus a
model and a subset of a manifest) to `/data/local/tmp`, runs a beam/thread
matrix, and pulls the JSONL results back:

```sh
export ANDROID_NDK_HOME=/path/to/android-ndk   # or pass --ndk
python3 tools/voice-input-harness/run_adb_threads.py \
  --model dist/voice-input-q5/voice-input-english-244-q5_k.bin \
  --manifest build/voice-input-harness/corpus/en_libri.tsv \
  --clips 8 --threads 2,4,6,8 --beams 3 --repeat 2
```

The arm64 build defaults to `-march=armv8.2-a+dotprod`, matching the app.
Pass `--no-dotprod` to build a generic arm64 binary and measure the
difference:

```sh
python3 tools/voice-input-harness/run_adb_threads.py --no-dotprod \
  --threads 8 --beams 3 --clips 8 --repeat 2
```

Both variants get their own device directory and results directory under
`build/voice-input-harness-android-results/`; each run is stored in a
timestamped subdirectory (override with `--tag`). The script only creates the
device directory, pushes files, runs the harness, and pulls output; it does
not inspect device properties. WER is computed from the manifest references
when present. Extra harness options can be passed through directly:

```sh
# Fastest mode: greedy + trimmed audio context
python3 tools/voice-input-harness/run_adb_threads.py \
  --beams 0 --min-audio-ctx 112 --audio-ctx-pad 8 \
  --clips 5 --repeat 1 --threads 8
```

## Re-quantisation

The shipped checkpoints are already Q8_0. `requantize` can produce smaller
variants without going through a 1 GB F16 file:

```sh
R=build/voice-input-harness/cmake/requantize
$R models/voice-input-english-244.bin models/voice-input-english-244-q5_k.bin q5_k
$R models/voice-input-english-244.bin models/voice-input-english-244-q4_k.bin q4_k
```

It dequantises each tensor to F32 with ggml, re-quantises row by row, and
preserves the GGML container/tensor names. Supported targets: `q8_0`, `q6_k`,
`q5_k`, `q5_1`, `q5_0`, `q4_k`, `q4_1`, `q4_0`, `f16`.

Note: on x86 the quantised kernels are only fast when the binary is built with
`-march=native` (AVX2/FMA). Without it, q5/q4 inference is several times slower
than Q8_0 even though the file is smaller.
