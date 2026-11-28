# Voice-input benchmark (English + multilingual)

This is the fork-specific voice-input work: a host harness that mirrors
`org_futo_voiceinput_WhisperGGML.cpp`, a deterministic TTS corpus plus a
LibriSpeech real-speech subset, and a sweep of decoding/context/quantization
variants. Tooling lives in `tools/voice-input-harness/`; this file records the
results and the decision behind the app change.

## TL;DR

* The shipped checkpoints are already **Whisper small, Q8_0**, 253 MiB
  (12/12 layers, 768 state, 1500-frame audio context).
* **Beam 3 instead of beam 5** produced *identical* WER on both English
  corpora and cut runtime 16–22%. FLEURS multilingual speech was 0.37 pp worse
  with beam 3, so the app uses beam 3 **only when all requested languages are
  English** and keeps beam 5 for other languages (see `decodingModeFor` in
  `MultiModelRunner.kt`).
* The selected compact variant is **Q5_K**: 167 MiB per model, ~85 MB lower
  peak RSS, English +0.09 pp, FLEURS 10.81% vs 11.00% (no measurable loss).
  Ready-to-import files are in `dist/voice-input-q5/`.
* **q4_k + beam3 + the context trim** cut peak RSS by ~120 MB and runtime by
  ~35% on English, but was +1.94 pp on FLEURS multilingual (significant).
  Use it only for English-only deployments, if at all. **q6_k + beam3 +
  context trim** cuts ~61 MB and ~18% English runtime at +0.18 pp FLEURS; it is
  the safer optional compact model.
* **Silence trimming is rejected**: it damages quiet phonemes (+1.5–2.5 pp
  WER) and saves little.
* Beam 2 is rejected (worse on real speech); greedy is faster but loses
  ~0.3 pp on real speech, so it is not the default.
* **Whisper backend v1.7.6 (CPU)** is **26–27% faster** than the previous
  backend at the same Q5_K/beam 3 settings. Short-clip peak RSS is unchanged
  (281 vs 279 MB); a 30.6 s recording rises from 370 to 492 MB because v1.7.6
  uses the full attention matrix instead of the old always-on flash path.
* With the old backend, thread count made no reliable difference; with v1.7.6
  the encoder scales to all 8 CPUs, and 8 threads is the fastest policy on the
  Snapdragon 730.

## Corpora

| corpus | clips | words | source |
|---|---:|---:|---|
| LibriSpeech dev-clean subset | 97 | 1,537 | real human read speech |
| TTS English | 125 | 916 | Piper (US/UK/high-quality) + espeak-ng, words/phrases/numbers/long dictation, noise 20/10 dB, telephone band |
| FLEURS dev subset | 72 | 1,082 | real human speech, 9 languages (es, de, fr, it, pt, ru, nl, pl, tr) |

All audio is 16 kHz mono PCM16, peak-normalised to −3 dBFS, with 250 ms of
leading/trailing silence. (Whisper returns empty text for isolated words
without a little leading silence.)

WER is corpus-level (total word edits / total reference words) after Unicode
NFKC, case folding, punctuation removal, and digit→word normalisation. CER is
the character equivalent.

## English results

Measured with the native (`-march=native`) build on a 4-core i5-4460. Absolute
RTF is desktop-specific; relative differences for beam/context carry over to
ARM. `ctx` is `min-audio-ctx=112, audio-ctx-pad=8`; baseline is the app's
current `160/32` formula.

| config | Libri WER | Libri RTF | TTS WER | TTS RTF | combined WER | combined RTF | model | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (beam5) | 3.77% | 0.41 | 2.73% | 0.37 | 3.38% | 0.40 | 252 MB | 388 MB |
| beam3 | **3.77%** | **0.32** | **2.73%** | **0.32** | **3.38%** | **0.32** | 252 MB | 384 MB |
| beam2 | 4.16% | 0.31 | 2.73% | 0.31 | 3.63% | 0.32 | 252 MB | 382 MB |
| greedy | 4.10% | 0.30 | 2.62% | 0.30 | 3.55% | 0.30 | 252 MB | 378 MB |
| ctx trim (beam5) | 3.90% | 0.34 | 2.73% | 0.32 | 3.47% | 0.34 | 252 MB | 386 MB |
| beam3 + ctx | 3.90% | 0.30 | 2.84% | 0.29 | 3.51% | 0.30 | 252 MB | 382 MB |
| greedy + ctx | 3.90% | 0.27 | 2.62% | 0.26 | 3.42% | 0.27 | 252 MB | 376 MB |
| q6_k + beam3 + ctx | 3.84% | 0.33 | 2.73% | 0.32 | 3.42% | 0.33 | 197 MB | 327 MB |
| q5_1 + beam3 + ctx | 3.97% | 0.36 | 2.62% | 0.35 | 3.47% | 0.36 | 181 MB | 311 MB |
| q4_k + beam3 + ctx | 3.64% | 0.25 | 3.06% | 0.24 | 3.42% | 0.26 | 139 MB | 270 MB |
| q4_k + beam3 | 4.16% | 0.27 | 3.38% | 0.27 | 3.87% | 0.28 | 139 MB | 271 MB |

Paired bootstrap (10k resamples over clips) on LibriSpeech:

| config | ΔWER vs baseline | 95% CI | ΔRTF | Δpeak |
|---|---:|---|---:|---:|
| q4_k + beam3 + ctx | −0.13 pp | [−0.52, +0.27] | −0.15 | −120 MB |
| q6_k + beam3 + ctx | +0.07 pp | [−0.20, +0.35] | −0.08 | −62 MB |
| beam3 + ctx | +0.13 pp | [−0.20, +0.54] | −0.11 | −7 MB |
| greedy + ctx | +0.13 pp | [−0.13, +0.50] | −0.14 | −12 MB |
| q5_1 + beam3 + ctx | +0.20 pp | [−0.14, +0.59] | −0.05 | −77 MB |

No English variant's WER change is statistically significant at 97 clips;
the context/quantization differences are at the level of a few words. The
speed and memory changes are large and consistent.

TTS groups show where differences come from: q4_k loses mostly on the
telephone-band and number/format clips; clean Piper speech and 20 dB noise are
unchanged. Per-clip data is in `build/voice-input-harness/results/`.

## Whisper backend version

The app was on whisper.cpp/ggml from November 2023 with FUTO patches. The
fork now builds **v1.7.6**'s CPU backend (`ggml-cpu`) as a separate
`libjni_whisper.so`; the transformer LM keeps the older ggml.

Measured on a Snapdragon 730 (2× Cortex-A76 + 6× Cortex-A55), Q5_K English,
beam 3, 8 threads, `tools/voice-input-harness`:

| Test | v1.5.1 | v1.7.6 | Delta |
|---|---:|---:|---:|
| 6 LibriSpeech clips, 28.8 s audio | 0.829 RTF | **0.612 RTF** | **−26%** |
| One 30.6 s mixed recording | 1.876 RTF | **1.361 RTF** | **−27%** |
| Peak RSS, short clips | 279 MB | 281 MB | +2 MB |
| Peak RSS, 30.6 s | 370 MB | 492 MB | +122 MB |
| Model load RSS | 200 MB | 187 MB | −13 MB |

Transcripts matched; the only difference on the mixed recording was a stray
quotation mark at a clip boundary in the old backend.

The 30.6 s peak is higher because v1.7.6's default attention keeps the full
matrix. Setting `flash_attn = true` reduces the 30 s peak to about 325 MB, but
runtime rises to RTF 2.88 (about 2.1× the old backend), so it is not enabled.

Why the new backend is faster on the same hardware:

| change | effect |
|---|---|
| `ggml-cpu` scheduler/thread pool | encoder now scales to 8 threads; old backend slowed down above 2 |
| Lazy KV-cache init | ~65 MB less resident at load; no zero-fill of caches |
| v1.7.6 kernels | `nrc`/repack paths and newer quantized-matmul scheduling |
| FUTO thread policy | 8 encoder threads, 1 decoder thread (callback must stay on the JNI thread) |

The harness builds both versions:

```sh
cmake --build build/voice-input-harness/cmake -j"$(nproc)" \
  --target voice-input-harness voice-input-harness-legacy
```

`voice-input-harness` is the current app backend; `voice-input-harness-legacy`
is the old one.

## Multilingual results

FLEURS dev subset (72 clips, 1,082 words, 9 languages), real human speech:

| config | WER | RTF | peak RSS |
|---|---:|---:|---:|
| baseline (beam5) | 11.00% | 0.37 | 381 MB |
| beam3 | 11.37% | 0.33 | 376 MB |
| greedy | 12.85% | 0.29 | 368 MB |
| ctx trim (beam5) | 11.00% | 0.35 | 380 MB |
| beam3 + ctx | 12.01% | 0.31 | 375 MB |
| greedy + ctx | 13.12% | 0.28 | 366 MB |
| q6_k (beam3+ctx) | 11.18% | 0.35 | 320 MB |
| q5_k (beam3+ctx) | 11.28% | 0.35 | 289 MB |
| q4_k (beam3+ctx) | 12.94% | 0.27 | 261 MB |
| language auto-detect | 11.83% | 0.37 | 379 MB |

Language detection was 71/72 correct (98.6%) on these clips; the app forces
the locale language, so this is informational.

Per-language WER (baseline → beam3 → q6_k → q4_k):

| lang | baseline | beam3 | q6_k | q4_k |
|---|---:|---:|---:|---:|
| es | 3.4% | 2.7% | 3.4% | 4.1% |
| pt | 4.3% | 6.0% | 6.0% | 7.7% |
| ru | 6.1% | 6.1% | 7.1% | 7.1% |
| it | 7.1% | 8.8% | 8.8% | 10.6% |
| de | 11.5% | 13.1% | 13.9% | 9.8% |
| fr | 11.6% | 11.6% | 11.6% | 13.6% |
| tr | 16.3% | 17.4% | 11.6% | 19.8% |
| nl | 19.0% | 19.7% | 19.7% | 25.4% |
| pl | 20.9% | 18.2% | 18.2% | 19.1% |

The multilingual deltas are noisy at 8 clips/language, but beam3 and q4_k are
directionally worse in aggregate; q6_k is close enough to be an optional
memory trade. q4_k's +1.94 pp has a bootstrap CI that excludes zero, so it is
not recommended as a multilingual default.

## Selected compact model (Q5_K)

`dist/voice-input-q5/` contains ready-to-import English and multilingual Q5_K
models, `SHA256SUMS`, and `models.json`:

| file | size | English WER | FLEURS WER | peak RSS |
|---|---:|---:|---:|---:|
| English Q5_K | 167 MiB | 3.47% vs 3.38% (+0.09 pp) | — | 294 MB vs 379 |
| Multilingual Q5_K | 167 MiB | — | 10.81% vs 11.00% (−0.18 pp) | 296 MB vs 381 |

Q5_K is a memory choice: on the x86 host it was 5–11% slower than Q8_0. The
import instructions (including the per-language import needed for the
multilingual file) are in `dist/voice-input-q5/README.md`.

## GPU backends (experiment, not enabled)

Test device: Snapdragon 730 / Adreno 618, Android 16, OpenCL 2.0,
Vulkan 1.1 (`android.hardware.vulkan.version=4198400`).

| backend | result |
|---|---|
| Vulkan | ggml-vulkan enumerates `Adreno 618`, but the driver reports `fp16: 0` (no 16-bit storage). whisper.cpp requires it and aborts with `Unsupported device`. |
| OpenCL (v1.7.6) | Device enumerates, fp16 is available, and the Q5_K kernels exist, but `whisper_init_state` segfaults after the conv buffer is created. Reproduced with Q5_K and Q8_0, Adreno kernels on/off, and OpenCL 2.0/3.0 targets. |
| OpenCL (upstream HEAD, 2026-11) | Same segfault during model load with Q5_K, Q8_0, and a 75 MB tiny f16 model, so it is not model-size or quant-type specific. |

An Android test app (`tools/whisper-gpu-test/`) then tried the emulator
approach: libadrenotools in the app process, hook libraries in
`nativeLibraryDir`, a Turnip driver in app-internal storage, and a
dynamically-dispatched ggml-vulkan build that does not preload the system
loader. The hook now fires and Turnip loads:

```
ggml_vulkan: 0 = Turnip Adreno (TM) 618 (turnip Mesa driver)
  | uma: 1 | fp16: 0 | warp size: 128 | shared memory: 32768 | int dot: 0
```

Both the a6xx v24.1.0 package and the generic v26 package report `fp16: 0`
(no `VK_KHR_16bit_storage`), so ggml-vulkan still aborts with
`Unsupported device`. The remaining blocker is the a6xx Turnip feature set,
not the AdrenoTools wiring.

The OpenCL failure likewise happens before inference (model
upload/scheduler setup), so it is a driver/backend incompatibility rather
than a slow-path result. No GPU backend is compiled into the keyboard app;
`whisper_context_params.use_gpu` stays `false`. The CPU v1.7.6 backend
remains the shipped path.

Reproduction used a standalone arm64 harness linked with either
`libggml-vulkan.a` or `libggml-opencl.a`, `use_gpu=true`, and the same Q5_K
model, plus the in-app test app. OpenCL needs the device's public
`/vendor/lib64/libOpenCL.so`; Vulkan needs a Vulkan 1.2 driver with 16-bit
storage.

## Rejected experiments

| experiment | result |
|---|---|
| trim silence (−40/−55 dB) | WER → 4.9–5.2% on TTS (+2.2–2.5 pp), words badly hurt |
| beam 2 | +0.39 pp on LibriSpeech (CI excludes zero) |
| greedy as default | +0.33 pp on LibriSpeech; fast-mode candidate only |
| `speed_up` clause | broken in this whisper.cpp snapshot (empty output) |
| thread count 1/2/8 (old backend) | WER same; RTF within run-to-run noise |
| q5_k | dominated by q6_k (worse size/accuracy/speed trade) |

## Applied change

`voiceinput-shared/.../whisper/MultiModelRunner.kt` now picks

* `DecodingMode.BeamSearch3` when every requested language is English,
* `DecodingMode.BeamSearch5` otherwise (including the language fallback).

The enum lives in `ggml/WhisperGGML.kt`. English-only voice input is 16–22%
faster with no measured WER change; multilingual input keeps the previous
decoder.

The context formula in `native/jni/org_futo_voiceinput_WhisperGGML.cpp` was
**not** changed: beam3 alone is the zero-regression English win. The `112/8`
context variant is available in the harness if a further ~5–10% is wanted
(English +0.13 pp, multilingual 0.00 pp).

## Reproduce

See `tools/voice-input-harness/README.md`. Short version:

```sh
# build native harness
cmake -S tools/voice-input-harness -B build/voice-input-harness/cmake-native \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS='-march=native' -DCMAKE_CXX_FLAGS='-march=native'
cmake --build build/voice-input-harness/cmake-native -j"$(nproc)"

# corpora
python3 tools/voice-input-harness/gen_corpus.py
python3 tools/voice-input-harness/gen_libri.py --limit 120

# sweeps
python3 tools/voice-input-harness/run_bench.py --suite en-libri-final
python3 tools/voice-input-harness/run_bench.py --suite en-final
python3 tools/voice-input-harness/run_bench.py --suite ml

# combined table + paired bootstrap
python3 tools/voice-input-harness/summarize.py \
  build/voice-input-harness/results/en-libri-final/summary.json \
  build/voice-input-harness/results/en-tts-final/summary.json
python3 tools/voice-input-harness/compare.py \
  build/voice-input-harness/results/en-libri-final/summary.json
```

Optional compact models (Q8_0 → Q4_K/Q6_K, no F16 detour):

```sh
R=build/voice-input-harness/cmake/requantize
$R models/voice-input-english-244.bin models/voice-input-english-244-q6_k.bin q6_k
$R models/voice-input-english-244.bin models/voice-input-english-244-q4_k.bin q4_k
```
