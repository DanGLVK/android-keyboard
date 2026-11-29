# FUTO Keyboard (unofficial fork)

> **Unofficial personal fork** of [FUTO Keyboard](https://github.com/futo-org/android-keyboard),
> maintained by [DanGLVK](https://github.com/DanGLVK). Not affiliated with or
> endorsed by FUTO. Distributed under the [FUTO Source First License 1.1-kb](LICENSE.md).

This fork is an experiment in optimizing the keyboard's CPU and memory
efficiency without changing functionality. All changes in this fork were made
primarily using **DeepSeek V4.1 Flash**, with local builds and benchmarks on
Waydroid and a phone.

## Changes in this fork

- **Lower idle memory:** smaller, lazily loaded transformer LM; no f32
  embedding copy; swipe, emoji and clipboard caches released when idle.
- **Faster voice input:** beam 3 for English by default; arm64 builds use
  ARMv8.2 dot-product kernels, `-O3`, thin LTO and `-mtune=cortex-a76`.
- **Upgraded Whisper backend:** whisper.cpp/ggml **v1.7.6** on CPU (new
  `ggml-cpu` scheduler and quantized matmul), built as a separate
  `libjni_whisper.so` so the transformer LM keeps its existing ggml. Combined
  with the Q5_K models and the decoding-speed setting, voice input is up to
  **~43% faster** than the previous backend on the same phone, with a model
  **86 MB smaller** and **85 MB less peak memory** (table below). GPU and
  Hexagon are **not** enabled.
- **Bundled pt-BR typing model:** a Brazilian Portuguese transformer
  (barddoo/futo-keyboard-ptbr, Q6_K, 40 MB) ships in the APK and is selected
  automatically for `pt`. Language keys are normalised to the base language, so
  models that declare `pt-BR` work for `pt` locales.
- **Language-model harness:** [`tools/lm-harness/`](tools/lm-harness/README.md)
  runs the shipped GGUF through the app's own prompt format, so suggestions can
  be measured and compared before shipping a model.
- **On-device finetuning works again:** the LoRA trainer is scheduled through
  WorkManager (charging + idle, every 20 h), keeps a backup and validates the
  trained file before swapping it in, and the typo generator now handles
  accented letters so pt-BR examples are generated correctly. Disabled by
  default; enable it under Predictive text.
- **New setting — Decoding speed:** *Balanced* (beam 3 for English, beam 5
  otherwise), *Fast* (beam 3 everywhere) and *Fastest* (greedy + trimmed audio
  context; Brazilian Portuguese label: *Extra Rápido*).
- **Q5_K voice models:** ready-to-import English and multilingual files in
  [`dist/voice-input-q5/`](dist/voice-input-q5/), about 85 MB lower peak RSS
  than the Q8_0 originals.
- **Model import dedupe:** importing the same model for several languages now
  stores one content-addressed file instead of one copy per language.
- **Side-by-side build:** the `unstable` flavor installs as
  `org.futo.inputmethod.latin.unstable`.

## Mechanisms

- **Lazy models and smaller caches:** the transformer LM uses a 512-token KV
  window, loads on demand and unloads after a short idle period. The f32
  token-embedding copy is gone, and swipe, emoji and clipboard caches are
  dropped when the keyboard is idle.
- **Beam search:** Whisper keeps several candidate transcriptions per step and
  picks the best. Wider beams are more accurate but slower: Balanced uses beam 3
  for English and beam 5 otherwise, Fast uses beam 3 everywhere, and Fastest
  uses greedy decoding.
- **Audio context:** the number of encoder frames is scaled to the recording
  length. Fastest lowers the minimum from 160 to 112 frames and the padding from
  32 to 8, skipping mostly-silent frames.
- **Q5_K quantization:** weights are stored as 5-bit blocks; the model shrinks
  from 253 MiB (Q8_0) to 167 MiB, reducing memory traffic at a small accuracy
  cost.
- **ARMv8.2 dotprod:** SDOT/UDOT instructions multiply four int8 pairs per
  instruction, accelerating the quantized matrix products on Cortex-A75/A55 and
  newer cores.
- **Thin LTO and `-mtune=cortex-a76`:** link-time optimization across translation
  units plus scheduling tuned for the phone's big cores.
- **Newer ggml CPU backend:** v1.7.6's `ggml-cpu` scales the encoder across all
  cores and uses a newer quantized-matmul scheduler. The library hides its
  internal `ggml_*` symbols, so it can coexist with the older ggml used by the
  language model.
- **Lazy KV-cache init:** the self/cross-attention caches are no longer zeroed
  on allocation; pages are written before they are read, saving ~65 MB of
  resident memory at model load.
- **Content-addressed imports:** a model is named by its SHA-256, so importing
  the same file for several languages reuses one file on disk.

## Benchmarks

### Memory

Waydroid (x86_64, debug), keyboard process idle footprint after voice model unloading:

| Environment | Metric | Before | After |
|---|---|---:|---:|
| Waydroid (x86_64, debug) | Idle native heap | ~135 MB | ~45 MB |
| Waydroid (x86_64, debug) | Idle PSS | ~216 MB | ~153 MB |

### Voice input — net effect

Everything below, combined, against the backend the keyboard shipped before this
fork, on the same phone (Snapdragon 730) with 8 threads. RTF rows compare backends
at the same model and decoding settings; size and memory rows compare against the
Q8_0 model the app shipped.

| Measure | Before | Balanced | Fastest |
|---|---:|---:|---:|
| 28.8 s dictation (RTF) | 0.829 | **0.612** (−26%) | ~0.47 (−43%, est.) |
| 30.6 s recording (RTF) | 1.876 | **1.361** (−27%) | ~1.04 (−45%, est.) |
| Model file | 253 MB (Q8_0) | 167 MB | 167 MB |
| Peak RSS, same decoding | reference (Q8_0) | **−85 MB** (Q5_K) | −85 MB |
| Resident at model load | 200 MB | 187 MB | 187 MB |
| English WER | baseline | +0.09 pp (beam 3) | ≈ unchanged |
| Multilingual WER (FLEURS) | 11.00% | 11.28% | +1.85 pp |

The Fastest column is a multiplicative estimate: the Balanced → Fastest ratio was
measured separately (0.869 → 0.661 RTF, −24%) and applied to the backend numbers.
The realized gain depends on which decoding speed the user selects.

The one regression: 30.6 s recordings peak at 492 MB instead of 370 MB, because
v1.7.6 keeps the full attention matrix. Its CPU flash-attention path brings that
back to ~325 MB but runs about 2.1× slower, so it is not enabled.

### Voice input

Latency on a Snapdragon 730 (2× Cortex-A76 + 6× Cortex-A55):

| Test | Result |
|---|---|
| ARMv8.2 dotprod vs generic arm64 | **15–20% faster** (RTF 0.915 → 0.73–0.77) |
| Thread count | 8 CPUs fastest; 2/4/6 threads 5–11% slower |

Whisper backend on the same Snapdragon 730 (Q5_K, beam 3, 8 threads):

| Test | v1.5.1 (previous) | v1.7.6 (this fork) |
|---|---:|---:|
| 6 clips, 28.8 s audio | 0.829 RTF | **0.612 RTF (−26%)** |
| One 30.6 s mixed recording | 1.876 RTF | **1.361 RTF (−27%)** |
| Peak RSS, short clips | 279 MB | 281 MB |
| Peak RSS, 30.6 s recording | 370 MB | 492 MB |

*The higher long-form peak is the full attention matrix in v1.7.6; the previous
backend always used a flash-attention path. Enabling v1.7.6's CPU flash
attention lowers memory but makes 30 s audio about twice as slow, so it is not
enabled.*

Decoding modes (5 FLEURS clips, Q5_K):

| Mode | RTF |
|---|---:|
| Balanced | 0.869 |
| Fast | 0.808 |
| Fastest | 0.661 |

Accuracy (host harness):

| Test | Result |
|---|---|
| Full 72-clip FLEURS, beam 3 | +0.37 pp multilingual WER |
| Full 72-clip FLEURS, greedy | +1.85 pp multilingual WER |
| English, beam 3 | unchanged |
| Q5_K vs Q8_0 | +0.09 pp English; multilingual within noise |
| Q5_K peak RSS | −85 MB |
| Q4_K multilingual | +1.39 pp; rejected |

*RTF (real-time factor) is inference time divided by audio duration; lower is better, and below 1.0 is faster than real time. WER (word error rate) is the percentage of words that differ from the reference; lower is better. “pp” means percentage points. Peak RSS is the maximum resident memory used during inference.*

### Typing suggestions (transformer LM)

Next-word accuracy, measured with the shipped model through the app's own prompt
format (`tools/lm-harness`, `--mode nwp`):

| Model | Corpus | Top-1 | Top-5 | Median rank |
|---|---|---:|---:|---:|
| English (shipped) | TTS English, 200 words | 14.5% | 28.5% | 32 |
| English (shipped) | LibriSpeech, 300 words | 9.7% | 23.0% | 39 |
| pt-BR (bundled) | Wikipedia-pt, 800 words | 26.2% | 47.5% | 6 |
| English on Portuguese | FLEURS-pt, 100 words | 5.0% | 10.0% | 99 |

*Median rank is the position of the correct word among allowed tokens; the model
is a better reranker than a standalone predictor.*

Quantization, English model quantized from F16 and scored on the same corpora:

| Quant | Size | Word ppl (TTS) | Top-1 (TTS) | Top-1 (LibriSpeech) |
|---|---:|---:|---:|---:|
| Q6_K | 30 MB | 42.1 | 14.5% | 9.7% |
| Q5_K_M | 27 MB | 42.9 | 14.5% | 9.3% |
| Q4_K_M | 23 MB | 42.9 | 15.0% | 8.3% |

Q5_K_M is within noise of Q6_K; Q4_K_M is ~1 pp worse on LibriSpeech. Both pt-BR
candidates were compared the same way — barddoo led danmaxis by 13 pp top-1
(26.2% vs 12.8%), so barddoo is the bundled one.

Latency on the Snapdragon 730 (Q6_K, one thread — more threads made single-token
decode 2–3× slower):

| Step | Time |
|---|---:|
| One decoded token | 8.9 ms |
| Keystroke (character embedding + `<XBC>`) | 13.0 ms |
| Word-generation step (three candidates) | 18.6 ms |

A suggestion refresh while typing therefore costs roughly
`13 ms + word tokens × 18.6 ms`.

### Benchmark data

- **Waydroid**: x86_64 Android emulator, debug build; used for the idle-memory
  measurements.
- **LibriSpeech**: public read English speech (dev-clean); 97 clips, 1,537
  words.
- **TTS English**: 125 synthetic Piper/espeak clips covering words, sentences,
  numbers, noise and telephone-band audio.
- **FLEURS**: Google’s public multilingual read-speech benchmark; 72 clips across
  9 languages (1,082 words).
- **Wikipedia (pt)**: random Portuguese article extracts, 800 words sampled for
  the typing-model comparison.
- **Snapdragon 730**: 2× Cortex-A76 + 6× Cortex-A55; used for on-device latency
  and thread measurements.

Accuracy was measured with the host harness; device latency was measured on the
phone.

Details and caveats: [`VOICE_INPUT_IMPROVEMENTS.md`](VOICE_INPUT_IMPROVEMENTS.md)
and [`VOICE_INPUT_BENCHMARK.md`](VOICE_INPUT_BENCHMARK.md).

## Building

```sh
git clone --recursive https://github.com/DanGLVK/android-keyboard.git
cd android-keyboard
./gradlew assembleUnstableDebug
```

The `unstable` flavor is the intended test build. `assembleUnstableRelease`
produces the arm64 release APK.

Bundled transformer models live in `java/res-large` (a submodule) and
`java/res-models` (this fork's own resources, currently the pt-BR model).

## License

This fork is distributed under the same [FUTO Source First License 1.1-kb](LICENSE.md)
as upstream. It is **source-available, not OSI open source**: modification and
redistribution are limited to non-commercial, free-of-charge use, and the
license, notices and payment functionality must be preserved. See `LICENSE.md`
and `NOTICE`.

Fork builds are signed with a local key and are not official FUTO builds. For
official signed releases, use <https://keyboard.futo.tech/>.
