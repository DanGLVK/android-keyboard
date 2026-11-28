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
- **Upgraded Whisper backend:** whisper.cpp/ggml **v1.7.6** on CPU, in a
  separate `libjni_whisper.so` so the transformer LM keeps its existing ggml.
  Short dictation is ~26% faster and 30 s audio ~27% faster; peak memory is
  unchanged for short clips and higher for long ones (table below). GPU and
  Hexagon are **not** enabled.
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

### Benchmark data

- **Waydroid**: x86_64 Android emulator, debug build; used for the idle-memory
  measurements.
- **LibriSpeech**: public read English speech (dev-clean); 97 clips, 1,537
  words.
- **TTS English**: 125 synthetic Piper/espeak clips covering words, sentences,
  numbers, noise and telephone-band audio.
- **FLEURS**: Google’s public multilingual read-speech benchmark; 72 clips across
  9 languages (1,082 words).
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

## License

This fork is distributed under the same [FUTO Source First License 1.1-kb](LICENSE.md)
as upstream. It is **source-available, not OSI open source**: modification and
redistribution are limited to non-commercial, free-of-charge use, and the
license, notices and payment functionality must be preserved. See `LICENSE.md`
and `NOTICE`.

Fork builds are signed with a local key and are not official FUTO builds. For
official signed releases, use <https://keyboard.futo.tech/>.
