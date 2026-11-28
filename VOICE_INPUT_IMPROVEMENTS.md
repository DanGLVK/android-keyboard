# Improvements and compromises

This document is a short, review-friendly summary of the changes made to this
fork, the measurements behind them, and the tradeoffs that were deliberately
accepted or rejected. Detailed benchmark tables and commands are in
`VOICE_INPUT_BENCHMARK.md`; tooling is in `tools/voice-input-harness/`.

## Goal

Reduce memory and voice-input latency without removing features and without a
meaningful accuracy loss. Everything below is measured; where the measurement
is uncertain, that is stated explicitly.

## 1. Idle memory reduction (applied)

Commit: `3f00f6c34` — *Cut idle memory: unload models and shrink the transformer LM*

| Area | Change | Result |
|---|---|---|
| Transformer LM | KV window 2048 → 512, batch 512 → 64 | KV cache ~32 → ~8 MB; compute graph ~50 → ~5 MB |
| Transformer LM | Removed full f32 token-embedding copy; rows dequantized on demand | ~29 MB saved |
| Transformer LM | Lazy load; unload 10 s after input/hide, immediately on trim | LM not resident while idle |
| Swipe | Release decoder + context LM 15 s after hide/on trim | ~23 MB released when unused |
| Emoji | Drop caches on trim / 75 s idle, reload lazily | ~13 MB released when unused |
| Clipboard | Thumbnail cache bounded by bytes (8 MB), cleared with action caches | Bounded growth |
| Lifecycle | `onWindowHidden`, `onWindowShown`, `onTrimMemory` plumbing; fixed `cleanUpPersistentStates()` | Correct idle cleanup |

Measured on a debug Waydroid x86_64 build (deltas matter; absolute PSS is
inflated by debug/Skia):

- Idle native heap: **~135 MB → ~45 MB**
- Idle total PSS: **~216 MB → ~153 MB**
- Trim while visible: **211 → 163 MB PSS**

**Compromise:** the LM reloads on the next prediction/typing after an unload.
That costs a short load time but keeps idle memory low. `android:largeHeap`
was kept because voice input / Whisper can still need it.

## 2. English voice-input speed (applied)

Commit: `ae024abad` — *Add voice-input harness and use beam 3 for English*

The app used Whisper beam search width 5 for every language. On English,
beam 3 produced the same WER and used less CPU:

| Corpus | Beam 5 | Beam 3 | Runtime |
|---|---:|---:|---|
| LibriSpeech, 97 real utterances | 3.77% WER | **3.77%** | 0.41 → 0.32 RTF |
| TTS English, 125 clips | 2.73% WER | **2.73%** | 0.37 → 0.32 RTF |

That is **16–22% less CPU time with no measured accuracy loss**.

**Compromise / decision:** beam 3 was **not** made global. On 72 FLEURS
multilingual utterances it was 11.37% vs 11.00% WER (+0.37 pp, within noise but
directionally worse). The app therefore uses beam 3 only when **all requested
languages are English**, and keeps beam 5 for everything else, including the
language fallback.

**Decoding speed setting (applied):** Voice Input settings now has a
**Decoding speed** dropdown with three modes:

| mode | behavior |
|---|---|
| **Balanced** | current default: beam 3 for English, beam 5 otherwise |
| **Fast** | beam 3 for every language (the old “Fast decoding” toggle) |
| **Fastest** | greedy decoding **and** the trimmed audio context (floor 112, padding 8) |

Fastest is the largest opt-in speed win and the largest accuracy cost,
especially for short or isolated words. Measured on 5 multilingual FLEURS
clips (47.3 s, Q5_K, 8 threads) on the Snapdragon 730:

| mode | RTF | WER | peak MB |
|---|---:|---:|---:|
| Balanced | 0.869 | 4.40% | 295 |
| Fast | 0.808 (−7%) | 5.49% | 293 |
| Fastest | **0.661 (−24%)** | 7.69% | 286 |

The 5-clip WER is noisy; the full 72-clip FLEURS run measured +0.37 pp for
beam 3 and +1.85 pp for greedy, so treat the accuracy column as indicative.
The setting is translated for Brazilian Portuguese
(`translations/core/values-pt-rBR`).

**ARM build tuning (applied):** arm64 builds now compile with
`-march=armv8.2-a+dotprod`, which activates the existing `SDOT`/`UDOT`
branches in `ggml-quants.c`. Phones from ~2018 onward (Cortex-A75/A55 and
newer) support it; the arm64 APK therefore requires ARMv8.2 for voice input
and will fault on ARMv8.0-only devices such as Cortex-A53/A72/A73. Release
builds also now use `-O3`, thin LTO (`-flto=thin`) and `-mtune=cortex-a76`.
AGP builds release as `RelWithDebInfo`, so the old `CMAKE_C_FLAGS_RELEASE`
line was ignored and the APK was actually compiled at `-O2` before this
change.

Measured on a Snapdragon 730 (2× Cortex-A76 + 6× Cortex-A55) with 8
LibriSpeech clips (42.6 s total, English, Q5_K, beam 3), using
`tools/voice-input-harness/run_adb_threads.py`:

| build | threads | RTF | peak MB | transcript |
|---|---:|---:|---:|---|
| generic arm64 | 8 | 0.915 | 283 | reference |
| **dotprod** | 8 | **0.73–0.77** | 281 | **identical on 8/8 clips** |

That is **15–20% faster** (paired per-clip bootstrap on the repeat run:
−20.2%, CI [−21.5, −19.0]). Thread scaling on the same build:

| threads | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|
| RTF | 0.811 | 0.811 | 0.791 | 0.73–0.77 |

Using all CPUs is correct on this SoC; fewer threads is 5–11% slower.

### Whisper backend upgrade (applied)

The app shipped whisper.cpp/ggml from November 2023 (`v1.5.1` era) with FUTO
patches. Upstream v1.7.6 replaces the CPU backend with `ggml-cpu`, and that
backend scales the encoder across cores where the old one got slower above two
threads. On the Snapdragon 730:

| Test (Q5_K, beam 3, 8 threads) | v1.5.1 | v1.7.6 | Delta |
|---|---:|---:|---:|
| 6 clips, 28.8 s audio | 0.829 RTF | **0.612 RTF** | **−26%** |
| One 30.6 s mixed recording | 1.876 RTF | **1.361 RTF** | **−27%** |
| Peak RSS, short clips | 279 MB | 281 MB | +2 MB |
| Peak RSS, 30.6 s recording | 370 MB | 492 MB | +122 MB |
| Model load RSS | 200 MB | 187 MB | −13 MB |

The long-form peak grows because v1.7.6 uses the full attention matrix while
the old backend always used a flash-attention path. Enabling v1.7.6's CPU flash
attention drops the 30 s peak to ~325 MB but makes 30 s audio about 2.1× slower
(RTF 2.88), so it is not enabled.

Integration details:

- The transformer language model still uses the older ggml API, so whisper is
  built as a separate `libjni_whisper.so`. Its `ggml_*` symbols are hidden and
  `libjni_latinime.so` links it as a dependency; the JNI wrapper is unchanged
  apart from `suppress_nst` and context defaults.
- The encoder graph is given the full CPU count; decoding stays single-threaded
  because the partial-text callback must run on the JNI thread.
- The KV caches are no longer zeroed at allocation. Pages are written before
  they are read, which removes ~65 MB of resident memory at load.
- FUTO behavior was ported: language allow-list for auto-detection, partial-text
  callback, timestamp `BEG` token, reuse of the auto-detect encoder pass, the
  repetition guard, and keeping `@` out of the non-speech suppression list.
- GPU and Hexagon are **not** enabled; only the CPU backend is built.

## 3. Q5_K model files (selected, shipped separately)

Q5_K is the chosen compact model: **167 MiB per model, ~85 MB lower peak RSS**
than the 253 MiB Q8_0 originals.

| Corpus | Q8_0 | Q5_K | Delta |
|---|---:|---:|---:|
| English (LibriSpeech + TTS) | 3.38% WER | 3.47% WER | +0.09 pp |
| Multilingual (FLEURS, 9 languages) | 11.00% WER | 10.81% WER | −0.18 pp (noise) |
| Peak RSS, English | 379 MB | 294 MB | −85 MB |
| Peak RSS, multilingual | 381 MB | 296 MB | −85 MB |

Files and checksums are in **`dist/voice-input-q5/`**:

- `voice-input-english-244-q5_k.bin`
- `voice-input-multilingual-244-q5_k.bin`
- `SHA256SUMS`, `models.json`, `README.md` (import instructions)

The `.bin` files are 167 MiB each, so they are kept locally and ignored by git;
the checksums and metadata are tracked. Copy the folder (or the two files and
`SHA256SUMS`) when handing this to another user.

**Compromise:** Q5_K is a **memory** optimization. On the x86 test host it was
about **5–11% slower** than Q8_0 because 5-bit unpacking costs more CPU work
than the memory-bandwidth saving. ARM/NEON phones may rank differently.
The files are re-quantized from the official Q8_0 checkpoints, not official
FUTO release artifacts.

**Import note:** the app stores a voice-input model per language. Import the
English file for English; import the multilingual file once for each language
you use.

**Model storage dedupe (applied):** imported voice models are stored as
`voiceinput_<sha256>.bin`. Importing the same multilingual file for several
languages now reuses one file instead of keeping a 167 MiB copy per language,
and deleting a language removes the file only when no other language still
references it. Existing duplicates are reclaimed by re-importing the file once
per language (or deleting and re-importing the language's model).

## 4. Alternatives measured but not selected

| Option | Benefit | Why not the default |
|---|---|---|
| Short audio context (`112/8`) | 5–15% faster | Used only by the opt-in Fastest mode; English +0.00–0.13 pp, multilingual 0.00 pp |
| Q6_K | −55 MB, no measurable ML loss | Slower; Q5_K saves 30 MB more at a similarly small (noise-level) accuracy delta |
| Q5_1 | −71 MB | Larger and slower than Q5_K with no accuracy advantage |
| Q4_K | −113 MB, faster on x86 | Multilingual **+1.39 pp pure quantization**; English TTS 3.38% vs 2.73% at beam 3, so not a safe default |
| Greedy decoding | ~22% faster | Used only by the opt-in Fastest mode; multilingual +1.85 pp, English read speech +0.33 pp |
| Language auto-detect | 98.6% correct on FLEURS | App already forces the keyboard locale; informational only |
| Silence trimming | small speed gain | TTS WER 2.73% → 4.9–5.2%; cuts quiet phonemes |
| Thread count tuning | none measurable | 1/2/4/8 threads within run-to-run noise |
| `speed_up` phase vocoder | would be ~2x | Broken in this whisper.cpp snapshot (empty output) |

## 5. Package name / build (applied as a build choice)

The repo already has an `unstable` product flavor whose application ID is
exactly **`org.futo.inputmethod.latin.unstable`**. No source change was needed;
the `unstable` flavor was built:

- Debug x86_64: `build/intermediates/apk/unstable/debug/latinime-unstable-debug.apk`
- Release arm64: `build/intermediates/apk/unstable/release/latinime-unstable-release.apk`

This installs side-by-side with the official `org.futo.inputmethod.latin`.

**Decision:** use the existing flavor rather than renaming the base
package/namespace. Renaming source packages would also require rewriting JNI
class paths, resource references, manifest entries, and much more, with a high
risk of breaking native registration.

## 6. How trustworthy are these numbers?

- English: 97 LibriSpeech utterances (1,537 words) + 125 TTS clips (916 words).
- Multilingual: 72 FLEURS dev utterances (1,082 words, 9 languages).
- WER is corpus-level; one word error in the multilingual set is ~0.09 pp.
- 95% intervals come from a paired bootstrap over clips. Only differences of
  roughly 1 pp or more are clearly measurable with this corpus.
- FLEURS is read speech with the language forced; it is not keyboard dictation
  and does not cover names, punctuation, or code-switching.
- Quantized models were produced from the shipped Q8_0 weights, so they are a
  slightly conservative approximation of a proper F16 → Q5 conversion.
- Absolute RTF is from a 4-core x86 host; relative beam/context differences
  carry over, but phone/ARM timings should be re-measured if latency is critical.

## 7. Future work (not applied)

- **Thread count on other SoCs.** All online CPUs was fastest on the
  Snapdragon 730 (see section 2), so the policy is unchanged. The same A/B is
  worth repeating on SoCs with a different big/little split before assuming
  it generalizes.
- **Runtime CPU-feature dispatch.** The `+dotprod` build is safe for modern
  arm64 phones but not for ARMv8.0 devices. A generic release would need
  `getauxval(AT_HWCAP) & HWCAP_ASIMDDP` plus function multiversioning or two
  native libraries.
- **GPU/Hexagon.** Tried on the Adreno 618 test phone: Vulkan is blocked by
  missing 16-bit storage and OpenCL segfaults during model load (v1.7.6 and
  current upstream, any quant type). The in-app AdrenoTools/Turnip test app
  (`tools/whisper-gpu-test/`) loads Turnip successfully, but the a6xx Turnip
  driver also reports no 16-bit storage, so ggml-vulkan refuses it. This needs
  a device/driver with `VK_KHR_16bit_storage`; CPU remains the shipped path.

## 8. Bottom line

- **Applied:** idle unload/memory work; Balanced/Fast/Fastest decoding speed
  setting; content-addressed model storage (one 167 MiB file per distinct
  model, not per language); arm64 dotprod kernels (15–20% faster on a
  Snapdragon 730), `-O3`, thin LTO and `-mtune=cortex-a76`; `.unstable`
  package build.
- **Selected for memory:** Q5_K files in `dist/voice-input-q5/`.
- **Kept conservative:** multilingual beam 5 in Balanced mode, Q8_0 remains the
  accuracy baseline, no silence trimming, no thread changes.
- **Tradeoff:** Q5_K roughly halves the memory penalty of voice input compared
  with Q8_0, at a small accuracy cost and a small CPU-time cost on x86.
