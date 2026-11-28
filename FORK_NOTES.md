# Fork notes

This fork tracks FUTO Keyboard (`latinime`) with a focus on reducing memory usage.
The memory work below is an intentional deviation from upstream; keep it in mind when
merging or rebasing.

## Memory work (current deviation from upstream)

### Transformer LM

- `native/jni/src/ggml/LanguageModel.h`
  - `LLAMA_CONTEXT_SIZE` reduced `2048 -> 512` (KV cache ~32 MB -> ~8 MB).
  - Added `LLAMA_BATCH_SIZE 64` (was the llama default 512) to bound the worst-case
    compute graph (~50 MB -> ~5 MB). Prompts are still decoded in chunks, so the model
    sees the same tokens.
- `native/jni/src/ggml/LanguageModel.cpp`
  - Removed the full f32 copy of `token_embd.weight` (~29 MB for the bundled English
    model). Only the three encoder rows are dequantized at init; embed-mixing rows are
    dequantized on demand via `LlamaAdapter::getTokenEmbedding()`.
- `native/jni/org_futo_inputmethod_latin_xlm_LanguageModel.cpp`
  - Prompt + per-key embeds are clamped to the KV window. Truncation keeps BOS and the
    most recent tokens, so a large personal-dictionary glossary cannot overflow the cache.
- `java/.../xlm/LanguageModel.kt`, `LanguageModelFacilitator.kt`
  - Empty fields do not load the model; it loads on the first word/context.
  - Glossary capped at 64 words / 1 KB and sorted by frequency.
- `java/.../engine/general/GeneralIME.kt`
  - LM is released 10 s after `onFinishInput` / `onWindowHidden`, and immediately on
    `onTrimMemory`; it reloads lazily on the next prediction.

### Swipe decoder

- `SwipeDecoderDictionary.closeDecoder()` releases the ExecuTorch encoder/decoder and
  the context LM. Called 15 s after the IME window hides or on trim.
- Decoder creation/use/close is synchronized on `BinaryDictionary.sTrieUsageLock`;
  trie handles are invalidated so the next swipe rebuilds them.
- The decoder still loads lazily on first swipe, so swipe functionality is unchanged.

### Emoji / clipboard

- `PersistentEmojiState.clearCaches()` drops the gemoji/translation maps on trim (when
  no action is open) and 75 s after the keyboard hides. `ensureTranslationsLoaded()`
  reloads them lazily on the next emoji suggestion lookup.
- `ClipboardThumbCache` is bounded by bytes (8 MB) instead of entry count (20), and is
  cleared with the other action caches.
- Fixed `UixManager.cleanUpPersistentStates()` comparing the `MutableState` object
  instead of `currWindowAction.value`.

### Lifecycle plumbing

- `IMEInterface` gained `onWindowHidden()`, `onWindowShown()` and `onTrimMemory()`.
- `IMEManager` forwards them to created IMEs.
- `LatinIME` schedules idle cleanup and forwards trim/low-memory events.

## Voice input

- Added `tools/voice-input-harness/` (host harness, TTS/LibriSpeech/FLEURS
  corpus generators, WER/CER runner, quantizer). See
  `VOICE_INPUT_BENCHMARK.md` for results.
- Decoding has three modes in Voice Input settings: **Balanced** (beam 3 for
  English, beam 5 otherwise), **Fast** (beam 3 everywhere) and **Fastest**
  (greedy + trimmed audio context). On 97 LibriSpeech + 125 TTS utterances
  beam 3 produced identical English WER and used 16-22% less CPU time; on 72
  FLEURS multilingual utterances it was 0.37 pp worse, hence the Balanced
  language check. Fastest trades roughly 2 pp multilingual WER for ~24% lower
  RTF on a Snapdragon 730.
- arm64 builds use the ARMv8.2 dot-product kernels (`-march=armv8.2-a+dotprod`,
  ~15-20% faster on a Snapdragon 730), `-O3`, thin LTO and `-mtune=cortex-a76`.
  This requires ARMv8.2 for voice input; ARMv8.0 devices are no longer supported
  by the arm64 APK.
- Imported voice models are content-addressed (`voiceinput_<sha256>.bin`), so
  importing the same multilingual file for several languages stores it once.
  Ready-to-import Q5_K model files (English + multilingual, ~85 MB lower peak
  RSS) are in `dist/voice-input-q5/`; the harness can also test Q4_K/Q5_1/Q6_K
  variants. These are optional, not defaults, because their accuracy delta
  depends on the corpus and device kernels.
- The Whisper backend is now whisper.cpp/ggml **v1.7.6** (`native/jni/whisper/`),
  built as a separate `libjni_whisper.so` so the transformer LM can keep the
  older ggml. Its `ggml_*` symbols are hidden. This is 26-27% faster than the
  previous backend on a Snapdragon 730; short-clip peak RSS is unchanged, but
  30 s recordings need ~122 MB more because v1.7.6 defaults to full attention.
  GPU and Hexagon are not enabled. FUTO's allow-list, partial-text callback,
  timestamp `BEG` token, auto-detect encode reuse and repetition guard were
  ported forward.

## Measured impact

Measured on a debug build in Waydroid x86_64 (absolute PSS is inflated by the debug
build and desktop/Skia path; use the deltas):

| State | Before | After |
|---|---:|---:|
| Keyboard shown, empty field | 135 MB native / 220 MB PSS | LM not loaded (~29 MB native) |
| Typing, LM resident | 151 MB native / 249 MB PSS | 58-67 MB native / ~200-211 MB PSS |
| Idle 15 s after hiding | 135 MB native / 216 MB PSS | ~45 MB native / ~153 MB PSS |
| Trim while visible | - | 211 -> 163 MB PSS immediately |
| Swipe decoder | +23 MB, retained | +23 MB while used, released after 15 s |
| Emoji suggestions | ~13 MB, retained | cleared on trim/75 s idle, reloaded lazily |

## Constraints and decisions

- `n_ctx = 512` is safe because `LanguageModel.safeguardContext()` already limits the
  prompt to ~144 chars / the last 5 words, and the native side clamps the prompt anyway.
  Raise to 1024 (+8 MB KV) if a future path legitimately needs more context.
- `android:largeHeap="true"` is still present because the voice-input Whisper model can
  be large. The LM savings above are native memory, not Java heap.
- Idle unload timings: LM 10 s, swipe 15 s, emoji/clipboard 75 s. All are cancelled when
  the keyboard is shown again or new input starts.

## Remaining opportunities

- Compose/Skia baseline (large in the debug/Waydroid measurement). Investigate
  composition disposal and graphics caches on a release build/real device.
- Voice-input model retention after a voice session (not audited; likely several tens of MB).
- Mozc/Rime (Chinese/Japanese) engines are lazy-loaded today, but their memory after use
  is not audited.
- Reconsider `largeHeap` after the voice-input memory audit.

## Build/test quickstart

```sh
git submodule update --init --recursive --depth 1

export JAVA_HOME=/usr/lib/jvm/java-21-temurin-jdk
export ANDROID_HOME=/home/dan2/Android/Sdk

# Debug (all ABIs)
./gradlew :assembleStableDebug

# x86_64-only build for Waydroid; APK lands in build/intermediates/apk/stable/debug/
./gradlew :assembleStableDebug -Pandroid.injected.build.abi=x86_64

# arm64-only release
./gradlew :assembleStableRelease -Pandroid.injected.build.abi=arm64-v8a
```

Useful adb checks:

```sh
adb shell ime set org.futo.inputmethod.latin/.LatinIME
adb shell dumpsys meminfo org.futo.inputmethod.latin
adb shell am send-trim-memory <pid> 10     # running low
adb shell am send-trim-memory <pid> 20     # UI hidden (may be rejected for foreground)
```
