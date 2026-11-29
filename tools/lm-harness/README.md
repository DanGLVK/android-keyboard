# Keyboard LM harness

Host (and Android) harness for the transformer language model used for typing
suggestions: `native/jni/src/ggml` + `java/res-large/raw/ml4_q6_k.gguf`.

It links the same sources as the APK, so the model, SentencePiece tokenizer,
GGUF metadata, prompt tokens and ggml kernels are the ones that ship. Nothing
about the LM is reimplemented.

## Modes

`--mode nwp` (default) reproduces the app's next-word path:

```
BOS + tokenize(trimmed_context + " ") + <target word tokens>
```

Context trimming matches `safeguardContext()` in
`java/.../xlm/LanguageModel.kt` (70 chars / 16 spaces, then current sentence,
then last clause, then last five words). Tokens are scored after applying the
same vocabulary mask as `transform_logits()`: symbols and special tokens
(`<XBU>`, `<CHAR_A>`, ...) are excluded and the space token is excluded for the
first token of a prediction.

Reported: word perplexity, top-1/5/10/20, median rank, and prediction latency.

`--mode ppl` is plain token perplexity over packed windows. It is for comparing
quantizations against each other; long windows are out of distribution for this
model, so do not read it as an absolute quality number.

## Build

Host:

```sh
cmake -S tools/lm-harness -B tools/lm-harness/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/lm-harness/build -j
```

Android arm64 (matches the APK's `-march=armv8.2-a+dotprod -mtune=cortex-a76`):

```sh
cmake -S tools/lm-harness -B tools/lm-harness/build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build tools/lm-harness/build-android -j
```

## Run

```sh
./tools/lm-harness/build/lm-harness \
  --model java/res-large/raw/ml4_q6_k.gguf \
  --text corpus.txt --mode nwp --threads 1
```

Useful flags: `--limit-words N`, `--debug N` (print predictions for the first
N words), `--json out.json`, `--no-bench`, `--bench-iters N`.

On a phone:

```sh
adb push tools/lm-harness/build-android/lm-harness /data/local/tmp/
adb push java/res-large/raw/ml4_q6_k.gguf /data/local/tmp/
adb push corpus.txt /data/local/tmp/
adb shell 'cd /data/local/tmp && chmod +x lm-harness && \
  ./lm-harness --model ml4_q6_k.gguf --text corpus.txt --mode nwp --threads 1'
```

## Corpora

Plain UTF-8 text, one or more paragraphs. To reuse the voice-input corpora:

```sh
cd build/voice-input-harness/corpus
awk -F'\t' 'NR>1 && NF>=3 {print tolower($3)}' en.tsv       > /tmp/tts.txt
awk -F'\t' 'NR>1 && NF>=3 {print tolower($3)}' en_libri.tsv > /tmp/libri.txt
```

`en.tsv` is synthesized conversational English; `en_libri.tsv` is LibriSpeech
transcripts (19th-century narrative). Neither is keyboard input, so treat the
numbers as relative rather than as production accuracy.

## Results

Host (x86-64, `--threads 1`, 200-300 words):

| Corpus | Words | Word ppl | Top-1 | Top-5 | Top-10 | Median rank |
|---|---|---|---|---|---|---|
| `tts.txt` (conversational) | 200 | 42.1 | 14.5% | 28.5% | 36.5% | 32 |
| `libri.txt` (narrative) | 300 | 157.7 | 9.7% | 23.0% | 33.3% | 39 |
| Tiny Shakespeare, 20 KB | 300 | 111.7 | 9.0% | 21.3% | 27.0% | 59 |

The model ranks the right word in the top 32 about half the time, which is
useful for reranking a candidate list but weak as a standalone predictor.

Phone (Snapdragon 730 / SM7150, arm64, `--threads 1`):

| Metric | Threads 1 | Threads 2 | Threads 3 |
|---|---|---|---|
| Prefill (480 tokens) | 142 tok/s | 174 tok/s | 94 tok/s |
| Single token decode | 8.9 ms | 28.6 ms | 15.0 ms |
| Keystroke (embed + `<XBC>`) | 13.0 ms | 37.6 ms | 32.3 ms |
| Word generation step (batch 3) | 18.6 ms | 43.1 ms | 43.6 ms |

A suggestion refresh while typing costs roughly
`13 ms + (word tokens) x 18.6 ms`, i.e. about 50-60 ms for a two-step word.
Extra threads make single-token decode worse, so `n_threads = 1` in
`LanguageModel.cpp` is the right setting for this model.

For comparison, Google's published Gboard next-word model is a one-layer
CIFG LSTM with 670 hidden units and 2.4M-6.4M parameters, which needs one small
recurrent step per word instead of an 8-layer transformer pass per token
(`arXiv:1811.03604`, `ACL 2023.acl-industry.60`).

## Quantization

`lm-quantize` uses the same in-tree llama quantizer the app's runtime uses:

```sh
./tools/lm-harness/build/lm-quantize \
  --model en_f16.gguf --out en_q5km.gguf --ftype q5_k_m
```

Quantize from an F16/F32 file when possible; requantizing an already-quantized
model compounds the error and requires `--allow-requantize`.

English, quantized from F16, `--threads 1`:

| Quant | Size | Word ppl (TTS) | Top-1 (TTS) | Top-5 (TTS) | Top-1 (Libri) |
|---|---:|---:|---:|---:|---:|
| Q6_K (shipped) | 30 MB | 42.1 | 14.5% | 28.5% | 9.7% |
| Q5_K_M | 27 MB | 42.9 | 14.5% | 28.5% | 9.3% |
| Q4_K_M | 23 MB | 42.9 | 15.0% | 26.0% | 8.3% |

Q5_K_M is within noise of Q6_K on this corpus. Q4_K_M loses about 1 pp top-1 on
LibriSpeech, which is still cheaper than the ~25% size reduction buys elsewhere.

## Portuguese models

Bundled model candidates, scored on 800 words of Portuguese Wikipedia:

| Model | Params | Size | Word ppl | Top-1 | Top-5 | Median rank |
|---|---:|---:|---:|---:|---:|---:|
| `barddoo/futo-keyboard-ptbr` | ~42M | 40 MB | 26.5 | 26.2% | 47.5% | 6 |
| `danmaxis/futo-portuguese` v8.2 | 36M | 62 MB | 71.6 | 12.8% | 33.4% | 29 |

barddoo is the bundled model. As a baseline, the English model on Portuguese
FLEURS text scores 5.0% top-1 and median rank 99.

## Caveats

- Only the next-word path is covered. Typing with character embeddings
  (`PredictCorrection` plus tap coordinates) is not exercised; it needs real
  input pointers.
- No n-gram/dictionary baseline is built in, so top-1 is not a comparison
  against the keyboard's non-transformer suggestions.
- The host build uses the compiler's default x86 baseline; only phone numbers
  reflect the shipped arm64 kernels.
