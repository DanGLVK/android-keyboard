# Voice-input models — Q5_K

Both files are 167 MiB (175,222,905 and 175,209,680 bytes) Q5_K versions of the official FUTO
voice-input models. They are re-quantized from the shipped Q8_0 checkpoints with
`tools/voice-input-harness/requantize`; no other changes are made.

| file | language | size | SHA-256 |
|---|---|---:|---|
| `voice-input-english-244-q5_k.bin` | English | 167 MiB | `b6a31ae6759a929095134e8b3a09399424efd1f952c678be7b4bc7be33aa887d` |
| `voice-input-multilingual-244-q5_k.bin` | 99 languages | 167 MiB | `9ea014da5998813d2d13713bb63c691846bbb969269b588823b4aaacd87693b2` |

Sources:

- https://keyboard.futo.org/voice-input-english-244.bin
- https://keyboard.futo.org/voice-input-multilingual-244.bin

Verify before copying to a device:

```sh
sha256sum -c SHA256SUMS
```

## Accuracy and memory

Measured with the host harness (`VOICE_INPUT_BENCHMARK.md`):

| corpus | Q8_0 baseline | Q5_K | delta |
|---|---:|---:|---:|
| English, LibriSpeech + TTS | 3.38% WER | 3.47% WER | +0.09 pp |
| Multilingual, FLEURS | 11.00% WER | 10.81% WER | −0.18 pp (noise) |
| Peak RSS, English | 379 MB | 294 MB | −85 MB |
| Peak RSS, multilingual | 381 MB | 296 MB | −85 MB |

Q5_K buys memory, not speed. On the x86 test host it was about 5–11% slower
than Q8_0; ARM/NEON devices may rank differently.

## Importing into FUTO Keyboard

1. Copy the `.bin` file to the phone (Downloads, SD card, etc.).
2. Open **FUTO Keyboard settings → Languages**.
3. Use **Import resource file** (or the per-language voice-input resource
   entry) and pick the `.bin` file.
4. Select the language to associate it with.

For the English model, import it for **English**.

For the multilingual model, import it once **for each language you use**.
The app stores a voice-input model per language, so the same file can be
selected for German, French, Spanish, etc. The model then receives that
language as a hint, which is how the app normally runs.

In current builds identical model files are stored once by content hash, so
importing this same multilingual file for several languages does not multiply
its 167 MiB on disk. Deleting a language only removes the file once no other
language uses it.

Keep the original Q8_0 files if you want to compare or revert. These are
community re-quantizations, not official FUTO release artifacts.
