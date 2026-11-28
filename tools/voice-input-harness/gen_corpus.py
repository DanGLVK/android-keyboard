#!/usr/bin/env python3
"""Generate a deterministic TTS corpus for the voice-input harness.

Outputs 16 kHz mono PCM16 WAVs plus TSV manifests:

    corpus/audio/<id>.wav
    corpus/en.tsv         id <TAB> path <TAB> reference
    corpus/en_noisy.tsv
    corpus/ml.tsv
    corpus/meta.json

Piper is used for natural speech and espeak-ng for a second, deliberately
different voice.  All clips are peak-normalised to -3 dBFS before optional
noise is added, so the noise variants have a known SNR.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build" / "voice-input-harness"
CORPUS = BUILD / "corpus"
AUDIO = CORPUS / "audio"
TMP = BUILD / "corpus" / "tmp"
PIPER = BUILD / "tools" / "piper" / "piper"
PIPER_DIR = PIPER.parent
VOICES = PIPER_DIR / "voices"

# ---------------------------------------------------------------- text corpus

EN_WORDS = [
    "hello", "goodbye", "yes", "no", "maybe", "thanks", "please", "sorry",
    "keyboard", "microphone", "definitely", "receipt", "schedule", "restaurant",
    "comfortable", "temperature", "February", "Wednesday", "algorithm",
    "transformer", "repository", "deployment", "notification", "anniversary",
    "congratulations", "approximately", "specifically", "unfortunately",
    "responsibility", "communication",
]

EN_SHORT = [
    "Hey, are we still meeting for lunch at noon?",
    "I'll be there in about ten minutes.",
    "Can you send me the address again?",
    "Thanks so much for your help yesterday.",
    "Please remind me to call the dentist tomorrow morning.",
    "The meeting has been moved to Thursday afternoon.",
    "I need to pick up some milk and eggs on the way home.",
    "Let me know when you get this message.",
    "Could you please turn down the volume a little?",
    "I'm running late because of traffic.",
    "The package should arrive by Friday.",
    "Do you want to grab coffee after work?",
    "I'll send you the notes from the meeting.",
    "We should probably book the tickets tonight.",
    "Happy birthday, hope you have a wonderful day.",
    "I just finished reading that book you recommended.",
    "The weather is supposed to be nice this weekend.",
    "Can we reschedule our appointment for next week?",
    "Please add two large pizzas to the order.",
    "I left my keys on the kitchen counter.",
    "Text me when you're outside the building.",
    "Don't forget to bring your charger.",
    "It's raining, so take an umbrella.",
    "I think we need a bigger table for the party.",
    "The project deadline is next Monday at midnight.",
]

EN_TRICKY = [
    "I definitely need to update the software.",
    "Their new house is over there, and they're painting it.",
    "Please check the serial number on the back.",
    "The algorithm uses a transformer language model.",
    "Enable the dark theme in the settings.",
    "Search for voice input in the app.",
    "The keyboard keeps autocorrecting my name.",
    "Deploy the release build to the staging server.",
    "The microphone is not working properly.",
    "Schedule a follow-up with the design team.",
    "Read the documentation before opening an issue.",
    "The repository is hosted on GitLab.",
]

EN_NUMBERS = [
    "She said the train was delayed by twenty minutes.",
    "Our flight leaves at seven forty-five in the morning.",
    "The total comes to forty-two dollars and fifty cents.",
    "Call me at five five five, one two three four.",
    "My email is john dot smith at example dot com.",
    "The meeting is on March third at four thirty.",
]

EN_LONG = [
    "I wanted to let you know that the meeting on Thursday has been moved to "
    "Friday at ten in the morning, and we will be reviewing the quarterly "
    "budget, the new hiring plan, and the timeline for the mobile release. "
    "Please bring any documents you think are relevant.",
    "When you get a chance, could you look at the bug report from yesterday? "
    "The user says the keyboard crashes whenever they switch languages while "
    "the voice input is still processing, and I have not been able to "
    "reproduce it on my phone.",
    "Remind me to buy milk, eggs, bread, coffee, and dish soap on the way home, "
    "and also to pick up the dry cleaning before six o'clock, because they "
    "close early on Saturdays.",
    "The quick brown fox jumps over the lazy dog, and then it runs across the "
    "field, past the old barn, and disappears into the woods near the river.",
]

ML_TEXTS = {
    "es": [
        "Hola, ¿vamos a comer al mediodía?",
        "Necesito comprar leche y huevos de camino a casa.",
        "La reunión se ha cambiado al jueves por la tarde.",
        "¿Puedes enviarme la dirección otra vez?",
        "El paquete debería llegar el viernes.",
        "Gracias por tu ayuda de ayer.",
    ],
    "de": [
        "Hallo, treffen wir uns noch zum Mittagessen?",
        "Ich muss auf dem Heimweg Milch und Eier kaufen.",
        "Das Treffen wurde auf Donnerstagnachmittag verschoben.",
        "Kannst du mir die Adresse noch einmal schicken?",
        "Das Paket sollte am Freitag ankommen.",
        "Vielen Dank für deine Hilfe gestern.",
    ],
    "fr": [
        "Salut, on déjeune encore ensemble à midi ?",
        "Je dois acheter du lait et des œufs en rentrant.",
        "La réunion a été déplacée à jeudi après-midi.",
        "Tu peux me renvoyer l'adresse ?",
        "Le colis devrait arriver vendredi.",
        "Merci beaucoup pour ton aide hier.",
    ],
    "it": [
        "Ciao, ci vediamo ancora per pranzo a mezzogiorno?",
        "Devo comprare latte e uova mentre torno a casa.",
        "La riunione è stata spostata a giovedì pomeriggio.",
        "Puoi mandarmi di nuovo l'indirizzo?",
        "Il pacco dovrebbe arrivare venerdì.",
        "Grazie mille per il tuo aiuto ieri.",
    ],
    "pt": [
        "Oi, ainda vamos almoçar ao meio-dia?",
        "Preciso comprar leite e ovos no caminho de casa.",
        "A reunião foi adiada para quinta à tarde.",
        "Você pode me enviar o endereço de novo?",
        "O pacote deve chegar na sexta-feira.",
        "Muito obrigado pela sua ajuda ontem.",
    ],
    "ru": [
        "Привет, мы ещё встречаемся на обед в полдень?",
        "Мне нужно купить молоко и яйца по дороге домой.",
        "Встречу перенесли на четверг после обеда.",
        "Можешь снова прислать мне адрес?",
        "Посылка должна прийти в пятницу.",
        "Большое спасибо за помощь вчера.",
    ],
    "nl": [
        "Hoi, lunchen we nog samen om twaalf uur?",
        "Ik moet onderweg naar huis melk en eieren kopen.",
        "De vergadering is verplaatst naar donderdagmiddag.",
        "Kun je me het adres nog eens sturen?",
        "Het pakket zou vrijdag moeten aankomen.",
        "Heel erg bedankt voor je hulp gisteren.",
    ],
    "pl": [
        "Cześć, spotykamy się jeszcze na lunchu w południe?",
        "Muszę kupić mleko i jajka w drodze do domu.",
        "Spotkanie zostało przeniesione na czwartkowe popołudnie.",
        "Możesz mi jeszcze raz wysłać adres?",
        "Paczka powinna dotrzeć w piątek.",
        "Dziękuję bardzo za wczorajszą pomoc.",
    ],
    "tr": [
        "Merhaba, öğlen yemeği için hâlâ buluşuyor muyuz?",
        "Eve dönerken süt ve yumurta almam gerekiyor.",
        "Toplantı perşembe öğleden sonraya alındı.",
        "Adresi tekrar gönderebilir misin?",
        "Paket cuma günü gelmeli.",
        "Dünkü yardımın için çok teşekkürler.",
    ],
}

ML_VOICES = {
    "es": "es_ES-davefx-medium.onnx",
    "de": "de_DE-thorsten-medium.onnx",
    "fr": "fr_FR-siwis-medium.onnx",
    "it": "it_IT-paola-medium.onnx",
    "pt": "pt_BR-faber-medium.onnx",
    "ru": "ru_RU-dmitri-medium.onnx",
    "nl": "nl_NL-mls-medium.onnx",
    "pl": "pl_PL-darkman-medium.onnx",
    "tr": "tr_TR-dfki-medium.onnx",
}

ESPEAK_VOICES = {
    "en": "en-us", "es": "es", "de": "de", "fr": "fr", "it": "it",
    "pt": "pt-br", "ru": "ru", "nl": "nl", "pl": "pl", "tr": "tr",
}

# --------------------------------------------------------------- audio helpers


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def piper_say(text: str, voice: str, out: Path, speaker: int = 0) -> None:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(PIPER_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        str(PIPER), "-q", "-m", str(VOICES / voice),
        "-f", str(out), "-s", str(speaker),
        "--length_scale", "1.0", "--noise_scale", "0.667", "--noise_w", "0.8",
        "--espeak_data", str(PIPER_DIR / "espeak-ng-data"),
    ]
    subprocess.run(cmd, input=text.encode("utf-8"), check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def espeak_say(text: str, voice: str, out: Path, speed: int = 155, pitch: int = 50) -> None:
    run(["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch),
         "-a", "120", "-w", str(out), text])


def to_16k(src: Path, dst: Path) -> None:
    # Peak-normalise to -3 dBFS so SNR calculations are stable and no clip clips.
    # A little leading silence is realistic (users pause after tapping the mic)
    # and Whisper otherwise returns an empty string for isolated short words.
    run(["sox", str(src), "-r", "16000", "-c", "1", "-b", "16", str(dst),
         "pad", "0.25", "0.25", "gain", "-n", "-3"])


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    return data / 32768.0, sr


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def add_noise(src: Path, dst: Path, snr_db: float, telephony: bool = False) -> None:
    x, sr = read_wav(src)
    rms = float(np.sqrt(np.mean(x * x)))
    noise = np.random.default_rng(1234 + int(snr_db)).normal(0.0, 1.0, len(x))
    noise *= rms / (10.0 ** (snr_db / 20.0)) / max(float(np.sqrt(np.mean(noise * noise))), 1e-12)
    y = x + noise
    peak = float(np.max(np.abs(y)))
    if peak > 0.89:
        y *= 0.89 / peak
    write_wav(dst, y, sr)
    if telephony:
        tmp = dst.with_suffix(".tel.wav")
        run(["sox", str(dst), "--rate", "16000", str(tmp), "highpass", "300", "lowpass", "3400"])
        tmp.replace(dst)


def duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# --------------------------------------------------------------------- builder

def main() -> None:
    for d in (AUDIO, TMP):
        d.mkdir(parents=True, exist_ok=True)
    if not PIPER.exists():
        sys.exit(f"piper not found at {PIPER}; download it first")

    meta: list[dict] = []
    rows_en: list[tuple[str, Path, str]] = []
    rows_noisy: list[tuple[str, Path, str]] = []
    rows_ml: list[tuple[str, Path, str]] = []

    def emit(cid: str, text: str, engine: str, voice: str, lang: str,
             rows: list[tuple[str, Path, str]], category: str,
             speaker: int = 0, out: Path | None = None) -> Path:
        raw = TMP / f"{cid}.raw.wav"
        final = out or (AUDIO / f"{cid}.wav")
        if final.exists() and "--force" not in sys.argv:
            rows.append((cid, final, text))
            meta.append({
                "id": cid, "engine": engine, "voice": voice, "lang": lang,
                "category": category, "duration_s": round(duration(final), 3),
                "text": text, "path": str(final),
            })
            return final
        if final.exists():
            final.unlink()
        if engine == "piper":
            piper_say(text, voice, raw, speaker)
        elif engine == "espeak":
            espeak_say(text, voice, raw)
        else:
            raise ValueError(engine)
        to_16k(raw, final)
        raw.unlink(missing_ok=True)
        rows.append((cid, final, text))
        meta.append({
            "id": cid, "engine": engine, "voice": voice, "lang": lang,
            "category": category, "duration_s": round(duration(final), 3),
            "text": text, "path": str(final),
        })
        return final

    # -------- English: three Piper voices, split across categories
    lessac = "en_US-lessac-medium.onnx"
    alan = "en_GB-alan-medium.onnx"
    ryan = "en_US-ryan-high.onnx"

    for i, text in enumerate(EN_WORDS, 1):
        voice = lessac if i % 2 else alan
        emit(f"en_word_{i:02d}", text, "piper", voice, "en", rows_en, "word")

    for i, text in enumerate(EN_SHORT, 1):
        voice = alan if i % 2 else lessac
        emit(f"en_short_{i:02d}", text, "piper", voice, "en", rows_en, "short")

    for i, text in enumerate(EN_TRICKY, 1):
        voice = alan if i % 2 else lessac
        emit(f"en_tricky_{i:02d}", text, "piper", voice, "en", rows_en, "tricky")

    for i, text in enumerate(EN_NUMBERS, 1):
        emit(f"en_number_{i:02d}", text, "piper", ryan, "en", rows_en, "numbers")

    for i, text in enumerate(EN_LONG, 1):
        emit(f"en_long_{i:02d}", text, "piper", ryan if i % 2 else lessac, "en",
             rows_en, "long")

    # High-quality third voice on a subset, to catch voice-specific behaviour.
    for i, text in enumerate(EN_SHORT[:10], 1):
        emit(f"en_ryan_{i:02d}", text, "piper", ryan, "en", rows_en, "short")

    # espeak-ng: deliberately different prosody / formant synthesis.
    for i, text in enumerate(EN_SHORT[:12], 1):
        emit(f"en_espeak_{i:02d}", text, "espeak", "en-us", "en", rows_en, "espeak",
             out=AUDIO / f"en_espeak_{i:02d}.wav")
    for i, text in enumerate(EN_TRICKY[:6], 1):
        emit(f"en_espeak_tricky_{i:02d}", text, "espeak", "en-us", "en", rows_en,
             "espeak")

    # Noise / narrowband variants of a representative subset.
    noise_sources = [r for r in rows_en if r[0].startswith("en_short_")][:8]
    for i, (cid, path, text) in enumerate(noise_sources, 1):
        for snr in (20.0, 10.0):
            nid = f"en_noise{int(snr):02d}_{i:02d}"
            dst = AUDIO / f"{nid}.wav"
            add_noise(path, dst, snr)
            rows_noisy.append((nid, dst, text))
            meta.append({"id": nid, "engine": "noise", "voice": f"snr{int(snr)}",
                         "lang": "en", "category": "noise", "duration_s": round(duration(dst), 3),
                         "text": text, "path": str(dst)})
    for i, (cid, path, text) in enumerate(noise_sources[:4], 1):
        nid = f"en_phone_{i:02d}"
        dst = AUDIO / f"{nid}.wav"
        add_noise(path, dst, 20.0, telephony=True)
        rows_noisy.append((nid, dst, text))
        meta.append({"id": nid, "engine": "telephone", "voice": "band300-3400",
                     "lang": "en", "category": "telephone", "duration_s": round(duration(dst), 3),
                     "text": text, "path": str(dst)})

    # -------- Multilingual: Piper where the 2023 binary can phonemize the
    # voice, espeak-ng elsewhere (its configs use multi-codepoint IPA that the
    # prebuilt piper rejects).  Both are deterministic and cover the same text.
    PIPER_ML_LANGS = {"nl", "tr"}
    for lang, texts in ML_TEXTS.items():
        if lang in PIPER_ML_LANGS:
            voice = ML_VOICES[lang]
            for i, text in enumerate(texts, 1):
                emit(f"ml_{lang}_piper_{i:02d}", text, "piper", voice, lang, rows_ml,
                     "multilingual")
        for i, text in enumerate(texts, 1):
            emit(f"ml_{lang}_espeak_{i:02d}", text, "espeak", ESPEAK_VOICES[lang],
                 lang, rows_ml, "multilingual-espeak")

    # English phrases through the multilingual model (same audio, useful for
    # comparing en-only vs multilingual checkpoints).
    for i, text in enumerate(EN_SHORT[:10], 1):
        emit(f"ml_en_piper_{i:02d}", text, "piper", lessac, "en", rows_ml,
             "multilingual-en")

    lang_by_id = {m["id"]: m["lang"] for m in meta}

    def write_tsv(path: Path, rows: list[tuple[str, Path, str]], include_lang: bool = False) -> None:
        with path.open("w", encoding="utf-8") as f:
            f.write("# id\twav\treference\tlanguage\n" if include_lang else "# id\twav\treference\n")
            for cid, wav, ref in rows:
                assert "\t" not in ref and "\n" not in ref
                rel = os.path.relpath(wav, BUILD)
                if include_lang:
                    f.write(f"{cid}\t{rel}\t{ref}\t{lang_by_id.get(cid, '')}\n")
                else:
                    f.write(f"{cid}\t{rel}\t{ref}\n")

    # Deduplicate while preserving order (a row may appear in multiple manifests).
    def dedup(rows: list[tuple[str, Path, str]]) -> list[tuple[str, Path, str]]:
        seen, out = set(), []
        for r in rows:
            if r[0] in seen:
                continue
            seen.add(r[0])
            out.append(r)
        return out

    write_tsv(CORPUS / "en.tsv", dedup(rows_en))
    write_tsv(CORPUS / "en_noisy.tsv", dedup(rows_noisy))
    write_tsv(CORPUS / "ml.tsv", dedup(rows_ml), include_lang=True)
    write_tsv(CORPUS / "en_all.tsv", dedup(rows_en + rows_noisy))

    # Per-language manifests for forced-language scoring.
    by_lang: dict[str, list[tuple[str, Path, str]]] = {}
    for row in dedup(rows_ml):
        lang = row[0].split("_")[1]
        by_lang.setdefault(lang, []).append(row)
    for lang, rows in by_lang.items():
        write_tsv(CORPUS / f"ml_{lang}.tsv", rows)

    with (CORPUS / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    total = sum(m["duration_s"] for m in meta)
    print(f"generated {len(meta)} clips, {total:.1f}s audio")
    print(f"  en:        {len(dedup(rows_en))} clips")
    print(f"  en_noisy:  {len(dedup(rows_noisy))} clips")
    print(f"  ml:        {len(dedup(rows_ml))} clips")
    print(f"  manifests: {CORPUS}")


if __name__ == "__main__":
    main()
