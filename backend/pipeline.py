"""Конвеєр відповіді: LLM стрімить текст, і кожне завершене речення одразу йде в TTS,
поки модель дописує наступні. Без важких імпортів — LLM і TTS передаються функціями,
тому модуль легко тестувати."""

from __future__ import annotations

import os
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from text_utils import SentenceBuffer, looks_non_cyrillic, looks_russian

# (шматок тексту, done_reason або None). done_reason == "length" — обрізано лімітом токенів
LLMStream = Callable[[list[dict]], Iterable[tuple[str, str | None]]]
SynthFn = Callable[[str, str], bool]  # (речення, шлях до wav) -> ok

LANGUAGE_FIX = (
    "Ти щойно відповів не українською. Повтори ту саму думку виключно українською мовою, "
    "без жодного російського чи англійського слова."
)
PAUSE_BETWEEN_SENTENCES = 0.12  # сек


@dataclass
class Reply:
    text: str
    audio_ok: bool
    timings: dict[str, float] = field(default_factory=dict)


def _run_stream(stream: Iterable[tuple[str, str | None]]) -> Iterator[tuple[str, bool]]:
    """Перетворює потік токенів на потік речень. bool — чи це хвіст обрізаної відповіді."""
    buf = SentenceBuffer()
    done_reason = None
    for chunk, reason in stream:
        if reason:
            done_reason = reason
        for sentence in buf.feed(chunk):
            yield sentence, False
    tail = buf.flush(complete=done_reason != "length")
    if tail:
        yield tail, True


def concat_wavs(paths: list[str], out_path: str, pause: float = PAUSE_BETWEEN_SENTENCES) -> bool:
    """Склеює PCM wav-файли з однаковими параметрами, вставляючи коротку паузу."""
    params = None
    frames = []
    for p in paths:
        with wave.open(p, "rb") as w:
            cur = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if params is None:
                params = cur
            elif cur != params:
                raise ValueError(f"Різні параметри wav: {cur} != {params}")
            frames.append(w.readframes(w.getnframes()))
    if params is None:
        return False
    channels, width, rate = params
    silence = b"\x00" * int(rate * pause) * channels * width
    with wave.open(out_path, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(silence.join(frames))
    return True


def generate_reply(
    messages: list[dict],
    llm_stream: LLMStream,
    synth: SynthFn,
    raw_out_path: str,
    max_language_retries: int = 1,
    on_text: Callable[[str], None] | None = None,
) -> Reply:
    """Генерує текст відповіді й озвучує його в raw_out_path (ще без пост-обробки голосу)."""
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    attempt_messages = messages

    for attempt in range(max_language_retries + 1):
        sentences: list[str] = []
        parts: list[str] = []
        futures: list[Future] = []
        first_token_at = None

        def _timed_stream(msgs: list[dict]):
            nonlocal first_token_at
            for chunk, reason in llm_stream(msgs):
                if first_token_at is None and chunk:
                    first_token_at = time.perf_counter()
                yield chunk, reason

        # один воркер: TTS не паралелиться, але працює ОДНОЧАСНО з генерацією LLM
        with ThreadPoolExecutor(max_workers=1) as pool:
            for i, (sentence, _is_tail) in enumerate(_run_stream(_timed_stream(attempt_messages))):
                # перше речення вже видно — якщо мова не та, не витрачаємо час на TTS
                if i == 0 and attempt < max_language_retries and _wrong_language(sentence):
                    break
                part = f"{raw_out_path}.part{i:02d}.wav"
                sentences.append(sentence)
                parts.append(part)
                futures.append(pool.submit(_timed_synth, synth, sentence, part, timings, t0))

            text = " ".join(sentences).strip()
            if first_token_at is not None:
                timings.setdefault("llm_first_token", first_token_at - t0)
            timings["llm_total"] = time.perf_counter() - t0

            retry = attempt < max_language_retries and (not text or _wrong_language(text))
            if not retry and on_text is not None:
                on_text(text)  # текст показуємо одразу, не чекаючи кінця TTS
            results = [f.result() for f in futures]

        if retry:
            _cleanup(parts)
            attempt_messages = messages + [{"role": "system", "content": LANGUAGE_FIX}]
            timings["language_retries"] = attempt + 1
            continue
        break

    ok_parts = [p for p, ok in zip(parts, results, strict=True) if ok and os.path.exists(p)]
    try:
        audio_ok = bool(ok_parts) and len(ok_parts) == len(parts) and concat_wavs(ok_parts, raw_out_path)
    except Exception as e:
        print(f"⚠️ Склейка аудіо: {e}")
        audio_ok = False
    finally:
        _cleanup(parts)

    timings["total"] = time.perf_counter() - t0
    return Reply(text=text, audio_ok=audio_ok, timings=timings)


def _wrong_language(text: str) -> bool:
    return looks_russian(text) or looks_non_cyrillic(text)


def _timed_synth(synth: SynthFn, sentence: str, path: str, timings: dict, t0: float) -> bool:
    ok = synth(sentence, path)
    timings.setdefault("first_sentence_audio", time.perf_counter() - t0)
    return ok


def _cleanup(paths: list[str]) -> None:
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass
