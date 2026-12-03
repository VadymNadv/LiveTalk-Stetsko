import os
import wave

from pipeline import concat_wavs, generate_reply

RATE = 22050


def write_wav(path, n_frames=RATE // 10, rate=RATE):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * n_frames)


def fake_synth(calls):
    def synth(text, path):
        calls.append(text)
        write_wav(path)
        return True

    return synth


def fake_llm(*replies, truncated=False):
    """Кожен виклик повертає наступну відповідь, розбиту на токени."""
    calls = []

    def stream(messages):
        calls.append(messages)
        text = replies[min(len(calls) - 1, len(replies) - 1)]
        for tok in text.split(" "):
            yield tok + " ", None
        yield "", ("length" if truncated else "stop")

    return stream, calls


def frames(path):
    with wave.open(path) as w:
        return w.getnframes()


def test_each_sentence_synthesized_and_concatenated(tmp_path):
    llm, _ = fake_llm("Слава Богу, друже мій! Я Тарас Шевченко, поет. Питай, що хочеш.")
    tts_calls = []
    out = str(tmp_path / "out.wav")
    shown = []

    reply = generate_reply([{"role": "user", "content": "привіт"}], llm, fake_synth(tts_calls), out, on_text=shown.append)

    assert tts_calls == ["Слава Богу, друже мій!", "Я Тарас Шевченко, поет.", "Питай, що хочеш."]
    assert reply.audio_ok
    assert reply.text == " ".join(tts_calls)
    assert shown == [reply.text]
    assert frames(out) > 3 * (RATE // 10)  # три речення + паузи
    assert not list(tmp_path.glob("*.part*"))  # тимчасові частини прибрані


def test_truncated_tail_is_not_spoken(tmp_path):
    llm, _ = fake_llm("Перше речення тут готове. А друге обірва", truncated=True)
    tts_calls = []
    reply = generate_reply([], llm, fake_synth(tts_calls), str(tmp_path / "o.wav"))
    assert tts_calls == ["Перше речення тут готове."]
    assert reply.text == "Перше речення тут готове."


def test_russian_answer_is_retried_in_ukrainian(tmp_path):
    llm, calls = fake_llm("Привет, что ты хочешь знать?", "Привіт, що ти хочеш знати?")
    tts_calls = []
    reply = generate_reply([{"role": "user", "content": "x"}], llm, fake_synth(tts_calls), str(tmp_path / "o.wav"))

    assert len(calls) == 2
    assert calls[1][-1]["role"] == "system"  # додано інструкцію про мову
    assert tts_calls == ["Привіт, що ти хочеш знати?"]  # російську не озвучували
    assert reply.timings["language_retries"] == 1


def test_tts_failure_reported(tmp_path):
    llm, _ = fake_llm("Ось нормальне речення. І ще одне речення.")
    reply = generate_reply([], llm, lambda text, path: False, str(tmp_path / "o.wav"))
    assert not reply.audio_ok
    assert reply.text


def test_concat_rejects_mismatched_rates(tmp_path):
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    write_wav(a, rate=22050)
    write_wav(b, rate=16000)
    try:
        concat_wavs([a, b], str(tmp_path / "o.wav"))
    except ValueError:
        pass
    else:
        raise AssertionError("очікувалась помилка")


def test_two_stage_pipeline_overlaps_and_streams_in_order(tmp_path):
    """Поки post (RVC) обробляє речення N, synth (TTS) уже озвучує N+1; on_part — по порядку."""
    import threading
    import time

    llm, _ = fake_llm("Перше речення тут готове. Друге речення теж є. Третє речення наостанок.")
    events, parts = [], []
    lock = threading.Lock()

    def synth(text, path):
        with lock:
            events.append(("synth+", path))
        time.sleep(0.15)
        write_wav(path)
        with lock:
            events.append(("synth-", path))
        return True

    def post(raw, out):
        with lock:
            events.append(("post+", out))
        time.sleep(0.15)
        write_wav(out)
        return True

    reply = generate_reply([], llm, synth, str(tmp_path / "o.wav"), post=post,
                           on_part=lambda i, p: parts.append((i, os.path.exists(p))))

    assert reply.audio_ok and reply.streamed == 3
    assert parts == [(0, True), (1, True), (2, True)]  # по порядку, файл існує на момент виклику
    # synth другого речення почався раніше, ніж post першого закінчився -> кроки йдуть паралельно
    i_post0 = next(k for k, e in enumerate(events) if e[0] == "post+")
    i_synth1 = [k for k, e in enumerate(events) if e[0] == "synth+"][1]
    assert i_synth1 < i_post0 + 2
    assert frames(str(tmp_path / "o.wav")) > 3 * (RATE // 10)
    assert not list(tmp_path.glob("*.part*"))


def test_failed_sentence_is_skipped_not_streamed(tmp_path):
    llm, _ = fake_llm("Перше речення тут готове. Друге речення теж є. Третє речення наостанок.")
    parts = []

    def post(raw, out):
        if "part01" in out:
            return False  # RVC і запасний варіант не впоралися з другим реченням
        write_wav(out)
        return True

    reply = generate_reply([], llm, fake_synth([]), str(tmp_path / "o.wav"), post=post,
                           on_part=lambda i, p: parts.append(i))
    assert parts == [0, 2]
    assert reply.streamed == 2 and reply.audio_ok


def test_wrong_language_retry_does_not_stream_first_attempt(tmp_path):
    llm, calls = fake_llm("Привет, как ты сегодня? Что хочешь знать?", "Привіт, як ти сьогодні? Що хочеш знати?")
    parts = []
    reply = generate_reply([{"role": "user", "content": "x"}], llm, fake_synth([]), str(tmp_path / "o.wav"),
                           on_part=lambda i, p: parts.append(i))
    assert len(calls) == 2
    assert reply.text.startswith("Привіт")
    assert parts == [0, 1] and reply.streamed == 2  # віддано лише українську спробу
