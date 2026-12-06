"""Логіка голосу в main.py (RVC / відкат на ffmpeg / запуск воркера) без важких залежностей:
torch, ollama, fastapi тощо підміняються заглушками."""

import importlib
import json
import shutil
import sys
import types
import wave

import pytest

from persona_voice import VoiceConfig
from voice_rvc import RVCError


def _stub_modules(monkeypatch):
    class _App:
        def __init__(self, *a, **k): ...
        def add_middleware(self, *a, **k): ...
        def mount(self, *a, **k): ...
        def _deco(self, *a, **k):
            return lambda f: f
        get = websocket = _deco

    stubs = {
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
        "ollama": types.SimpleNamespace(),
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *a, **k: None),
        "fastapi": types.SimpleNamespace(FastAPI=_App, HTTPException=Exception, WebSocket=object,
                                    WebSocketDisconnect=Exception),
        "fastapi.middleware": types.SimpleNamespace(),
        "fastapi.middleware.cors": types.SimpleNamespace(CORSMiddleware=object),
        "fastapi.staticfiles": types.SimpleNamespace(StaticFiles=lambda **k: None),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.fixture
def main(monkeypatch, tmp_path):
    _stub_modules(monkeypatch)
    monkeypatch.setenv("APPLIO_DIR", str(tmp_path / "Applio"))
    monkeypatch.setenv("RVC_MODELS_DIR", str(tmp_path / "rvc"))
    monkeypatch.delenv("RVC_ENABLED", raising=False)
    sys.modules.pop("main", None)
    m = importlib.import_module("main")
    monkeypatch.setattr(m, "PERSONAS_DIR", tmp_path / "personas")
    (tmp_path / "personas").mkdir()
    yield m
    sys.modules.pop("main", None)


def _wav(path, rate=22050):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x10\x00" * rate)


class FakeRVC:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def convert(self, inp, out, **kw):
        self.calls.append(kw)
        if self.fail:
            raise RVCError("boom")
        shutil.copy(inp, out)
        return 0.42


def _fake_tts(main, monkeypatch):
    def tts(text, path, voice="mykyta"):
        _wav(path)
        return True
    monkeypatch.setattr(main, "_tts_sentence", tts)


def _sentence(main, text, part, vc, timings):
    """Обидва кроки конвеєра для одного речення: TTS -> голос постаті."""
    raw = str(part) + ".tts.wav"
    assert main._tts_stage(text, raw, vc)
    return main._voice_stage(raw, str(part), vc, timings)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_rvc_applied_per_sentence(main, tmp_path, monkeypatch):
    fake = FakeRVC()
    monkeypatch.setattr(main, "rvc", fake)
    _fake_tts(main, monkeypatch)
    vc = VoiceConfig("mykyta", 1.0, rvc_model=tmp_path / "m.pth", rvc_pitch=2)
    t = {}
    part = tmp_path / "part00.wav"
    assert _sentence(main, "Речення.", part, vc, t)
    assert fake.calls[0]["pitch"] == 2 and fake.calls[0]["model"].endswith("m.pth")
    assert t["rvc"] == 0.42
    with wave.open(str(part)) as w:  # приведено до спільного формату для склейки і для браузера
        assert w.getframerate() == main.RVC_SAMPLE_RATE and w.getsampwidth() == 2
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".wav") == ["part00.wav"]  # проміжні прибрано

    # після склейки речень голос уже готовий — postprocess лише переносить файл
    raw, out = tmp_path / "raw.wav", tmp_path / "out.wav"
    shutil.copy(part, raw)
    assert main._postprocess_voice(str(raw), str(out))
    assert out.exists() and not raw.exists() and len(fake.calls) == 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_rvc_failure_keeps_plain_tts_sentence(main, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "rvc", FakeRVC(fail=True))
    _fake_tts(main, monkeypatch)
    vc = VoiceConfig("mykyta", 1.0, rvc_model=tmp_path / "m.pth")
    t = {}
    part = tmp_path / "part00.wav"
    assert _sentence(main, "Речення.", part, vc, t)
    assert t["rvc_failed"] == 1 and part.stat().st_size > 0
    with wave.open(str(part)) as w:  # той самий формат, що й речення після RVC — склеюються без помилок
        assert w.getframerate() == main.RVC_SAMPLE_RATE


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_without_rvc_sentence_gets_pitch_shift(main, tmp_path, monkeypatch):
    fake = FakeRVC()
    monkeypatch.setattr(main, "rvc", fake)
    _fake_tts(main, monkeypatch)
    part = tmp_path / "part00.wav"
    assert _sentence(main, "Речення.", part, VoiceConfig("mykyta", 0.88), {})
    assert not fake.calls  # Шевченко без RVC-моделі — RVC не чіпаємо
    with wave.open(str(part)) as w:
        assert w.getframerate() == main.RVC_SAMPLE_RATE and w.getnframes() > 0


def test_public_persona_lists_clips_for_streaming(main, tmp_path, monkeypatch):
    import video_processor as vp

    pool = tmp_path / "pool"
    (pool / "stetsko").mkdir(parents=True)
    (pool / "stetsko" / "clip_0.mp4").write_bytes(b"x")
    monkeypatch.setattr(vp, "VIDEO_POOL_DIR", pool)
    monkeypatch.setattr(main, "STREAM_AUDIO", True)
    assert main._public_persona({"id": "stetsko"})["clips"] == ["/clips/stetsko/clip_0.mp4"]
    assert main._public_persona({"id": "stetsko", "video": False})["clips"] == []
    assert main._public_persona({"id": "nobody"})["clips"] == []
    monkeypatch.setattr(main, "STREAM_AUDIO", False)
    assert main._public_persona({"id": "stetsko"})["clips"] == []


def test_start_rvc_skipped_without_models(main, capsys):
    main._start_rvc()
    assert main.rvc is None
    assert "Жодна персона" in capsys.readouterr().out


def test_start_rvc_without_applio_warns(main, tmp_path, capsys):
    (tmp_path / "rvc").mkdir()
    (tmp_path / "rvc" / "m.pth").write_bytes(b"x")
    (tmp_path / "personas" / "p.json").write_text(json.dumps({"id": "p", "voice": {"rvc_model": "m.pth"}}))
    main._start_rvc()
    assert main.rvc is None
    assert "Applio не знайдено" in capsys.readouterr().out


def _ws(headers, scheme="ws"):
    return types.SimpleNamespace(headers=headers, url=types.SimpleNamespace(scheme=scheme))


def test_public_base_url_direct(main, monkeypatch):
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    assert main._public_base_url(_ws({"host": "10.0.0.5:8000"})) == "http://10.0.0.5:8000"
    assert main._public_base_url(_ws({"host": "x"}, scheme="wss")) == "https://x"


def test_public_base_url_behind_proxy(main, monkeypatch):
    monkeypatch.delenv("PUBLIC_BASE_URL", raising=False)
    ws = _ws({"host": "192.168.1.50", "x-forwarded-proto": "https"})
    assert main._public_base_url(ws) == "https://192.168.1.50"  # без змішаного http-контенту
    ws = _ws({"host": "backend:8000", "x-forwarded-proto": "https, http", "x-forwarded-host": "museum.local"})
    assert main._public_base_url(ws) == "https://museum.local"
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://kiosk.example/")
    assert main._public_base_url(ws) == "https://kiosk.example"


def test_role_reminder_is_last_in_system_prompt(main):
    msgs = main._build_messages({"id": "nobody", "system_prompt": "Ти — постать."}, [], "Де ви народилися?")
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].rstrip().endswith(main.ROLE_REMINDER)
    assert msgs[-1] == {"role": "user", "content": "Де ви народилися?"}


def test_lead_silence_padded_at_start(main, tmp_path):
    p = tmp_path / "a.wav"
    _wav(p, rate=44100)
    with wave.open(str(p)) as w:
        before, audio = w.getnframes(), w.readframes(w.getnframes())
    main._pad_lead_silence(str(p), 400)
    with wave.open(str(p)) as w:
        pad = int(44100 * 0.4)
        assert w.getnframes() == before + pad and w.getframerate() == 44100
        data = w.readframes(w.getnframes())
    assert data[: pad * 2] == b"\x00" * (pad * 2) and data[pad * 2:] == audio


def test_lead_silence_ignores_broken_file(main, tmp_path, capsys):
    p = tmp_path / "bad.wav"
    p.write_bytes(b"not a wav")
    main._pad_lead_silence(str(p), 400)
    assert p.read_bytes() == b"not a wav" and "Тиша" in capsys.readouterr().out
