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


def test_rvc_used_when_persona_has_model(main, tmp_path, monkeypatch):
    fake = FakeRVC()
    monkeypatch.setattr(main, "rvc", fake)
    raw, out = tmp_path / "raw.wav", tmp_path / "out.wav"
    _wav(raw)
    vc = VoiceConfig("mykyta", 1.0, rvc_model=tmp_path / "m.pth", rvc_pitch=2)
    t = {}
    assert main._postprocess_voice(str(raw), str(out), vc, t)
    assert fake.calls[0]["pitch"] == 2 and fake.calls[0]["model"].endswith("m.pth")
    assert t["rvc"] == 0.42
    assert out.exists() and not raw.exists()  # сирий файл прибрано


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_rvc_failure_falls_back_to_ffmpeg(main, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "rvc", FakeRVC(fail=True))
    raw, out = tmp_path / "raw.wav", tmp_path / "out.wav"
    _wav(raw)
    vc = VoiceConfig("mykyta", 1.0, rvc_model=tmp_path / "m.pth")
    assert main._postprocess_voice(str(raw), str(out), vc)
    assert out.stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="потрібен ffmpeg")
def test_plain_persona_gets_pitch_shift_without_rvc(main, tmp_path, monkeypatch):
    fake = FakeRVC()
    monkeypatch.setattr(main, "rvc", fake)
    raw, out = tmp_path / "raw.wav", tmp_path / "out.wav"
    _wav(raw)
    assert main._postprocess_voice(str(raw), str(out), VoiceConfig("mykyta", 0.88))
    assert not fake.calls  # Шевченко без RVC-моделі — RVC не чіпаємо
    assert out.stat().st_size > 0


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
