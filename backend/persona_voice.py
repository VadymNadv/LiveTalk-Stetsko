"""Налаштування голосу персони з її JSON (секція "voice"). Чистий модуль — без важких залежностей.

Приклад:
    "voice": {
        "tts": "mykyta",                         # голос ukrainian-tts
        "tts_pitch": 1.0,                        # ffmpeg-пониження тону (якщо RVC нема або він впав)
        "rvc_model": "stetsko/stetsko_180e.pth", # відносно backend/models/rvc/ (або абсолютний шлях)
        "rvc_index": "stetsko/stetsko.index",
        "rvc_pitch": 2,                          # півтони: Микита ~133 Гц -> Стецько ~150 Гц
        "rvc_index_rate": 0.5,
        "rvc_protect": 0.33
    },
    "video": false                               # нема відео-пулу для цієї постаті -> лише аудіо
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VoiceConfig:
    tts_voice: str
    tts_pitch: float
    rvc_model: Path | None = None
    rvc_index: Path | None = None
    rvc_pitch: int = 0
    rvc_index_rate: float = 0.5
    rvc_protect: float = 0.33
    video: bool = True

    @property
    def uses_rvc(self) -> bool:
        return self.rvc_model is not None


def _resolve(value: str | None, base: Path) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else base / p


def voice_config(persona: dict, rvc_models_dir: Path, default_voice: str, default_pitch: float) -> VoiceConfig:
    v = persona.get("voice") or {}
    model = _resolve(v.get("rvc_model"), rvc_models_dir)
    index = _resolve(v.get("rvc_index"), rvc_models_dir)
    if model is not None and not model.is_file():
        print(f"⚠️ RVC-модель для '{persona.get('id')}' не знайдена: {model} — буде звичайний TTS")
        model = index = None
    if index is not None and not index.is_file():
        print(f"⚠️ RVC index не знайдено: {index} — конвертую без index (трохи гірше)")
        index = None
    return VoiceConfig(
        tts_voice=v.get("tts", default_voice),
        # з RVC тон регулює сама модель, тому ffmpeg-пониження за замовчуванням вимкнене
        tts_pitch=float(v.get("tts_pitch", 1.0 if model else default_pitch)),
        rvc_model=model,
        rvc_index=index,
        rvc_pitch=int(v.get("rvc_pitch", 0)),
        rvc_index_rate=float(v.get("rvc_index_rate", 0.5)),
        rvc_protect=float(v.get("rvc_protect", 0.33)),
        video=bool(persona.get("video", True)),
    )
