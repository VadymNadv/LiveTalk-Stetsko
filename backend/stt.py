"""Розпізнавання мови: faster-whisper (швидше в 2-4 рази) з фолбеком на openai-whisper."""

from __future__ import annotations

import os
import threading
import time

import numpy as np


class SpeechToText:
    def __init__(self, device: str, model_size: str | None = None, engine: str | None = None):
        self.device = device
        # medium добре знає українську, але на CPU дуже повільний
        self.model_size = model_size or os.getenv("WHISPER_MODEL") or ("medium" if device == "cuda" else "small")
        self.beam_size = int(os.getenv("WHISPER_BEAM_SIZE", "1"))
        self.engine = None
        self._model = None
        self._lock = threading.Lock()  # модель не потокобезпечна
        self._load(engine or os.getenv("STT_ENGINE", "auto"))

    def _load(self, engine: str) -> None:
        if engine in ("auto", "faster-whisper"):
            try:
                from faster_whisper import WhisperModel

                # int8_float16 на GPU — удвічі менше відеопам'яті майже без втрати якості
                compute_type = os.getenv("WHISPER_COMPUTE_TYPE") or ("float16" if self.device == "cuda" else "int8")
                # на процесорі faster-whisper бере лише 4 потоки; WHISPER_CPU_THREADS=8 — швидше на 8+ ядрах
                threads = int(os.getenv("WHISPER_CPU_THREADS", "0"))
                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=compute_type, cpu_threads=threads
                )
                self.engine = "faster-whisper"
                return
            except Exception as e:  # не встановлено або нема CUDA-бібліотек для ctranslate2
                if engine == "faster-whisper":
                    raise
                print(f"⚠️ faster-whisper недоступний ({e}), використовую openai-whisper")

        import whisper

        self._model = whisper.load_model(self.model_size, device=self.device)
        self.engine = "openai-whisper"

    def transcribe(self, audio, prompt: str | None = None) -> str:
        """audio — шлях до файлу або float32 numpy-масив 16 кГц.
        prompt — підказка зі словами, які мають прозвучати (імена, назви): Whisper пише їх правильно."""
        with self._lock:
            if self.engine == "faster-whisper":
                segments, _ = self._model.transcribe(
                    audio,
                    language="uk",
                    beam_size=self.beam_size,
                    vad_filter=True,  # відрізає тишу на початку/в кінці — менше роботи
                    condition_on_previous_text=False,
                    initial_prompt=prompt or None,
                )
                return "".join(s.text for s in segments).strip()

            result = self._model.transcribe(
                audio,
                language="uk",
                task="transcribe",
                fp16=(self.device == "cuda"),
                beam_size=self.beam_size if self.beam_size > 1 else None,
                condition_on_previous_text=False,
                initial_prompt=prompt or None,
            )
            return result["text"].strip()

    def warmup(self) -> float:
        """Перший прохід на GPU повільний (ініціалізація ядер) — робимо його на старті."""
        start = time.perf_counter()
        silence = np.zeros(16000, dtype=np.float32)
        try:
            self.transcribe(silence)
        except Exception as e:
            print(f"⚠️ Прогрів STT: {e}")
        return time.perf_counter() - start
