"""Клієнт до rvc_worker.py: тримає процес-перетворювач живим і передає йому файли.

Applio працює у власному Python-середовищі (інші версії torch/numpy, ніж у бекенду),
тому ми не імпортуємо його, а запускаємо окремим процесом і спілкуємось через stdin/stdout.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

WORKER = Path(__file__).resolve().parent / "rvc_worker.py"


def find_applio_python(applio_dir: Path) -> Path | None:
    """Python з середовища Applio: env\\python.exe (Windows-інсталятор) або .venv/bin/python (наш серверний скрипт)."""
    for rel in ("env/python.exe", "env/bin/python", ".venv/bin/python", ".venv/Scripts/python.exe"):
        p = applio_dir / rel
        if p.is_file():
            return p
    return None


class RVCError(RuntimeError):
    pass


class RVCWorker:
    def __init__(self, applio_dir: Path, python: Path | None = None, start_timeout: float = 180,
                 request_timeout: float = 120, warmup_model: str = "", worker_script: Path = WORKER):
        self.applio_dir = Path(applio_dir)
        self.python = Path(python) if python else find_applio_python(self.applio_dir)
        if self.python is None:
            raise RVCError(f"Не знайшов Python Applio в {self.applio_dir} (env\\python.exe або .venv/bin/python)")
        self.start_timeout = start_timeout
        self.request_timeout = request_timeout
        self.warmup_model = warmup_model
        self.worker_script = worker_script
        self.device = None
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0

    # ── процес ────────────────────────────────────────────────
    def start(self) -> None:
        cmd = [str(self.python), str(self.worker_script), "--applio-dir", str(self.applio_dir)]
        if self.warmup_model:
            cmd += ["--warmup-model", self.warmup_model]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", MPLBACKEND="Agg")
        # менше фрагментації відеопам'яті — коли її впритул, це рятує від CUDA out of memory
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        # ffmpeg.exe з Applio на Windows
        env["PATH"] = str(self.applio_dir) + os.pathsep + env.get("PATH", "")
        self._proc = subprocess.Popen(
            cmd, cwd=str(self.applio_dir), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None,  # логи Applio — у консоль бекенду
            text=True, encoding="utf-8", bufsize=1,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self._proc, self._lines), daemon=True).start()
        msg = self._read(self.start_timeout, "старту")
        if not msg.get("ready"):
            self.stop()
            raise RVCError(f"RVC-воркер не стартував: {msg.get('error')}")
        self.device = msg.get("device")

    @staticmethod
    def _reader(proc: subprocess.Popen, out: queue.Queue) -> None:
        for line in proc.stdout:
            line = line.strip()
            if line:
                out.put(line)
        out.put(None)  # процес завершився

    def _read(self, timeout: float, what: str) -> dict:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            self.stop()
            raise RVCError(f"RVC-воркер не відповів за {timeout:.0f} с ({what})") from None
        if line is None:
            raise RVCError(f"RVC-воркер завершився (код {self._proc.poll() if self._proc else '?'})")
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            raise RVCError(f"Незрозуміла відповідь воркера: {line[:200]}") from None

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None

    # ── запити ────────────────────────────────────────────────
    def convert(self, input_wav: str, output_wav: str, model: str, index: str = "", pitch: int = 0,
                index_rate: float = 0.5, protect: float = 0.33) -> float:
        """Перетворює голос у input_wav на голос моделі. Повертає час у секундах. Кидає RVCError."""
        with self._lock:  # одна відеокарта — запити по черзі
            if not self.alive():
                self.start()  # перший виклик або воркер упав — піднімаємо заново
            self._next_id += 1
            req = {"id": self._next_id, "input": str(input_wav), "output": str(output_wav), "model": str(model),
                   "index": str(index or ""), "pitch": pitch, "index_rate": index_rate, "protect": protect}
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            while True:
                msg = self._read(self.request_timeout, "конвертації")
                if msg.get("id") == req["id"]:
                    break
            if not msg.get("ok"):
                raise RVCError(msg.get("error") or "невідома помилка RVC")
            return float(msg.get("seconds", 0))


if __name__ == "__main__":  # ручна перевірка: python voice_rvc.py <applio_dir> <model.pth> <index> <in.wav> <out.wav> [pitch]
    a = sys.argv[1:]
    w = RVCWorker(Path(a[0]))
    w.start()
    print("device:", w.device)
    print("seconds:", w.convert(a[3], a[4], a[1], a[2], int(a[5]) if len(a) > 5 else 0))
    w.stop()
