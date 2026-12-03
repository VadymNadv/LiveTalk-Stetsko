import os
import sys
import wave
from pathlib import Path

import pytest

from voice_rvc import RVCError, RVCWorker, find_applio_python

FAKE_INFER = '''
import os, shutil, sys
print("Applio noise on stdout")          # має піти в stderr, а не зламати протокол
os.write(1, b"C-level noise\\n")

class _Cfg:
    device = "cpu"

class VoiceConverter:
    def __init__(self):
        self.config = _Cfg()
        self.loads = 0
        self.model = None
    def get_vc(self, model, sid):
        if model != self.model:
            self.model = model
            self.loads += 1
    def convert_audio(self, audio_input_path, audio_output_path, model_path, index_path, pitch, **kw):
        self.get_vc(model_path, 0)
        print("Converting", audio_input_path)
        if "boom" in audio_input_path:
            raise ValueError("fake failure")
        if "oom" in audio_input_path and not getattr(self, "_oomed", False):
            self._oomed = True
            raise RuntimeError("CUDA out of memory. Tried to allocate 104.00 MiB")
        if pitch == 99:
            return  # "успіх" без файлу
        shutil.copy(audio_input_path, audio_output_path)
        with open(audio_output_path + ".meta", "w") as f:
            f.write(f"{pitch} {self.loads} {os.getcwd()}")
'''


@pytest.fixture
def applio(tmp_path):
    root = tmp_path / "Applio"
    (root / "rvc" / "infer").mkdir(parents=True)
    for pkg in (root / "rvc", root / "rvc" / "infer"):
        (pkg / "__init__.py").write_text("")
    (root / "rvc" / "infer" / "infer.py").write_text(FAKE_INFER)
    (root / "faiss.py").write_text("def read_index(path):\n    raise RuntimeError('fake faiss')\n")
    venv_bin = root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    os.symlink(sys.executable, venv_bin / "python")
    return root


def make_wav(path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 1600)


def test_find_python(applio):
    assert find_applio_python(applio) == applio / ".venv" / "bin" / "python"


def test_convert_roundtrip_keeps_model_loaded(applio, tmp_path):
    src = tmp_path / "in.wav"
    make_wav(src)
    w = RVCWorker(applio, start_timeout=30, request_timeout=30)
    try:
        for i in range(3):
            out = tmp_path / f"out{i}.wav"
            w.convert(str(src), str(out), model="m.pth", pitch=2)
            assert out.read_bytes() == src.read_bytes()
        pitch, loads, cwd = (tmp_path / "out2.wav.meta").read_text().split(" ", 2)
        assert pitch == "2"
        assert loads == "1"  # модель завантажена один раз на всі запити
        assert Path(cwd).resolve() == applio.resolve()  # воркер працює з папки Applio
    finally:
        w.stop()


def test_error_is_reported_and_worker_survives(applio, tmp_path):
    src = tmp_path / "boom.wav"
    make_wav(src)
    ok = tmp_path / "ok.wav"
    make_wav(ok)
    w = RVCWorker(applio, start_timeout=30, request_timeout=30)
    try:
        with pytest.raises(RVCError, match="fake failure"):
            w.convert(str(src), str(tmp_path / "x.wav"), model="m.pth")
        w.convert(str(ok), str(tmp_path / "y.wav"), model="m.pth")  # після помилки працює далі
        with pytest.raises(RVCError, match="не створив"):
            w.convert(str(ok), str(tmp_path / "z.wav"), model="m.pth", pitch=99)
    finally:
        w.stop()


def test_restarts_after_crash(applio, tmp_path):
    src = tmp_path / "in.wav"
    make_wav(src)
    w = RVCWorker(applio, start_timeout=30, request_timeout=30)
    try:
        w.convert(str(src), str(tmp_path / "a.wav"), model="m.pth")
        w._proc.kill()
        w._proc.wait()
        w.convert(str(src), str(tmp_path / "b.wav"), model="m.pth")  # піднявся сам
        assert (tmp_path / "b.wav").exists()
    finally:
        w.stop()


def test_broken_applio_fails_fast(tmp_path):
    root = tmp_path / "Applio"
    (root / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, root / ".venv" / "bin" / "python")
    w = RVCWorker(root, start_timeout=30)
    with pytest.raises(RVCError, match="не стартував"):
        w.start()


def test_missing_python(tmp_path):
    with pytest.raises(RVCError, match="Не знайшов Python"):
        RVCWorker(tmp_path)


def test_index_cache_reads_once(tmp_path):
    import types

    from rvc_worker import install_index_cache

    reads = []

    class FakeIndex:
        ntotal = 3

        def __init__(self):
            self.recon = 0

        def reconstruct_n(self, start, n):
            self.recon += 1
            return [start, n]

        def search(self, q, k):
            return ("score", "ix")

    def read_index(path):
        reads.append(path)
        return FakeIndex()

    faiss = types.SimpleNamespace(read_index=read_index)
    install_index_cache(faiss)
    install_index_cache(faiss)  # повторна установка не обгортає вдруге
    f = tmp_path / "a.index"
    f.write_bytes(b"x")
    a = faiss.read_index(str(f))
    b = faiss.read_index(str(f))
    assert a is b and len(reads) == 1
    assert a.reconstruct_n(0, 3) is a.reconstruct_n(0, 3)
    assert a._index.recon == 1  # вектори розгорнуто один раз
    assert a.search(None, 8) == ("score", "ix")  # решта методів проксіюється
    os.utime(f, (1, 1))  # файл змінився -> перечитуємо
    faiss.read_index(str(f))
    assert len(reads) == 2


def test_out_of_memory_is_retried_once(applio, tmp_path):
    src = tmp_path / "oom.wav"
    make_wav(src)
    w = RVCWorker(applio, start_timeout=30, request_timeout=30)
    try:
        out = tmp_path / "out.wav"
        w.convert(str(src), str(out), model="m.pth")  # перша спроба OOM, друга — успіх
        assert out.read_bytes() == src.read_bytes()
    finally:
        w.stop()
