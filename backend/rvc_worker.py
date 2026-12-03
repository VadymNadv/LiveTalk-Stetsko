"""Процес-перетворювач голосу RVC. Запускається Python-ом з середовища Applio (НЕ бекенду):

    <Applio>/env/python.exe rvc_worker.py --applio-dir <Applio>        (Windows)
    <Applio>/.venv/bin/python rvc_worker.py --applio-dir <Applio>      (Linux)

Протокол — по рядку JSON на stdin/stdout:
    -> {"id": 1, "input": "in.wav", "output": "out.wav", "model": "x.pth", "index": "x.index", "pitch": 2}
    <- {"id": 1, "ok": true, "seconds": 0.8}   або   {"id": 1, "ok": false, "error": "..."}
Першим рядком воркер пише {"ready": true}. Модель лишається в пам'яті між запитами;
зміна "model" у запиті перезавантажує її (кілька секунд).

Усе, що друкує сам Applio, йде в stderr, щоб не зламати протокол.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback


class _CachedIndex:
    """FAISS-index, що тримає розгорнуті вектори в пам'яті між запитами."""

    def __init__(self, index):
        self._index = index
        self._all = None

    def reconstruct_n(self, start, n):
        if start == 0 and n == self._index.ntotal:
            if self._all is None:
                self._all = self._index.reconstruct_n(0, n)
            return self._all
        return self._index.reconstruct_n(start, n)

    def __getattr__(self, name):
        return getattr(self._index, name)


def install_index_cache(faiss_module) -> None:
    """Applio на КОЖНУ конвертацію читає index з диска (у нас ~470 МБ) і розгортає всі вектори —
    це кілька секунд на репліку. Підміняємо faiss.read_index кешем (за шляхом і mtime)."""
    if getattr(faiss_module.read_index, "_livetalk_cached", False):
        return
    real_read = faiss_module.read_index
    cache: dict = {}

    def cached_read(path, *args, **kwargs):
        key = (os.path.abspath(path), os.path.getmtime(path))
        if key not in cache:
            cache.clear()  # тримаємо лише один index
            cache[key] = _CachedIndex(real_read(path, *args, **kwargs))
        return cache[key]

    cached_read._livetalk_cached = True
    faiss_module.read_index = cached_read


def _free_cuda_cache() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--applio-dir", required=True)
    ap.add_argument("--warmup-model", default="", help="завантажити модель одразу при старті")
    args = ap.parse_args()

    # протокол — в окремий дескриптор; stdout (і C-рівневий вивід) -> stderr
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj: dict) -> None:
        proto.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto.flush()

    try:
        applio = os.path.abspath(args.applio_dir)
        os.chdir(applio)  # Applio шукає свої моделі відносно поточної папки
        sys.path.insert(0, applio)
        os.environ.setdefault("MPLBACKEND", "Agg")
        import faiss
        from rvc.infer.infer import VoiceConverter

        install_index_cache(faiss)
        vc = VoiceConverter()
        if args.warmup_model:
            vc.get_vc(args.warmup_model, 0)
        send({"ready": True, "device": str(vc.config.device)})
    except Exception as e:
        traceback.print_exc()
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            if req.get("cmd") == "ping":
                send({"id": req_id, "ok": True})
                continue
            start = time.perf_counter()
            for attempt in (1, 2):
                try:
                    vc.convert_audio(
                        audio_input_path=req["input"],
                        audio_output_path=req["output"],
                        model_path=req["model"],
                        index_path=req.get("index") or "",
                        pitch=int(req.get("pitch", 0)),
                        f0_method=req.get("f0_method", "rmvpe"),
                        index_rate=float(req.get("index_rate", 0.5)),
                        volume_envelope=float(req.get("volume_envelope", 1.0)),
                        protect=float(req.get("protect", 0.33)),
                        embedder_model="contentvec",
                        export_format="WAV",
                    )
                    break
                except Exception as e:
                    # Нестача відеопам'яті (8 ГБ карта, поруч LLM): звільняємо кеш PyTorch і пробуємо ще раз
                    if attempt == 2 or "out of memory" not in str(e).lower():
                        raise
                    print(f"RVC: CUDA out of memory — чищу кеш і повторюю: {e}", file=sys.stderr)
                    _free_cuda_cache()
            if not os.path.isfile(req["output"]) or os.path.getsize(req["output"]) == 0:
                raise RuntimeError("Applio не створив вихідний файл")
            send({"id": req_id, "ok": True, "seconds": round(time.perf_counter() - start, 3)})
        except Exception as e:
            traceback.print_exc()
            send({"id": req_id, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
