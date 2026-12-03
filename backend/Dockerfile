# ─────────────────────────────────────────────────────────────────────────────
# Бекенд «Жива історія»: FastAPI + Whisper + ukrainian-tts + RVC (Applio).
#
# Applio живе в цьому ж образі, але у ВЛАСНОМУ venv (/opt/applio/.venv, Python 3.12):
# бекенд запускає rvc_worker.py як підпроцес з Python-ом Applio, залежності не змішуються.
#
# Моделі в образ НЕ запікаються (крім допоміжних мереж Applio):
#   - Whisper, ukrainian-tts, stanza  -> том /cache (качаються при першому старті)
#   - RVC-моделі Стецька             -> bind-mount /models/rvc (з backend/models/rvc)
#   - LLM                             -> окремий сервіс ollama
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

ARG APPLIO_VERSION=3.7.1
# Збірка PyTorch під CUDA 12.8 (RTX 20xx і новіші). Для старших карт — cu126.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 libportaudio2 build-essential curl ca-certificates unzip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv

# ── Applio (RVC) у власному середовищі ────────────────────────────────────────
WORKDIR /opt
RUN curl -fsSL -o applio.zip "https://github.com/IAHispano/Applio/archive/refs/tags/${APPLIO_VERSION}.zip" \
    && unzip -q applio.zip && mv "Applio-${APPLIO_VERSION}" applio && rm applio.zip
RUN uv venv /opt/applio/.venv --python 3.12 \
    && UV_HTTP_TIMEOUT=300 uv pip install --no-cache --python /opt/applio/.venv/bin/python \
        -r /opt/applio/requirements-engine.txt \
        --extra-index-url "${TORCH_INDEX}" --index-strategy unsafe-best-match
# Допоміжні мережі для конвертації (rmvpe, contentvec) — без pretrained-моделей для навчання
RUN cd /opt/applio && MPLBACKEND=Agg .venv/bin/python core.py prerequisites \
        --no-pretraineds-hifigan --models --no-exe

# ── Бекенд ────────────────────────────────────────────────────────────────────
RUN uv venv /opt/venv --python /usr/local/bin/python3.11
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
# torch з CUDA першим, інакше підтягнеться CPU-збірка
RUN UV_HTTP_TIMEOUT=300 uv pip install --no-cache torch torchaudio --index-url "${TORCH_INDEX}"
COPY requirements.txt /app/requirements.txt
RUN UV_HTTP_TIMEOUT=300 uv pip install --no-cache -r /app/requirements.txt \
        --extra-index-url "${TORCH_INDEX}" --index-strategy unsafe-best-match

# faster-whisper (ctranslate2) шукає cuDNN/cuBLAS у системі, а вони приходять pip-пакетами разом з torch
ENV LD_LIBRARY_PATH=/opt/venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/opt/venv/lib/python3.11/site-packages/nvidia/cublas/lib

WORKDIR /app
COPY . /app

ENV HOST=0.0.0.0 \
    PORT=8000 \
    APPLIO_DIR=/opt/applio \
    RVC_MODELS_DIR=/models/rvc \
    TTS_MODEL_DIR=/cache/ukrainian_tts \
    HF_HOME=/cache/hf \
    XDG_CACHE_HOME=/cache/xdg \
    STANZA_RESOURCES_DIR=/cache/stanza \
    TORCH_HOME=/cache/torch

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=15m --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).status == 200 else 1)"

CMD ["python", "main.py"]
