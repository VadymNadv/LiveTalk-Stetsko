#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Навчання RVC-моделі голосу Ярослава Стецька на Linux-сервері з NVIDIA GPU.
# Повний цикл: середовище -> Applio -> preprocess -> extract -> train -> index -> тест -> results.zip
#
#   bash run_server.sh                # усе
#   EPOCHS=400 bash run_server.sh     # інша к-сть епох
#   FRESH=1 bash run_server.sh        # почати навчання з нуля
#
# Перезапуск безпечний: готові кроки пропускаються, навчання продовжується з чекпоінта.
# Без sudo: усе ставиться в цю папку (venv, кеші, моделі).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

MODEL="${MODEL:-stetsko}"
EPOCHS="${EPOCHS:-200}"
SAVE_EVERY="${SAVE_EVERY:-20}"
SR="${SR:-40000}"
BATCH="${BATCH:-0}"          # 0 = за обсягом VRAM
GPU="${GPU:-0}"
FRESH="${FRESH:-0}"

APPLIO="$HERE/applio"
VENV="$APPLIO/.venv"
PY="$VENV/bin/python"
DATASET="$HERE/dataset/$MODEL"
LOGS="$APPLIO/logs/$MODEL"
RESULTS="$HERE/results"

# кеші — у робочу папку, а не в домашню (там часто квота)
export UV_CACHE_DIR="$HERE/.cache/uv" PIP_CACHE_DIR="$HERE/.cache/pip" HF_HOME="$HERE/.cache/hf" \
       TORCH_HOME="$HERE/.cache/torch" XDG_CACHE_HOME="$HERE/.cache" TMPDIR="$HERE/.cache/tmp"
# MPLBACKEND: Jupyter підставляє свій inline-бекенд, з яким matplotlib у навчанні падає
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
mkdir -p "$TMPDIR"

step() { echo; echo "════ [$(date '+%H:%M:%S')] $*"; echo "STEP: $*" > "$HERE/STATUS"; }
die()  { echo "❌ $*"; echo "FAILED: $*" > "$HERE/STATUS"; exit 1; }
trap 'die "впало на рядку $LINENO (дивись лог вище)"' ERR

# ── 0. Перевірки ─────────────────────────────────────────────────────────────
step "Перевірка GPU і даних"
command -v nvidia-smi >/dev/null || die "nvidia-smi не знайдено — потрібна NVIDIA GPU з драйвером"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version,compute_cap --format=csv
CAP=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
VRAM=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
# PyTorch cu128 не підтримує Maxwell/Pascal (< 7.0) — для них збірка cu126
if [ "$CAP" -lt 70 ]; then CU=cu126; else CU=cu128; fi
echo "compute capability: $CAP -> PyTorch $CU, VRAM ${VRAM} MiB"
N=$(find "$DATASET" -maxdepth 1 \( -name '*.flac' -o -name '*.wav' \) | wc -l)
[ "$N" -gt 50 ] || die "у $DATASET лише $N файлів — архів розпакувався неповністю?"
echo "датасет: $N файлів"
df -h "$HERE" | tail -1

if [ "$BATCH" = "0" ]; then
  if   [ "$VRAM" -ge 20000 ]; then BATCH=16
  elif [ "$VRAM" -ge 11000 ]; then BATCH=12
  elif [ "$VRAM" -ge 7000 ];  then BATCH=8
  else BATCH=4; fi
fi
echo "batch size: $BATCH"

# ── 1. Applio ────────────────────────────────────────────────────────────────
if [ ! -f "$APPLIO/core.py" ]; then
  step "Розпаковую Applio 3.7.1"
  tar xzf "$HERE/applio-3.7.1.tar.gz" -C "$HERE"
fi

# ── 2. Python-середовище ────────────────────────────────────────────────────
if [ ! -x "$PY" ] || ! "$PY" -c "import torch, faiss, librosa, click" 2>/dev/null; then
  step "Ставлю Python 3.12 + залежності Applio + PyTorch ($CU) — 5–15 хв"
  UV="$(command -v uv || true)"
  if [ -z "$UV" ]; then
    python3 -m pip install --user -q uv 2>/dev/null || true
    UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
  fi
  if [ ! -x "$UV" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HERE/.cache/uvbin" INSTALLER_NO_MODIFY_PATH=1 sh
    UV="$HERE/.cache/uvbin/uv"
  fi
  export UV_PYTHON_INSTALL_DIR="$HERE/.cache/python"
  "$UV" venv "$VENV" --python 3.12 || "$UV" venv "$VENV" --python python3
  # requirements-engine.txt = все для навчання/інференсу без веб-інтерфейсу (gradio не потрібен)
  UV_HTTP_TIMEOUT=300 "$UV" pip install --python "$PY" -r "$APPLIO/requirements-engine.txt" \
      --extra-index-url "https://download.pytorch.org/whl/$CU" --index-strategy unsafe-best-match
fi
"$PY" - <<PYEOF || die "PyTorch не бачить GPU"
import torch
assert torch.cuda.is_available(), "CUDA недоступна"
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name($GPU))
torch.zeros(1).cuda($GPU)  # впаде тут, якщо збірка не підтримує цю відеокарту
PYEOF

cd "$APPLIO"

# ── 3. Попередньо навчені моделі (rmvpe, contentvec, HiFi-GAN pretrained) ────
if [ ! -f "$APPLIO/rvc/models/predictors/rmvpe.pt" ]; then
  step "Завантажую попередньо навчені моделі"
  "$PY" core.py prerequisites --no-exe
fi

# ── 4. Preprocess + extract ─────────────────────────────────────────────────
if [ "$FRESH" = "1" ] || [ -z "$(ls -A "$LOGS/extracted" 2>/dev/null)" ]; then
  step "Preprocess"
  rm -rf "$LOGS"
  # Applio відкидає фрагменти довші за ~6.7 с (bucket-сэмплер, max 900 кадрів) — тому ріжемо на 3 с
  # з перекриттям, а не беремо наші 3–10 с як є (інакше в навчання потрапляє лише ~7% даних)
  "$PY" core.py preprocess --model-name "$MODEL" --dataset-path "$DATASET" --sample-rate "$SR" \
      --cpu-cores "$(nproc)" --cut-preprocess Simple --chunk-len 3.0 --overlap-len 0.3 --normalization-mode none
  NSLICES=$(ls "$LOGS/sliced_audios" | wc -l)
  echo "фрагментів для навчання: $NSLICES"
  [ "$NSLICES" -gt 300 ] || die "після preprocess лише $NSLICES фрагментів — щось не так з датасетом"
  step "Extract (rmvpe + contentvec)"
  "$PY" core.py extract --model-name "$MODEL" --sample-rate "$SR" --f0-method rmvpe \
      --embedder-model contentvec --gpu "$GPU" --cpu-cores "$(nproc)"
else
  step "Preprocess/extract вже зроблені — пропускаю"
fi

# ── 5. Train (+ index наприкінці) ───────────────────────────────────────────
step "Навчання: $EPOCHS епох, batch $BATCH, збереження кожні $SAVE_EVERY"
TRAIN_ARGS=(core.py train --model-name "$MODEL" --sample-rate "$SR" --total-epoch "$EPOCHS"
            --save-every-epoch "$SAVE_EVERY" --batch-size "$BATCH" --gpu "$GPU" --index-algorithm Auto)
if [ "$FRESH" = "1" ]; then TRAIN_ARGS+=(--cleanup); fi
"$PY" "${TRAIN_ARGS[@]}"
# Applio при падінні навчання все одно повертає 0 — перевіряємо результат самі
ls "$LOGS"/"$MODEL"_*e_*s.pth >/dev/null 2>&1 || die "навчання не зберегло жодної моделі — дивись traceback вище"

if [ ! -f "$LOGS/$MODEL.index" ]; then
  step "Будую index"
  "$PY" core.py index --model-name "$MODEL" --index-algorithm Auto
fi

# ── 6. Тестові записи: останні 4 епохи × тон 0/+2 ───────────────────────────
step "Тестові записи"
# сортуємо за номером епохи з імені файлу (stetsko_250e_12345s.pth)
mapfile -t WEIGHTS < <(for f in "$LOGS"/"$MODEL"_*e_*s.pth; do
  [ -e "$f" ] && echo "$(basename "$f" | sed -E "s/^${MODEL}_([0-9]+)e_.*/\1/") $f"; done | sort -n | tail -n 4 | cut -d' ' -f2-)
[ "${#WEIGHTS[@]}" -gt 0 ] || die "не знайшов збережених моделей у $LOGS"
mkdir -p "$RESULTS/tests" "$RESULTS/models"
for W in "${WEIGHTS[@]}"; do
  EP=$(basename "$W" | sed -E "s/^${MODEL}_([0-9]+)e_.*/\1/")
  cp "$W" "$RESULTS/models/"
  for P in 0 2; do
    for IN in "$HERE"/test_inputs/*.wav; do
      OUT="$RESULTS/tests/$(printf '%04d' "$EP")e_pitch${P}_$(basename "$IN")"
      "$PY" core.py infer --input-path "$IN" --output-path "$OUT" --pth-path "$W" \
          --index-path "$LOGS/$MODEL.index" --pitch "$P" --f0-method rmvpe --index-rate 0.5 --protect 0.33 >/dev/null
      echo "  ✓ $(basename "$OUT")"
    done
  done
done
cp "$LOGS/$MODEL.index" "$RESULTS/models/"
cp "${WEIGHTS[-1]}" "$RESULTS/models/$MODEL.pth"   # фінальна епоха як робоча за замовчуванням

# ── 7. Пакуємо результат ────────────────────────────────────────────────────
step "Пакую results.zip"
cd "$HERE"
rm -f results.zip
"$PY" - <<'PYEOF'
import os, zipfile
with zipfile.ZipFile("results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk("results"):
        for f in files:
            z.write(os.path.join(root, f))
    if os.path.exists("train.log"):
        z.write("train.log", "results/train.log")
print("results.zip:", round(os.path.getsize("results.zip") / 1e6), "MB")
PYEOF
trap - ERR
echo "DONE" > "$HERE/STATUS"
echo; echo "✅ ГОТОВО. Завантаж results.zip (моделі + тестові записи)."
