# Жива Історія — інструкція з запуску (Windows + NVIDIA)

Покрокова інструкція для першого запуску на комп'ютері з відеокартою NVIDIA.
Займе ~30–60 хв, більша частина — завантаження моделей (~13 ГБ разом).

---

## 0. Що потрібно мати

| Що | Навіщо | Як поставити (PowerShell) |
|---|---|---|
| Відеокарта NVIDIA, **8+ ГБ VRAM** (краще 12+) | Whisper, LLM, TTS | — |
| Свіжий драйвер NVIDIA | CUDA | GeForce Experience або nvidia.com |
| Python **3.11** (саме 3.11, не 3.12+) | бекенд | `winget install Python.Python.3.11` |
| Node.js 20 LTS | фронтенд | `winget install OpenJS.NodeJS.LTS` |
| Git | код | `winget install Git.Git` |
| ffmpeg | аудіо/відео | `winget install Gyan.FFmpeg` |
| Ollama | локальна LLM | `winget install Ollama.Ollama` |
| ~25 ГБ вільного місця | моделі + залежності | — |

Після встановлення **перезапусти термінал** і перевір:

```powershell
py -3.11 --version     # Python 3.11.x
node --version         # v20.x
ffmpeg -version        # має вивести версію, а не "not recognized"
ollama --version
nvidia-smi             # має показати відеокарту
```

---

## 1. Код

```powershell
git clone https://github.com/Bentivimon/LiveTalk.git
cd LiveTalk
```

---

## 2. Бекенд

```powershell
cd backend
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

**Спочатку torch з підтримкою CUDA** (інакше pip поставить CPU-версію і все буде дуже повільно):

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Перевірка — **має бути `True`**:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Далі решта залежностей і конфіг:

```powershell
pip install -r requirements.txt
copy .env.example .env
```

`.env` можна не чіпати — значення за замовчуванням нормальні. Основне, що там може знадобитись:

- `OLLAMA_MODEL` — яка LLM (див. крок 3).
- `HOST=0.0.0.0` — якщо треба відкривати бекенд з іншого пристрою в мережі (див. «Відомі обмеження»).

---

## 3. LLM (Ollama)

Ollama після встановлення працює у фоні (іконка в треї). Завантаж модель під свою відеокарту:

| VRAM | Модель | Команда |
|---|---|---|
| 12 ГБ і більше | `gemma3:12b` (за замовчуванням) | `ollama pull gemma3:12b` |
| 8 ГБ | `gemma3:4b` | `ollama pull gemma3:4b`, і в `backend\.env` постав `OLLAMA_MODEL=gemma3:4b` |

Перевірка: `ollama run gemma3:12b "Привіт, хто ти?"` — має відповісти українською.

> Whisper, TTS і LLM ділять одну відеокарту. Якщо пам'яті впритул — бери меншу модель.

---

## 4. Фронтенд

У **новому** терміналі:

```powershell
cd LiveTalk\frontend
npm install
```

---

## 5. Запуск

Потрібно два термінали + запущена Ollama.

**Термінал 1 — бекенд:**

```powershell
cd LiveTalk\backend
venv\Scripts\activate
python main.py
```

Перший запуск довгий: докачуються Whisper (~1.5 ГБ) і голос TTS (~450 МБ, у `backend\models\ukrainian_tts`).
Готовність виглядає так:

```
✅ STT: faster-whisper (medium), прогрів 1.2с
✅ Ollama (gemma3:12b) готовий
✅ Матеріали «stetsko»: … фрагментів, біографія
✅ Ukrainian TTS готовий
✅ Готовий! http://localhost:8000
```

**Термінал 2 — фронтенд:**

```powershell
cd LiveTalk\frontend
npm run dev
```

Відкрий **http://localhost:3000** у **Chrome або Edge** (Safari не підтримується), дозволь мікрофон,
**затисни** кнопку мікрофона, говори українською, відпусти.

---

## 6. Перевірка, що все на GPU

Відкрий http://localhost:8000/api/health. Має бути:

```json
{"status": "ok", "device": "cuda", "stt": "faster-whisper", "tts": true, "ollama_model": "gemma3:12b"}
```

- `"device": "cpu"` — torch без CUDA, повтори крок 2 (команду з `cu128`).
- `"stt": "openai-whisper"` — нормально, працює, просто трохи повільніше (див. «Проблеми»).
- `"tts": false` — дивись помилку в терміналі бекенду.

---

## 7. Що надіслати назад після тесту

Після кожної репліки бекенд пише рядок з часом етапів:

```
⏱️ [ab12cd34_...] STT 0.8с | LLM перший токен 0.4с, весь 2.1с | перше речення озвучено 1.0с | TTS готовий 2.6с | відео 0.7с | разом 4.3с
```

Надішли, будь ласка:
1. Модель відеокарти та скільки VRAM.
2. Вміст http://localhost:8000/api/health.
3. 3–5 таких рядків `⏱️` з різних реплік.
4. Чи відповідає українською і як звучить (кілька прикладів відповідей).
5. Будь-які помилки з обох терміналів (повністю, скріншотом або текстом).

---

## Проблеми та рішення

**`torch.cuda.is_available()` → `False`**
Стоїть CPU-версія torch. В активованому venv:
```powershell
pip uninstall -y torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```
Якщо все одно `False` — онови драйвер NVIDIA.

**В лозі `faster-whisper недоступний (...), використовую openai-whisper`**
faster-whisper не знайшов бібліотеки CUDA 12 / cuDNN 9. Працюватиме і так (на GPU через torch), лише повільніше.
Щоб прибрати попередження — в `.env`: `STT_ENGINE=openai-whisper`.

**`⚠️ Модель gemma3:12b не завантажена`**
Виконай `ollama pull gemma3:12b` (або ту, що вказана в `OLLAMA_MODEL`). Перевір, що Ollama запущена.

**`'ffmpeg' is not recognized` / відео не з'являється, лише звук**
ffmpeg не в PATH. Встанови (`winget install Gyan.FFmpeg`) і **перезапусти термінал**.

**Порт 8000 або 3000 зайнятий**
Закрий попередній запуск або в `.env` зміни `PORT`.

**Кнопка мікрофона перестала реагувати**
Відомий баг: після «Не розчув» або обриву з'єднання інтерфейс зависає. Онови сторінку (F5).

**Відповіді російською / дивною мовою**
Бекенд сам перепитує один раз. Якщо часто — спробуй більшу модель (`gemma3:12b`).

**Дуже повільно (разом > 15 с)**
Подивись у рядку `⏱️`, який етап довгий:
- STT довгий → перевір `device: cuda`; можна `WHISPER_MODEL=small` в `.env`.
- LLM довгий → модель не влазить у VRAM і частково працює на CPU; візьми меншу.
- TTS довгий → перевір `device: cuda`.

---

## Відомі обмеження

- **Тільки з цього ж комп'ютера.** Фронтенд підключається до `localhost:8000`, тому з телефона чи іншого ПК не запрацює, навіть з `HOST=0.0.0.0`.
- **Губи не синхронізовані з мовою** — відео збирається з готових кліпів, це очікувано.
- **Поки нема кліпів постаті** (`backend/video_pool/<id>/`), замість відео — її фото з повільним наближенням. Кліпи: `scripts/make_pool.py`.

---

## (Опційно) Тести

```powershell
cd LiveTalk\backend
venv\Scripts\activate
pip install -r requirements-dev.txt
ruff check .
pytest

cd ..\frontend
npm run typecheck
```
