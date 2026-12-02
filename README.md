# 🏛️ Жива Історія — Говори з Ярославом Стецьком

Голосовий діалог з історичними постатями: голос → текст → LLM → TTS → відео.

## Архітектура

```
Мікрофон (браузер, webm)
    ↓  WebSocket /ws/{persona_id}
faster-whisper (STT, локально; фолбек — openai-whisper)
    ↓
Ollama (LLM, стрімінг; роль — personas/*.json, факти — матеріали музею з knowledge/, rag.py)
    ↓  кожне завершене речення одразу йде в TTS, поки LLM пише далі
ukrainian-tts (голос Микити) + ffmpeg (пониження тону)
    ↓
video_processor: кліпи з backend/video_pool/<id>, склеєні під тривалість аудіо
    (нема кліпів — фото постаті з повільним наближенням)
    ↓
Відео у браузері (Next.js frontend)
```

> Lip sync у реальному часі **не** використовується: відео збирається з готових кліпів,
> які заздалегідь рендеряться SadTalker-ом (`scripts/make_pool.py`).

> Покрокова інструкція для Windows + NVIDIA: **[SETUP.md](SETUP.md)**
> Підготовка голосу постаті (датасет для RVC): **[VOICE.md](VOICE.md)**

## Вимоги

- Python 3.11
- Node.js 18+
- [Ollama](https://ollama.com) із завантаженою моделлю (`ollama pull gemma3:12b`, див. `.env.example`)
- ffmpeg і ffprobe у `PATH`
- NVIDIA GPU — бажано (Whisper на CPU працює повільно)

## Встановлення

### Backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux/macOS

# torch під CUDA ставимо першим, інакше буде CPU-збірка
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

copy .env.example .env           # Windows  (cp на Linux/macOS)
```

При першому запуску ukrainian-tts завантажить ваги (~450 МБ) у `backend/models/ukrainian_tts/`.

### Frontend

```bash
cd frontend
npm install
```

## Запуск

```bash
# Terminal 1
cd backend
python main.py

# Terminal 2
cd frontend
npm run dev
```

Відкрий **http://localhost:3000**. Стан бекенду: http://localhost:8000/api/health

## Налаштування

Усі параметри — у `backend/.env` (див. `.env.example`): модель Ollama, розмір Whisper,
голос і висота тону TTS, хост/порт, час зберігання згенерованих файлів.

## Продуктивність

На кожну репліку бекенд пише в консоль, скільки зайняв кожен етап:

```
⏱️ [ab12cd34_...] STT 0.8с | LLM перший токен 0.4с, весь 2.1с | перше речення озвучено 1.0с | TTS готовий 2.6с | відео 0.7с | разом 4.3с
```

Головні важелі:
- **torch під CUDA.** Перевір: `python -c "import torch; print(torch.cuda.is_available())"` має дати `True`.
  Якщо `False` — перевстанови torch командою з розділу «Встановлення».
- **faster-whisper.** Ставиться з `requirements.txt`. Якщо в лозі `STT: openai-whisper` — значить
  ctranslate2 не знайшов CUDA 12 / cuDNN 9; можна поставити `STT_ENGINE=openai-whisper` або доставити бібліотеки.
- **Модель Ollama.** Менша модель = швидше, але гірша українська. `OLLAMA_KEEP_ALIVE` тримає її в пам'яті.

## Тести

```bash
cd backend
pip install -r requirements-dev.txt
ruff check .
pytest            # потрібен ffmpeg у PATH

cd ../frontend
npm run typecheck
```

Те саме запускається в GitHub Actions на кожен push (`.github/workflows/ci.yml`).

## Структура backend

| Шлях | Що це |
|---|---|
| `main.py` | FastAPI: WebSocket-діалог, завантаження моделей |
| `pipeline.py` | Конвеєр LLM-стрім → TTS по реченнях, повтор при неукраїнській відповіді |
| `stt.py` | Розпізнавання мови (faster-whisper / openai-whisper) |
| `text_utils.py` | Розбиття на речення, детект мови |
| `tests/` | pytest |
| `video_processor.py` | Збирання відео з пулу кліпів |
| `rag.py` | Пошук по матеріалах музею (BM25, без залежностей) |
| `knowledge/<id>/` | `bio.md` — ключові факти; `texts/*.txt` — тексти джерел |
| `video_pool/<id>/` | Короткі кліпи постаті (256×272, 25 fps), див. `scripts/make_pool.py` |
| `personas/*.json` | Опис постатей і системні промпти |
| `assets/` | Фото за замовчуванням |
| `output/` | Згенеровані відповіді (роздаються через `/static`, автоочищення) |
| `tmp_input/` | Тимчасові записи користувача (видаляються одразу) |

## Постаті

Яка постать на сторінці — файл `frontend/.env.local` (створи сам, після зміни перезапусти `npm run dev`):

```
NEXT_PUBLIC_PERSONA_ID=stetsko                  # або shevchenko; за замовчуванням stetsko
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000   # необов'язково
```

Нова постать — це:

1. `backend/personas/<id>.json` за зразком `stetsko.json` (`id` — латиниця, цифри, `_` або `-`;
   ім'я, роки, `role`, `photo`, `system_prompt`, `greeting`, необов'язково `quote`).
2. Фото в `backend/assets/`.
3. (бажано) Матеріали в `backend/knowledge/<id>/`: `bio.md` з ключовими фактами (додається до кожного
   питання) і `texts/*.txt` з текстами джерел (з них підбираються фрагменти під питання).
   Тексти — у UTF-8; скановані PDF спершу розпізнати (OCR), інакше там буде сміття.
4. (бажано) Кліпи: `python scripts/make_pool.py <id> --sadtalker ... --count 1`.
   Поки кліпів нема, відео робиться з фото.

## Матеріали музею про Ярослава Стецька

`backend/knowledge/stetsko/texts/` — розпізнаний текст наданих музеєм видань:
«30 червня 1941», «Українська визвольна концепція» т. 1–2, «Київ проти Москви».
`bio.md` складено з біографічного нарису у «Київ проти Москви» — **його варто звірити з музеєм**.
Оригінали (PDF, фото) в репозиторій не кладемо.
