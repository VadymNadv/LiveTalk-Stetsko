# Запуск у Docker

Увесь застосунок одним `docker compose up`: мовна модель, бекенд з голосом Стецька і сторінка за одним адресом. Поки що по HTTP.

```
                         ┌──────────────── docker compose ────────────────┐
 браузер / кіоск ──http───▶ caddy ──▶ frontend   (Next.js, сторінка)       │
                         │       └──▶ backend    (Whisper, RAG, TTS, RVC) ─┼─▶ GPU
                         │                └─────▶ ollama  (gemma3)  ───────┼─▶ GPU
                         └─────────────────────────────────────────────────┘
```

| Сервіс | Що робить |
|---|---|
| `ollama` | Мовна модель (gemma3). Модель зберігається в томі `ollama` |
| `ollama-pull` | Одноразово качає модель при першому запуску й завершується |
| `backend` | FastAPI: Whisper, матеріали музею, ukrainian-tts, RVC (Applio всередині того самого образу) |
| `frontend` | Сторінка розмови (Next.js) |
| `caddy` | Один адрес для всього: сторінка, API, WebSocket, відео |

---

## 1. Що потрібно

**Залізо:** як для звичайного запуску, див. README → «Що потрібно». NVIDIA 12 ГБ мінімум, 16 ГБ рекомендовано.

**Linux (рекомендовано для сервера):**
- драйвер NVIDIA (`nvidia-smi` працює);
- Docker Engine + Compose v2;
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Перевірка, що Docker бачить відеокарту:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

**Windows:**
- свіжий драйвер NVIDIA;
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) з бекендом WSL 2 (GPU в WSL 2 підтримується з коробки);
- **образи займають ~30 ГБ.** Щоб не на C:: Docker Desktop → Settings → Resources → Advanced → *Disk image location* → папка на G:.

Перевірка, як і для Linux: `docker run --rm --gpus all ubuntu nvidia-smi`.

**Місце на диску:** ~45 ГБ: образ бекенду ~20 ГБ (дві збірки PyTorch: бекенд і Applio), gemma3:12b ~8 ГБ, кеш моделей ~3 ГБ, решта.

## 2. Підготовка

```bash
cd LiveTalk
copy docker.env.example .env        # Linux: cp docker.env.example .env
```

Покласти RVC-моделі (у git їх нема):

```
backend/models/rvc/stetsko/stetsko_160e.pth
backend/models/rvc/stetsko/stetsko_180e.pth
backend/models/rvc/stetsko/stetsko.index
```

Або вказати іншу папку в `.env`: `RVC_MODELS_HOST_DIR=G:\MyProjects\rvc`.
Без моделей усе працює, але постать говорить голосом Микити.

У `.env` варто глянути:

| Змінна | Що це |
|---|---|
| `SITE_ADDRESS` | IP або ім'я сервера, за яким кіоски відкриватимуть сторінку. `localhost` — лише з цього ПК |
| `HTTP_PORT` | Порт сторінки, за замовчуванням `80` |
| `OLLAMA_MODEL` | `gemma3:12b` або `gemma3:4b` |
| `LLM_NUM_CTX`, `WHISPER_MODEL`, `STT_DEVICE`, `TTS_DEVICE` | під обсяг відеопам'яті, у файлі є готові варіанти |

**8 ГБ (напр. GTX 1070):** `TORCH_INDEX=https://download.pytorch.org/whl/cu126`, `OLLAMA_MODEL=gemma3:4b`,
`LLM_NUM_CTX=6144`, `STT_DEVICE=cpu`, `TTS_DEVICE=cpu`. На відеокарті лишаються лише LLM і RVC.
| `PERSONA_ID` | `stetsko` або `shevchenko` |

## 3. Запуск

```bash
docker compose up -d --build
```

**Перший раз довго:**
- збирання образу бекенду: 20–40 хв;
- `ollama-pull` качає gemma3:12b (~8 ГБ);
- при першому старті бекенд докачує Whisper, ukrainian-tts і stanza (~2–3 ГБ) у том `model-cache`.

Наступні запуски: ~1–2 хв (прогрів моделей).

Стежити за запуском:

```bash
docker compose logs -f backend
```

Готово, коли з'явиться:

```
✅ RVC готовий (cuda:0)
✅ Готовий! http://localhost:8000
```

Сторінка: **http://localhost** (або `http://<SITE_ADDRESS>` з інших ПК, див. розділ 4).
Діагностика з цього ПК: http://localhost:8000/api/health.

## 4. Мікрофон на кіосках (HTTP)

Браузер дає мікрофон лише на `https://` або `localhost`. На самому сервері (`http://localhost`) усе працює одразу.
На інших ПК сторінка відкриється, але мікрофон буде заблоковано. Поки ми на HTTP, Chrome на кіоску треба запускати
з прапорцем, який дозволяє мікрофон для адреси сервера:

```
chrome --kiosk --unsafely-treat-insecure-origin-as-secure=http://<SITE_ADDRESS> --user-data-dir=C:\kiosk-profile http://<SITE_ADDRESS>
```

- `<SITE_ADDRESS>` — IP або ім'я сервера, як у `.env`. Якщо `HTTP_PORT` не 80 — з портом: `http://192.168.1.50:8080`.
- `--user-data-dir` обов'язковий: без окремого профілю Chrome ігнорує прапорець, якщо вже відкритий.
- `--kiosk` — на весь екран без рамок. Для перевірки можна прибрати.

Цей ярлик варто покласти в автозапуск кіоску.

**Перейти на HTTPS пізніше:** у `docker/Caddyfile` замінити `:80` на `{$SITE_ADDRESS}`, прибрати блок `auto_https off`,
додати `tls internal`, у `docker-compose.yml` відкрити порт `443` і передати `SITE_ADDRESS` у сервіс `caddy`.
Тоді прапорець не потрібен, але на кіоски треба встановити кореневий сертифікат Caddy.

## 5. Щоденне

| Що | Команда |
|---|---|
| Зупинити | `docker compose down` |
| Запустити знову | `docker compose up -d` |
| Логи бекенду, рядки `⏱️` | `docker compose logs -f backend` |
| Пам'ять відеокарти | `nvidia-smi`, `docker compose exec ollama ollama ps` (має бути `100% GPU`) |
| Змінили `personas/`, `knowledge/`, фото, кліпи | `docker compose restart backend` (перезбирати не треба: ці папки підключені з диска) |
| Змінили `PERSONA_ID` | `docker compose up -d --build frontend` |
| Змінили `.env` (модель, Whisper тощо) | `docker compose up -d` |
| Оновили код | `docker compose up -d --build` |
| Інша LLM | `OLLAMA_MODEL=...` у `.env`, потім `docker compose up -d` (модель докачається) |

## 6. Проблеми

| Симптом | Що робити |
|---|---|
| `could not select device driver "nvidia"` | Не встановлено NVIDIA Container Toolkit (Linux) або вимкнено WSL 2 (Windows) |
| Сторінка відкрилась, але мікрофон «заблоковано» | Chrome запущено без прапорця або з іншою адресою, див. розділ 4 |
| «Немає зв'язку з сервером» | Бекенд ще завантажується або впав: `docker compose logs backend` |
| `⚠️ Applio не знайдено` | Образ зібрано з помилкою на кроці Applio: `docker compose build --no-cache backend` |
| Голос звичайний, не Стецька | Нема моделей у `RVC_MODELS_HOST_DIR` або в `personas/stetsko.json` вказано інший файл |
| `faster-whisper недоступний ... openai-whisper` | Працює, але повільніше. Напиши мені лог: треба поправити шлях до cuDNN в образі |
| Повільно, 15+ с на крок | Пам'ять відеокарти переповнена: `nvidia-smi`. Див. README → «Швидкодія» |
| Голос посеред відповіді змінюється на Микиту, у лозі `CUDA out of memory` | RVC не вистачає відеопам'яті: `TTS_DEVICE=cpu` у `.env` (і для 8 ГБ — `gemma3:4b`) |
| Потоковий голос заїкається або обривається між реченнями | Повернути старий режим: `STREAM_AUDIO=0` у `.env`, потім `docker compose up -d backend` |
| GTX 10xx / старіші карти | У `.env`: `TORCH_INDEX=https://download.pytorch.org/whl/cu126`, потім `docker compose build backend` |

## Що всередині образу бекенду

- Python 3.11, бекенд у `/opt/venv`, PyTorch з CUDA 12.8;
- Applio 3.7.1 у `/opt/applio` з власним Python 3.12 і допоміжними мережами для RVC (rmvpe, contentvec);
- ffmpeg.

Моделі в образ не запікаються:

| Що | Де |
|---|---|
| Whisper, ukrainian-tts, stanza | том `model-cache` (`/cache`) |
| RVC-моделі Стецька | `RVC_MODELS_HOST_DIR` → `/models/rvc` (лише читання) |
| gemma3 | том `ollama` |
| `personas/`, `knowledge/`, `assets/`, `video_pool/` | папки проєкту, підключені лише для читання |
