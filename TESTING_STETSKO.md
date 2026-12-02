# Тест Ярослава Стецька в застосунку

Потрібен комп'ютер з NVIDIA GPU (бажано 12+ ГБ), Windows.

Ланцюжок: питання → Whisper → gemma3 + матеріали музею (`backend/knowledge/stetsko`) →
ukrainian-tts (голос Микити) → RVC-модель Стецька (тон +2) → відео з кліпів `video_pool/stetsko` → браузер.

## 1. Моделі голосу

У git їх нема (~580 МБ). Скопіювати з комп'ютера, де вони є, у:

```
backend\models\rvc\stetsko\stetsko_160e.pth
backend\models\rvc\stetsko\stetsko_180e.pth
backend\models\rvc\stetsko\stetsko.index
```

## 2. Applio (тільки встановлення, без навчання)

```powershell
powershell -ExecutionPolicy Bypass -File training\rvc\install_applio.ps1
```

Ставиться в `<диск з проєктом>:\Applio`, 15–40 хв. Наприкінці має бути `CUDA: True`. Шлях без пробілів і кирилиці.

## 3. Бекенд

```powershell
cd backend
venv\Scripts\activate
python main.py
```

У консолі має бути:

```
✅ Матеріали «stetsko»: 7004 фрагментів, біографія
✅ RVC готовий (cuda:0)
```

Перевірка: http://localhost:8000/api/health → `"rvc": "cuda:0"`.

## 4. Фронтенд

```powershell
cd frontend
npm run dev
```

http://localhost:3000 — Стецько. Затиснути мікрофон, говорити, відпустити.

## 5. Що перевірити

- Голос: схожість, розбірливість. Порівняти епохи: у `backend\personas\stetsko.json`
  `"rvc_model": "stetsko/stetsko_180e.pth"` → `stetsko_160e.pth`, перезапустити бекенд.
- Факти: «Де ви народилися?», «Що сталося 30 червня 1941 року?», «Що таке АБН?», «Що було в Заксенгаузені?».
  Відповіді мають спиратися на матеріали; на питання поза ними — «не можу сказати певно».
- Відео: обличчя Стецька, губи рухаються (не синхронно з мовою — так задумано).

## Що надіслати назад

1. Рядки `⏱️` з консолі бекенду (там видно STT, LLM, RVC, відео).
2. Попередження й помилки з консолі (повністю).
3. Враження: голос, яка епоха краща, чи не вигадує факти.

## Можливі проблеми

| Симптом | Що робити |
|---|---|
| `⚠️ Applio не знайдено` | `backend\.env`: `APPLIO_DIR=D:\Applio` |
| `CUDA out of memory` або все дуже повільно | `backend\.env`: `OLLAMA_MODEL=gemma3:4b` (спершу `ollama pull gemma3:4b`) або `WHISPER_MODEL=small` |
| Голос звичайний, не Стецька | RVC не стартував — причина в консолі бекенду при запуску |
| LLM відповідає повільно | `backend\.env`: `RAG_TOP_K=1` (коротший промпт) |
| Повернутися до Шевченка | `frontend\.env.local`: `NEXT_PUBLIC_PERSONA_ID=shevchenko`, перезапустити `npm run dev` |
