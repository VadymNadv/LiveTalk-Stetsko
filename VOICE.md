# Голос Стецька: підготовка датасету

Мета — навчити модель RVC на архівних записах, щоб український синтез (StyleTTS2) звучав тембром Ярослава Стецька.
Все працює локально, без хмари.

## Що вже відомо про записи (Архів ОУН, фонд 31 «Аудіодокументи»)

| Файл | Довжина | Якість | Що беремо |
|---|---|---|---|
| `aoun_031_001_0011_01` | 58 хв | **Добра**: голос до ~6 кГц, SNR ~35 дБ | Усе — ~55 хв мови |
| `aoun_031_001_0020_01` | 43 хв | Дуже глухий (< 1.5 кГц) | Нічого (скрипт відкидає автоматично). Кінець з 41:00 — не Стецько |
| `aoun_031_001_0010_02b` | 3 хв | Глухий (~2.5 кГц) | Нічого (відкидається) |

Глухі записи не беремо навмисно: модель навчиться «глухого» голосу. 55 хв з `0011_01` — з великим запасом (RVC потребує 10–30 хв).

## 1. Покласти записи

Скачати з [Архіву ОУН](https://ounuis.info/audio-documents-31.html) і покласти **без конвертації** сюди:

```
voice_data\stetsko\raw\aoun_031_001_0011_01.mp3
voice_data\stetsko\raw\aoun_031_001_0020_01.mp3
voice_data\stetsko\raw\aoun_031_001_0010_02b.mp3
```

Назва файлу має **починатися** з `aoun_031_001_00XX_XX` — за нею скрипт знаходить виключення
(`voice_data\stetsko\exclude.json`). Хвости типу `_(online-audio-converter.com_)` не заважають.

`raw\` і `dataset\` у git не потрапляють (`.gitignore`).

## 2. Зібрати датасет

У venv бекенду (потрібні лише numpy і ffmpeg):

```powershell
cd LiveTalk
backend\venv\Scripts\activate
python scripts\prepare_voice_dataset.py --raw voice_data\stetsko\raw --out voice_data\stetsko\dataset --exclude voice_data\stetsko\exclude.json
```

~2 хв. Очікуваний результат:

```
Готово: ~377 шматків, ~55 хв → voice_data\stetsko\dataset\stetsko
reference.wav (для OmniVoice): aoun_031_001_0011_01_00376.wav
```

- `dataset\stetsko\*.wav` — шматки 3–10 с, 44.1 кГц моно, очищені від гулу й шуму → **для навчання RVC**
- `dataset\reference.wav` — найкращі ~10 с → **для швидкого тесту OmniVoice** (клонування без навчання)
- `dataset\manifest.csv` — звідки кожен шматок (файл, секунди), SNR, «яскравість»

**Перед навчанням** послухай 10–15 випадкових шматків. Якщо трапиться чужий голос, оплески чи музика —
додай інтервал у `exclude.json` (секунди від початку файлу) і перезапусти.

### Опційно: відновлення високих частот

```powershell
pip install voicefixer
python scripts\prepare_voice_dataset.py ... --restore
```

VoiceFixer «добудовує» високі частоти (GPU, ~10–20 хв). Для `0011_01` це, мабуть, не обов'язково — спершу
спробуй без нього й порівняй на слух. Може дати артефакти: якщо голос став «металевим», не використовуй.

## 3. Навчити RVC (локально, Applio)

Потрібно: відеокарта NVIDIA (8+ ГБ VRAM), ~20 ГБ вільного місця, інтернет для першого встановлення.
Усі команди — з кореня репозиторію (`G:\Live_TalkV2` або куди склоновано).

### 3.1. Встановити Applio (один раз, 15–40 хв)

```powershell
powershell -ExecutionPolicy Bypass -File training\rvc\install_applio.ps1
```

Ставить [Applio](https://github.com/IAHispano/Applio) 3.7.1 **на той самий диск, де лежить репозиторій** (напр. `G:\Applio`),
разом з Miniconda (`G:\Applio\_miniconda`), PyTorch з CUDA, попередньо навченими моделями і всіма кешами
(`G:\Applio\_cache`) — на диск C: нічого великого не пишеться. В кінці має бути `CUDA: True`.
Інша папка: `... install_applio.ps1 -ApplioDir D:\Applio` (шлях без пробілів і кирилиці; той самий `-ApplioDir` для наступних скриптів).

Або все одразу (встановлення → навчання → тест): двічі клікнути `training\rvc\run_all.bat`.

### 3.2. Навчити (кілька годин)

Спершу поклади записи в `voice_data\stetsko\raw\` (крок 1). Потім:

```powershell
powershell -ExecutionPolicy Bypass -File training\rvc\train_stetsko.ps1
```

Скрипт сам: збере датасет (якщо ще нема) → preprocess → extract (rmvpe + contentvec) → train 200 епох → index →
скопіює фінальну модель у `backend\models\rvc\stetsko\`.

- **Перервати** можна Ctrl+C. Повторний запуск **продовжує** з останнього чекпоінта. Почати з нуля: `-Fresh`.
- Batch size підбирається за VRAM. Якщо `CUDA out of memory` — `-BatchSize 4`.
- Прогрес/графіки: `G:\Applio\run-tensorboard.bat`.
- Інші параметри: `-Epochs 250`, `-SaveEvery 20`.

### 3.3. Послухати й вибрати найкращу епоху

```powershell
powershell -ExecutionPolicy Bypass -File training\rvc\test_stetsko.ps1
```

Проганяє `test_*.wav` з кореня репо (фрази українського TTS) через моделі останніх 4 збережених епох,
з тоном 0 і +2 півтони. Результат — `voice_data\stetsko\rvc_tests\`, назви на кшталт `0250e_pitch2_test_Mykyta.wav`.

На що слухати: схожість тембру, розбірливість, відсутність хрипу/металу. Пізніша епоха ≠ краща:
перенавчена модель звучить хрипко. Найкращу зробити робочою:

```powershell
powershell -ExecutionPolicy Bypass -File training\rvc\test_stetsko.ps1 -Pick 250
```

Свої фрази: `-Inputs C:\шлях\фраза1.wav,C:\шлях\фраза2.wav`.

Результат навчання — `backend\models\rvc\stetsko\stetsko.pth` + `stetsko.index`.
Підключення до бекенду (TTS → RVC у реальному часі) — наступний крок.

## 4. Голос у застосунку

Навчені моделі лежать у `backend\models\rvc\stetsko\` (у git не потрапляють):
`stetsko_160e.pth`, `stetsko_180e.pth`, `stetsko.index`.

Яка модель і з яким тоном — у `backend\personas\stetsko.json`, секція `voice`:

```json
"voice": {
  "tts": "mykyta",
  "rvc_model": "stetsko/stetsko_180e.pth",
  "rvc_index": "stetsko/stetsko.index",
  "rvc_pitch": 2
}
```

Щоб спробувати 160-ту епоху — заміни `stetsko_180e.pth` на `stetsko_160e.pth` і перезапусти бекенд.
(Якщо модель навчалася локально скриптами з розділу 3, вони кладуть її як `stetsko.pth` — тоді вкажи `"stetsko/stetsko.pth"`.)

**Що потрібно на комп'ютері, де працює бекенд:** встановлений Applio (`training\rvc\install_applio.ps1`,
навчання не обов'язкове) і NVIDIA GPU. Бекенд сам шукає його в `<диск з проєктом>:\Applio`, інакше — `APPLIO_DIR` у `backend\.env`.

Як це працює: ukrainian-tts (голос Микити) → RVC-модель Стецька (тон +2) → аудіо. RVC працює окремим процесом
(`backend\rvc_worker.py`) у Python-середовищі Applio: модель вантажиться один раз при старті бекенду.
Якщо Applio не знайдено або RVC впав — бекенд пише попередження й говорить звичайним TTS.

При старті в консолі має бути `✅ RVC готовий (cuda:0)`, а в `http://localhost:8000/api/health` — `"rvc": "cuda:0"`.
На кожну репліку в рядку `⏱️` видно, скільки зайняв RVC.

**Яка постать у фронтенді:** за замовчуванням Стецько. Повернути Шевченка — `frontend\.env.local`:
`NEXT_PUBLIC_PERSONA_ID=shevchenko`. Відео Стецька збирається з кліпів `backend\video_pool\stetsko\` (зроблені SadTalker з його фото).

## Права

Записи — з Архіву ОУН. Перед публічним використанням варто отримати письмовий дозвіл архіву/музею
на навчання моделі голосу на цих записах.
