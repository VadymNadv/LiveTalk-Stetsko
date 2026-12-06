import asyncio
import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import ollama
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import rag
from persona_voice import VoiceConfig, voice_config
from pipeline import generate_reply
from stt import SpeechToText
from video_processor import VIDEO_POOL_DIR, generate_video_from_photo, generate_video_from_pool, has_pool, pool_dir
from voice_rvc import RVCError, RVCWorker, find_applio_python

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PERSONAS_DIR = BASE_DIR / "personas"
OUTPUT_DIR = BASE_DIR / "output"          # роздається через /static — тільки відповіді
INPUT_DIR = BASE_DIR / "tmp_input"        # записи користувачів — НЕ роздаються
TTS_MODEL_DIR = Path(os.getenv("TTS_MODEL_DIR", BASE_DIR / "models" / "ukrainian_tts"))
RVC_MODELS_DIR = Path(os.getenv("RVC_MODELS_DIR", BASE_DIR / "models" / "rvc"))

for d in (OUTPUT_DIR, INPUT_DIR, TTS_MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
# скільки Ollama тримає модель у пам'яті після запиту (за замовчуванням 5 хв -> холодний старт)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "60m")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "300"))
# Контекст LLM у токенах. Матеріали музею + історія діалогу ~3–4 тис. токенів; якщо контекст
# менший, Ollama мовчки обрізає ПОЧАТОК — тобто системний промпт з роллю і фактами.
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "8192"))
TTS_VOICE = os.getenv("TTS_VOICE", "mykyta")
# <1.0 — нижчий голос; темп мовлення при цьому зберігається
TTS_PITCH = float(os.getenv("TTS_PITCH", "0.88"))
OUTPUT_TTL_SECONDS = int(os.getenv("OUTPUT_TTL_SECONDS", "3600"))
# RVC (голос постаті). auto — увімкнути, якщо знайдено Applio і хоч одну RVC-модель персон; 0 — вимкнути
RVC_ENABLED = os.getenv("RVC_ENABLED", "auto").lower()
# За замовчуванням Applio шукаємо там, куди його ставить training/rvc/install_applio.ps1: <диск>:\Applio
APPLIO_DIR = Path(os.getenv("APPLIO_DIR") or Path(BASE_DIR.anchor) / "Applio")
PORT = int(os.getenv("PORT", "8000"))
# Скільки фрагментів матеріалів музею додавати до кожного питання (0 — лише біографія)
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
# 1 — віддавати голос сторінці по реченнях (перший звук через кілька секунд, кліпи портрета по колу);
# 0 — старий режим: одне відео зі звуком, коли готова вся відповідь
STREAM_AUDIO = os.getenv("STREAM_AUDIO", "1").lower() not in ("0", "false", "no", "off")
# Тиша перед відповіддю: колонки по HDMI/USB «прокидаються» і з'їдають початок звуку — перше слово
LEAD_SILENCE_MS = max(0, int(os.getenv("LEAD_SILENCE_MS", "400")))
MAX_TEXT_QUESTION = 300  # символів у питанні, надісланому текстом

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# TTS_DEVICE=cpu — ukrainian-tts на процесорі: звільняє ~1.5–2 ГБ відеопам'яті для LLM і RVC (8 ГБ карти)
TTS_DEVICE = os.getenv("TTS_DEVICE") or DEVICE
PERSONA_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")

stt: SpeechToText | None = None
tts_model = None
rvc: RVCWorker | None = None

# TTS не потокобезпечний: одночасні запити з різних сокетів ідуть по черзі
_tts_lock = threading.Lock()


def _rvc_voices_in_personas() -> list[VoiceConfig]:
    voices = []
    for f in sorted(PERSONAS_DIR.glob("*.json")):
        try:
            vc = voice_config(json.loads(f.read_text(encoding="utf-8")), RVC_MODELS_DIR, TTS_VOICE, TTS_PITCH)
        except Exception as e:
            print(f"⚠️ {f.name}: {e}")
            continue
        if vc.uses_rvc:
            voices.append(vc)
    return voices


def _warmup_rvc(worker: RVCWorker, vc: VoiceConfig) -> None:
    """Перше перетворення вантажить index (~0.5 ГБ), rmvpe і contentvec — це десятки секунд.
    Робимо його при старті, щоб не чекав перший відвідувач."""
    if tts_model is None:
        return
    raw, out = str(OUTPUT_DIR / "_rvc_warm_in.wav"), str(OUTPUT_DIR / "_rvc_warm_out.wav")
    try:
        if _tts_sentence("Доброго дня, радий вас бачити.", raw, voice=vc.tts_voice):
            t = time.perf_counter()
            worker.convert(raw, out, model=str(vc.rvc_model), index=str(vc.rvc_index or ""), pitch=vc.rvc_pitch,
                           index_rate=vc.rvc_index_rate, protect=vc.rvc_protect)
            print(f"   RVC прогрітий за {time.perf_counter() - t:.1f}с")
    except RVCError as e:
        print(f"⚠️ Прогрів RVC: {e}")
    finally:
        for p in (raw, out):
            try:
                os.remove(p)
            except OSError:
                pass


def _start_rvc() -> None:
    global rvc
    if RVC_ENABLED in ("0", "false", "no", "off"):
        print("ℹ️ RVC вимкнено (RVC_ENABLED=0)")
        return
    voices = _rvc_voices_in_personas()
    if not voices:
        print("ℹ️ Жодна персона не має RVC-моделі — RVC не запускаю")
        return
    py = Path(os.getenv("APPLIO_PYTHON")) if os.getenv("APPLIO_PYTHON") else find_applio_python(APPLIO_DIR)
    if py is None or not (APPLIO_DIR / "core.py").is_file():
        print(f"⚠️ Applio не знайдено в {APPLIO_DIR} — голос постаті (RVC) недоступний, буде звичайний TTS.")
        print("   Встанови: training\\rvc\\install_applio.ps1 або вкажи APPLIO_DIR у .env")
        return
    print(f"⏳ Запускаю RVC ({APPLIO_DIR}), прогріваю {voices[0].rvc_model.name}...")
    try:
        worker = RVCWorker(APPLIO_DIR, python=py, warmup_model=str(voices[0].rvc_model))
        worker.start()
        rvc = worker
        _warmup_rvc(worker, voices[0])
        print(f"✅ RVC готовий ({worker.device})")
    except RVCError as e:
        print(f"⚠️ RVC: {e} — буде звичайний TTS")


def load_models():
    global stt, tts_model

    if DEVICE == "cpu":
        print("⚠️ CUDA недоступна — все працюватиме на CPU, повільно. Перевір збірку torch (див. README).")

    print("⏳ Завантажую STT...")
    # STT_DEVICE=cpu звільняє ~1–1.5 ГБ відеопам'яті (Whisper small на CPU — 1–2 с на фразу)
    stt = SpeechToText(os.getenv("STT_DEVICE") or DEVICE)
    print(f"✅ STT: {stt.engine} ({stt.model_size}), прогрів {stt.warmup():.1f}с")

    print(f"⏳ Перевіряю Ollama ({OLLAMA_MODEL})...")
    try:
        available = {m.model for m in ollama.list().models}
        if OLLAMA_MODEL not in available and f"{OLLAMA_MODEL}:latest" not in available:
            print(f"⚠️ Модель {OLLAMA_MODEL} не завантажена. Виконай: ollama pull {OLLAMA_MODEL}")
            print(f"   Доступні: {', '.join(sorted(available)) or 'нічого'}")
        # прогріваємо й лишаємо модель у пам'яті
        ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": "Привіт"}],
            options={"num_predict": 1, "num_ctx": LLM_NUM_CTX},  # той самий num_ctx — без перезавантаження моделі
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        print(f"✅ Ollama ({OLLAMA_MODEL}) готовий")
    except Exception as e:
        print(f"⚠️ Ollama: {e}")

    for p in sorted(PERSONAS_DIR.glob("*.json")):
        kb = rag.get_kb(p.stem)
        if kb is not None:
            print(f"✅ Матеріали «{p.stem}»: {len(kb.chunks)} фрагментів" + (", біографія" if kb.bio else ""))

    print(f"⏳ Завантажую Ukrainian TTS ({TTS_DEVICE})...")
    try:
        from ukrainian_tts.tts import TTS
        # config.yaml моделі посилається на feats_stats.npz відносним шляхом — ESPnet шукає його
        # в поточній папці, тому створюємо модель, тимчасово перейшовши в папку з вагами
        with contextlib.chdir(TTS_MODEL_DIR):
            tts_model = TTS(cache_folder=str(TTS_MODEL_DIR), device=TTS_DEVICE)
        warm = str(OUTPUT_DIR / "_warmup.wav")
        _tts_sentence("Слава Україні.", warm)
        os.remove(warm)
        print("✅ Ukrainian TTS готовий")
    except Exception as e:
        print(f"⚠️ TTS: {e}")
        tts_model = None

    _start_rvc()
    _warmup_llm()


def _warmup_llm() -> None:
    """Перше справжнє питання (довгий промпт з матеріалами) Ollama обробляє в рази довше за наступні.
    Проганяємо такий промпт при старті — уже ПІСЛЯ TTS і RVC, коли пам'ять відеокарти розподілена."""
    persona = load_persona(os.getenv("WARMUP_PERSONA", "stetsko"))
    if persona is None:
        return
    t = time.perf_counter()
    try:
        ollama.chat(
            model=OLLAMA_MODEL,
            messages=_build_messages(persona, [], "Розкажіть коротко про себе."),
            options={"num_predict": 1, "num_ctx": LLM_NUM_CTX},
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        print(f"✅ LLM прогріта на промпті «{persona['id']}» за {time.perf_counter() - t:.1f}с")
    except Exception as e:
        print(f"⚠️ Прогрів LLM: {e}")


def cleanup_old_files():
    """Видаляє згенеровані файли, старші за OUTPUT_TTL_SECONDS."""
    cutoff = time.time() - OUTPUT_TTL_SECONDS
    for d in (OUTPUT_DIR, INPUT_DIR):
        for p in d.iterdir():
            try:
                if p.is_file() and p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass


async def _cleanup_loop():
    while True:
        await asyncio.to_thread(cleanup_old_files)
        await asyncio.sleep(600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Запускаємось...")
    await asyncio.to_thread(load_models)
    cleanup_task = asyncio.create_task(_cleanup_loop())
    print(f"✅ Готовий! http://localhost:{PORT}")
    yield
    cleanup_task.cancel()
    if rvc:
        rvc.stop()
    print("🛑 Сервер зупинено")


app = FastAPI(title="Жива Історія API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:3001").split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(OUTPUT_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(BASE_DIR / "assets")), name="assets")
# кліпи портрета — сторінка крутить їх без звуку, поки звучить відповідь (режим STREAM_AUDIO)
VIDEO_POOL_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/clips", StaticFiles(directory=str(VIDEO_POOL_DIR)), name="clips")


def load_persona(persona_id: str) -> dict | None:
    if not PERSONA_ID_RE.match(persona_id):
        return None
    path = PERSONAS_DIR / f"{persona_id}.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


async def transcribe_audio(audio_path: str, prompt: str | None = None) -> str:
    return await asyncio.to_thread(stt.transcribe, audio_path, prompt)


def _llm_stream(messages: list[dict]):
    for part in ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        stream=True,
        options={"num_predict": LLM_MAX_TOKENS, "temperature": 0.7, "num_ctx": LLM_NUM_CTX},
        keep_alive=OLLAMA_KEEP_ALIVE,
    ):
        yield part["message"]["content"], (part.get("done_reason") if part.get("done") else None)


def _tts_sentence(text: str, path: str, voice: str = TTS_VOICE) -> bool:
    """Озвучує одне речення в сирий wav (без обробки тембру)."""
    if tts_model is None:
        return False
    try:
        with _tts_lock, open(path, "wb") as f:
            tts_model.tts(text, voice, "dictionary", f)
        return os.path.getsize(path) > 0
    except Exception as e:
        print(f"Ukrainian TTS помилка: {e}")
        return False


RVC_SAMPLE_RATE = 44100  # спільний формат речень після RVC, щоб їх можна було склеїти


def _to_pcm(src: str, dst: str) -> None:
    """Будь-який wav (RVC віддає 40/48 кГц, можливо float) -> 16-біт моно 44.1 кГц."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
           "-ac", "1", "-ar", str(RVC_SAMPLE_RATE), "-c:a", "pcm_s16le", dst]
    subprocess.run(cmd, capture_output=True, check=True)


def _tts_stage(text: str, raw_path: str, vc: VoiceConfig) -> bool:
    """Крок 1 (процесор або GPU — див. TTS_DEVICE): текст речення -> сирий wav ukrainian-tts."""
    return _tts_sentence(text, raw_path, voice=vc.tts_voice)


def _plain_voice(raw_path: str, out_path: str, vc: VoiceConfig) -> None:
    """Без RVC: пониження тону (TTS_PITCH) і приведення до спільного формату речень."""
    pitch = vc.tts_pitch
    with wave.open(raw_path, "rb") as w:
        sr = w.getframerate()
    filters = (f"asetrate={round(sr * pitch)},aresample={sr},atempo={1 / pitch:.4f},bass=g=5:f=110"
               if pitch != 1.0 else "anull")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", raw_path, "-af", filters,
           "-ac", "1", "-ar", str(RVC_SAMPLE_RATE), "-c:a", "pcm_s16le", out_path]
    subprocess.run(cmd, capture_output=True, check=True)


def _voice_stage(raw_path: str, out_path: str, vc: VoiceConfig, timings: dict) -> bool:
    """Крок 2 (відеокарта): голос постаті через RVC; якщо RVC нема або він впав — звичайний голос.
    Поки RVC перетворює речення N, крок 1 уже озвучує речення N+1."""
    try:
        if vc.uses_rvc and rvc is not None:
            conv = out_path + ".rvc.wav"
            try:
                secs = rvc.convert(raw_path, conv, model=str(vc.rvc_model), index=str(vc.rvc_index or ""),
                                   pitch=vc.rvc_pitch, index_rate=vc.rvc_index_rate, protect=vc.rvc_protect)
                timings["rvc"] = timings.get("rvc", 0.0) + secs
                _to_pcm(conv, out_path)
                return os.path.getsize(out_path) > 0
            except RVCError as e:
                print(f"⚠️ RVC: {e} — це речення звичайним TTS")
                timings["rvc_failed"] = timings.get("rvc_failed", 0) + 1
            finally:
                with contextlib.suppress(OSError):
                    os.remove(conv)
        _plain_voice(raw_path, out_path, vc)
        return os.path.getsize(out_path) > 0
    except Exception as e:
        print(f"Обробка голосу: {e}")
        return False
    finally:
        with contextlib.suppress(OSError):
            os.remove(raw_path)


def _pad_lead_silence(path: str, ms: int = LEAD_SILENCE_MS) -> None:
    """Дописує тишу на початок wav (16-біт PCM), щоб звуковий пристрій встиг увімкнутися."""
    if ms <= 0:
        return
    try:
        with wave.open(path, "rb") as r:
            params = r.getparams()
            frames = r.readframes(r.getnframes())
        silence = b"\x00" * (int(params.framerate * ms / 1000) * params.sampwidth * params.nchannels)
        with wave.open(path, "wb") as w:
            w.setparams(params)
            w.writeframes(silence + frames)
    except (wave.Error, OSError, EOFError) as e:
        print(f"⚠️ Тиша на початку не додалась: {e}")


def _postprocess_voice(raw_path: str, output_path: str) -> bool:
    """Речення вже пройшли голос постаті (RVC або пониження тону) у _voice_stage — лише перейменовуємо."""
    try:
        os.replace(raw_path, output_path)
        _pad_lead_silence(output_path)
        return os.path.getsize(output_path) > 0
    except OSError as e:
        print(f"Обробка голосу: {e}")
        return False


ROLE_REMINDER = (
    "Нагадування: говори про себе лише від першої особи («я», «мене», «мій»), ніколи не називай себе "
    "на ім'я в третій особі. Не посилайся на «матеріали», «фрагменти», «нарис», «документи» чи «джерела» — "
    "розповідай так, ніби пам'ятаєш це сам. Відповідь — 2–3 речення."
)


def _build_messages(persona: dict, history: list, user_message: str) -> list[dict]:
    system = persona["system_prompt"] + " Відповідай виключно українською мовою, 2-3 реченнями."
    # Матеріали музею: біографія + фрагменти, найближчі до питання (backend/knowledge/<id>/)
    # До пошуку додаємо попереднє питання — щоб уточнення на кшталт «а чому?» теж знаходили матеріали
    prev_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    context = rag.build_context(persona["id"], f"{prev_user} {user_message}", k=RAG_TOP_K)
    if context:
        system += "\n\n" + context
    # Нагадування в самому кінці: малі моделі (gemma3:4b) краще слухаються того, що стоїть ближче до запитання
    system += "\n\n" + ROLE_REMINDER
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": user_message}]


async def generate_fast_video(persona: dict, tts_path: str, video_path: str) -> bool:
    """Відео з пулу кліпів постаті; якщо пулу нема — фото з повільним наближенням."""
    try:
        if has_pool(persona["id"]):
            await asyncio.to_thread(generate_video_from_pool, tts_path, video_path, persona["id"])
        else:
            photo = BASE_DIR / "assets" / (persona.get("photo") or "")
            if not photo.is_file():
                print(f"⚠️ Нема ні кліпів у video_pool/{persona['id']}, ні фото — лише звук")
                return False
            await asyncio.to_thread(generate_video_from_photo, str(photo), tts_path, video_path)
        return os.path.exists(video_path) and os.path.getsize(video_path) > 0
    except Exception as e:
        print(f"❌ Помилка відео-пулу: {e}")
        return False


def _public_base_url(websocket: WebSocket) -> str:
    """База для посилань на файли: env або той самий хост, до якого підключився клієнт."""
    env = os.getenv("PUBLIC_BASE_URL")
    if env:
        return env.rstrip("/")
    # За зворотним проксі (Caddy в Docker) браузер ходить по https, а до бекенду — по http:
    # беремо схему й хост, які бачив браузер, інакше посилання на відео будуть http:// (змішаний контент)
    fwd_proto = (websocket.headers.get("x-forwarded-proto") or "").split(",")[0].strip()
    fwd_host = (websocket.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    scheme = fwd_proto or ("https" if websocket.url.scheme == "wss" else "http")
    host = fwd_host or websocket.headers.get("host") or f"localhost:{PORT}"
    return f"{scheme}://{host}"


@app.get("/")
async def root():
    return {"status": "ok", "message": "LiveTalk API is running"}


PUBLIC_PERSONA_FIELDS = ("id", "name", "short_name", "short_name_genitive", "years", "role", "greeting", "quote",
                         "quote_author", "suggestions")


def _public_persona(data: dict) -> dict:
    """Що з опису постаті бачить фронтенд (без системного промпту)."""
    out = {k: data.get(k) for k in PUBLIC_PERSONA_FIELDS}
    photo = data.get("photo")
    out["photo_url"] = f"/assets/{photo}" if photo and (BASE_DIR / "assets" / photo).is_file() else None
    # кліпи портрета для режиму STREAM_AUDIO (сторінка крутить їх без звуку, поки звучить відповідь)
    pid = data.get("id") or ""
    clips_on = STREAM_AUDIO and data.get("video", True) and PERSONA_ID_RE.match(pid) and has_pool(pid)
    out["clips"] = [f"/clips/{pid}/{p.name}" for p in sorted(pool_dir(pid).glob("*.mp4"))] if clips_on else []
    return out


@app.get("/api/personas")
async def list_personas():
    personas = []
    for f in sorted(PERSONAS_DIR.glob("*.json")):
        with open(f, encoding="utf-8") as fp:
            personas.append(_public_persona(json.load(fp)))
    return personas


@app.get("/api/personas/{persona_id}")
async def get_persona(persona_id: str):
    persona = load_persona(persona_id)
    if persona is None:
        raise HTTPException(status_code=404, detail=f"Постать '{persona_id}' не знайдена")
    return _public_persona(persona)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "stt": stt.engine if stt else None,
        "tts": tts_model is not None,
        "rvc": rvc.device if rvc and rvc.alive() else None,
        "ollama_model": OLLAMA_MODEL,
    }


@app.websocket("/ws/{persona_id}")
async def websocket_dialog(websocket: WebSocket, persona_id: str):
    await websocket.accept()
    persona = load_persona(persona_id)
    if persona is None:
        await websocket.send_json({"type": "error", "message": f"Постать '{persona_id}' не знайдена"})
        await websocket.close(code=4404)
        return

    vc = voice_config(persona, RVC_MODELS_DIR, TTS_VOICE, TTS_PITCH)
    conversation_history = []
    session_id = uuid.uuid4().hex[:8]
    base_url = _public_base_url(websocket)

    await websocket.send_json({"type": "greeting", "text": persona["greeting"], "persona": persona["name"]})

    try:
        while True:
            data = await websocket.receive_json()
            kind = data.get("type")
            if kind not in ("audio", "text"):
                continue

            turn_id = f"{session_id}_{int(time.time() * 1000)}"
            t_turn = time.perf_counter()
            if kind == "text":
                # готове питання (підказка на екрані) — без розпізнавання мови
                user_text = str(data.get("text") or "").strip()[:MAX_TEXT_QUESTION]
            else:
                audio_path = str(INPUT_DIR / f"{turn_id}_input.webm")
                try:
                    await websocket.send_json({"type": "status", "message": "🎙️ Розпізнаю мову..."})
                    with open(audio_path, "wb") as f:
                        f.write(base64.b64decode(data["audio"]))

                    try:
                        user_text = await transcribe_audio(audio_path, persona.get("stt_prompt"))
                    except Exception as e:
                        print(f"STT помилка: {e}")
                        await websocket.send_json({"type": "error", "message": "Не вдалося розпізнати мову."})
                        continue
                finally:
                    # запис користувача більше не потрібен — видаляємо завжди
                    try:
                        os.unlink(audio_path)
                    except OSError:
                        pass

            if not user_text:
                # error, а не status: фронтенд повертає кнопку мікрофона в робочий стан
                await websocket.send_json({"type": "error", "message": "Не розчув. Спробуйте ще раз, ближче до мікрофона."})
                continue

            t_stt = time.perf_counter() - t_turn
            await websocket.send_json({"type": "transcription", "text": user_text})
            await websocket.send_json({"type": "status", "message": "🧠 Думаю..."})
            tts_filename = f"{turn_id}_speech.wav"
            tts_path = str(OUTPUT_DIR / tts_filename)
            loop = asyncio.get_running_loop()

            def _on_text(text: str, loop=loop):
                # викликається з робочого потоку, щойно LLM закінчив — TTS ще може працювати
                for msg in ({"type": "response_text", "text": text},
                            {"type": "status", "message": "🎤 Синтезую голос..."}):
                    asyncio.run_coroutine_threadsafe(websocket.send_json(msg), loop)

            rvc_timings: dict = {}
            first_chunk: dict = {}

            def _on_part(i: int, part: str, loop=loop, turn_id=turn_id, t_turn=t_turn, first_chunk=first_chunk):
                # викликається з воркера, щойно речення i повністю готове (TTS + RVC).
                # Копія під постійним іменем: конвеєр свої частини видаляє, а сторінка ще має її завантажити.
                name = f"{turn_id}_s{i:02d}.wav"
                shutil.copyfile(part, OUTPUT_DIR / name)
                if "t" not in first_chunk:
                    _pad_lead_silence(str(OUTPUT_DIR / name))  # лише перше речення: далі звук уже грає
                first_chunk.setdefault("t", time.perf_counter() - t_turn)
                msg = {"type": "audio_chunk", "index": i, "url": f"{base_url}/static/{name}"}
                asyncio.run_coroutine_threadsafe(websocket.send_json(msg), loop)

            try:
                reply = await asyncio.to_thread(
                    generate_reply,
                    _build_messages(persona, conversation_history, user_text),
                    _llm_stream,
                    partial(_tts_stage, vc=vc),
                    tts_path + ".raw.wav",
                    on_text=_on_text,
                    post=partial(_voice_stage, vc=vc, timings=rvc_timings),
                    on_part=_on_part if STREAM_AUDIO else None,
                )
                reply.timings.update(rvc_timings)
            except Exception as e:
                print(f"LLM помилка: {e}")
                await websocket.send_json({"type": "error", "message": "Не вдалося отримати відповідь від LLM."})
                continue

            response_text = reply.text
            if not response_text:
                await websocket.send_json({"type": "error", "message": "Порожня відповідь від LLM."})
                continue

            conversation_history.append({"role": "user", "content": user_text})
            conversation_history.append({"role": "assistant", "content": response_text})
            conversation_history = conversation_history[-20:]

            t = reply.timings
            timing_head = (
                f"⏱️ [{turn_id}] STT {t_stt:.1f}с | LLM перший токен {t.get('llm_first_token', 0):.1f}с, "
                f"весь {t.get('llm_total', 0):.1f}с | перше речення озвучено {t.get('first_sentence_audio', 0):.1f}с | "
                f"TTS готовий {t.get('total', 0):.1f}с"
                + (f" | RVC {t['rvc']:.1f}с" if "rvc" in t else "")
                + (f" | RVC не впорався: {t['rvc_failed']}" if t.get("rvc_failed") else "")
            )
            retries = f" | повторів через мову: {t['language_retries']}" if t.get("language_retries") else ""

            if STREAM_AUDIO:
                # голос уже йде на сторінку по реченнях — лише повідомляємо, що більше не буде
                with contextlib.suppress(OSError):
                    os.remove(tts_path + ".raw.wav")
                if not reply.streamed:
                    await websocket.send_json({"type": "error", "message": "Не вдалося згенерувати аудіо супровід."})
                    continue
                await websocket.send_json({"type": "audio_end", "count": reply.streamed, "text": response_text})
                print(timing_head + f" | перший звук {first_chunk.get('t', 0):.1f}с від кінця запитання"
                      + f" | разом {time.perf_counter() - t_turn:.1f}с" + retries)
                continue

            if not reply.audio_ok or not await asyncio.to_thread(_postprocess_voice, tts_path + ".raw.wav", tts_path):
                await websocket.send_json({"type": "error", "message": "Не вдалося згенерувати аудіо супровід."})
                continue

            video_filename = f"{turn_id}.mp4"
            video_path = str(OUTPUT_DIR / video_filename)
            t_video = time.perf_counter()
            video_ok = False
            if vc.video:  # "video": false у персоні — лише аудіо
                await websocket.send_json({"type": "status", "message": "🎬 Формую відео..."})
                video_ok = await generate_fast_video(persona, tts_path, video_path)
            print(timing_head + f" | відео {time.perf_counter() - t_video:.1f}с | "
                  f"разом {time.perf_counter() - t_turn:.1f}с" + retries)

            if video_ok:
                video_url = f"{base_url}/static/{video_filename}"
                await websocket.send_json({"type": "video", "url": video_url, "video": video_url, "text": response_text})
            else:
                audio_url = f"{base_url}/static/{tts_filename}"
                await websocket.send_json({"type": "audio", "url": audio_url, "audio": audio_url, "text": response_text})

    except WebSocketDisconnect:
        print(f"Діалог завершено (session: {session_id})")
    except Exception as e:
        print(f"Критична помилка сокету: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=PORT, reload=False)
