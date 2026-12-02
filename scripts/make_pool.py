"""Рендерить пул відеокліпів постаті через SadTalker (один раз, ~1–2 хв на кліп).

Кліпи — це обличчя з фото, що «говорить» нейтральні фрази. Під час діалогу бекенд
склеює їх під тривалість відповіді, тому рендерити в реальному часі не треба.
Звук кліпів не використовується — накладається голос відповіді.

Запуск з кореня репозиторію, з активованим venv БЕКЕНДУ (там є ukrainian-tts):

    python scripts/make_pool.py stetsko --sadtalker G:\\MyProjects\\Live_TalkV2\\sadtalker ^
        --sadtalker-python G:\\MyProjects\\Live_TalkV2\\venv311_new\\Scripts\\python.exe --count 1

Спочатку --count 1: подивись backend/video_pool/stetsko/clip_0.mp4. Якщо добре — без --count (усі 6).
Готові кліпи пропускаються, тож скрипт можна перезапускати.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"

# Нейтральні фрази — лише для руху губ
PHRASES = [
    "Дозвольте мені відповісти на це питання, і я постараюся пояснити все якомога докладніше.",
    "Це дуже цікаве запитання, і до нього варто підійти спокійно, не поспішаючи з висновками.",
    "Я розумію, чому ви про це запитуєте, адже багато людей хочуть дізнатися саме про це.",
    "Давайте розглянемо це уважно, крок за кроком, щоб нічого важливого не залишилося поза увагою.",
    "Про це можна говорити довго, але я спробую сказати головне, що справді має значення.",
    "Дякую вам за запитання, мені приємно, що ви цікавитеся історією і хочете дізнатися більше.",
]
EXPRESSION = [1.0, 1.1, 0.9, 1.2, 1.0, 1.1]


_tts = None


def synth(text: str, wav: Path, voice: str):
    """Озвучка фрази тим самим ukrainian-tts, що й у бекенді, + 16 кГц моно для SadTalker."""
    global _tts
    if _tts is None:
        from ukrainian_tts.tts import TTS
        _tts = TTS(cache_folder=str(BACKEND / "models" / "ukrainian_tts"))
    raw = wav.with_suffix(".raw.wav")
    tts = _tts
    with open(raw, "wb") as f:
        tts.tts(text, voice, "dictionary", f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", "16000", "-ac", "1", str(wav)], check=True)
    raw.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("persona", help="id постаті, напр. stetsko")
    ap.add_argument("--sadtalker", required=True, type=Path, help="папка клонованого SadTalker")
    ap.add_argument("--sadtalker-python", default=sys.executable, help="python з venv, де стоїть SadTalker")
    ap.add_argument("--count", type=int, default=len(PHRASES))
    ap.add_argument("--voice", default="mykyta")
    ap.add_argument("--size", default="256", choices=["256", "512"])
    args = ap.parse_args()

    persona = json.loads((BACKEND / "personas" / f"{args.persona}.json").read_text(encoding="utf-8"))
    photo = BACKEND / "assets" / persona["photo"]
    if not photo.is_file():
        sys.exit(f"Немає фото {photo}")
    if not (args.sadtalker / "inference.py").is_file():
        sys.exit(f"Немає {args.sadtalker / 'inference.py'} — вкажи правильний --sadtalker")

    out = BACKEND / "video_pool" / args.persona
    tmp = out / "_tmp"
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(exist_ok=True)

    n = min(args.count, len(PHRASES))
    for i in range(n):
        clip = out / f"clip_{i}.mp4"
        if clip.exists():
            print(f"⏭️  clip_{i} вже є")
            continue
        wav = tmp / f"a{i}.wav"
        print(f"\n🎙️  [{i + 1}/{n}] озвучка...")
        synth(PHRASES[i], wav, args.voice)

        print(f"🎬 [{i + 1}/{n}] рендер SadTalker (1–2 хв)...")
        before = set(tmp.rglob("*.mp4"))
        r = subprocess.run([
            args.sadtalker_python, "inference.py",
            "--driven_audio", str(wav), "--source_image", str(photo),
            "--result_dir", str(tmp), "--still", "--preprocess", "crop",
            "--size", args.size, "--batch_size", "4",
            "--pose_style", str(i), "--expression_scale", str(EXPRESSION[i]),
        ], cwd=str(args.sadtalker))
        new = sorted(set(tmp.rglob("*.mp4")) - before, key=lambda p: p.stat().st_mtime)
        if r.returncode != 0 or not new:
            print("❌ Відео не створилось — помилка SadTalker вище")
            continue
        # без звуку: у пулі він не потрібен
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(new[-1]), "-an", "-c:v", "copy", str(clip)], check=True)
        print(f"✅ {clip}")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nГотово. Кліпів у пулі «{args.persona}»: {len(list(out.glob('clip_*.mp4')))}")


if __name__ == "__main__":
    main()
