"""Збирає відео відповіді з коротких кліпів пулу під тривалість аудіо."""

import os
import random
import subprocess
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VIDEO_POOL_DIR = Path(os.getenv("VIDEO_POOL_DIR", BASE_DIR / "video_pool"))

# Усі кліпи приводяться до одного формату, інакше concat падає
TARGET_W, TARGET_H, TARGET_FPS = 256, 272, 25
SPEED_RANGE = (0.85, 1.15)
REVERSE_CHANCE = 0.3


def _probe_duration(path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_audio_duration(audio_path: str) -> float:
    """Тривалість аудіо файлу в секундах через ffprobe."""
    return _probe_duration(audio_path)


@lru_cache(maxsize=256)
def _clip_duration(path: str, mtime: float) -> float:
    # mtime в ключі кешу — щоб заміна файлу в пулі підхоплювалась
    return _probe_duration(path)


def pool_dir(persona_id: str | None = None) -> Path:
    """Кліпи кожної постаті лежать у video_pool/<persona_id>/."""
    return VIDEO_POOL_DIR / persona_id if persona_id else VIDEO_POOL_DIR


def has_pool(persona_id: str | None = None) -> bool:
    d = pool_dir(persona_id)
    return d.is_dir() and any(d.glob("*.mp4"))


def _pool(persona_id: str | None = None) -> list[tuple[Path, float]]:
    d = pool_dir(persona_id)
    clips = []
    for p in sorted(d.glob("*.mp4" if persona_id else "**/*.mp4")):
        dur = _clip_duration(str(p), p.stat().st_mtime)
        if dur > 0.1:
            clips.append((p, dur))
    if not clips:
        raise FileNotFoundError(f"No videos found in {d}")
    return clips


def generate_video_from_pool(audio_path: str, output_path: str, persona_id: str | None = None) -> str:
    clips = _pool(persona_id)
    audio_duration = get_audio_duration(audio_path)

    # 1. Набираємо кліпи, поки їх РЕАЛЬНА тривалість (з урахуванням швидкості)
    #    не перекриє аудіо із запасом
    segments = []  # (path, speed, reverse)
    total = 0.0
    while total < audio_duration + 0.5:
        path, dur = random.choice(clips)
        speed = round(random.uniform(*SPEED_RANGE), 3)
        segments.append((path, speed, random.random() < REVERSE_CHANCE))
        total += dur / speed

    # 2. Фільтр FFmpeg
    inputs, chains, labels = [], [], []
    for idx, (path, speed, reverse) in enumerate(segments):
        inputs += ["-threads", "1", "-i", str(path)]  # кліпи крихітні; без цього ffmpeg плодить потоки на кожен
        f = f"[{idx}:v]"
        f += "reverse," if reverse else ""
        f += (
            f"setpts=PTS/{speed},"
            # без спотворення пропорцій: заповнюємо кадр і обрізаємо зайве по краях
            f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=increase,crop={TARGET_W}:{TARGET_H},"
            f"setsar=1,fps={TARGET_FPS},format=yuv420p"
            f"[v{idx}]"
        )
        chains.append(f)
        labels.append(f"[v{idx}]")

    concat = f"{''.join(labels)}concat=n={len(segments)}:v=1:a=0[outv]"
    full_filter = ";".join(chains + [concat])

    audio_idx = len(segments)
    inputs += ["-i", audio_path]

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        *inputs,
        "-filter_complex", full_filter,
        "-map", "[outv]",
        "-map", f"{audio_idx}:a:0",
        "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        # Обрізаємо рівно по аудіо; без -shortest, щоб не зрізати звук
        "-t", f"{audio_duration:.3f}",
        "-movflags", "+faststart",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-1000:]}")
    return output_path


# Розмір відео з фото: те саме співвідношення, що й у кліпів пулу, але чіткіше
PHOTO_W, PHOTO_H = 480, 510
PHOTO_ZOOM = 1.06  # наскільки повільно «наближається» камера за всю репліку


def generate_video_from_photo(photo_path: str, audio_path: str, output_path: str) -> str:
    """Запасний варіант, коли пулу кліпів ще нема: фото з повільним наближенням + звук."""
    audio_duration = get_audio_duration(audio_path)
    frames = max(int(audio_duration * TARGET_FPS) + 1, 1)
    step = (PHOTO_ZOOM - 1) / frames
    vf = (
        f"scale={PHOTO_W * 2}:{PHOTO_H * 2}:force_original_aspect_ratio=increase,"
        f"crop={PHOTO_W * 2}:{PHOTO_H * 2}:(iw-ow)/2:(ih-oh)/5,"
        f"zoompan=z='min(zoom+{step:.6f},{PHOTO_ZOOM})':d=1:"
        f"x='iw/2-(iw/zoom/2)':y='ih/3-(ih/zoom/3)':s={PHOTO_W}x{PHOTO_H}:fps={TARGET_FPS},"
        "format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-loop", "1", "-framerate", str(TARGET_FPS), "-i", photo_path,
        "-i", audio_path,
        "-vf", vf,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-t", f"{audio_duration:.3f}",
        "-movflags", "+faststart",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()[-1000:]}")
    return output_path
