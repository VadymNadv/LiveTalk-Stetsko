"""Готує датасет голосу для навчання RVC (або референс для OmniVoice) з архівних записів.

Що робить:
  1. Декодує кожен файл з raw/ у моно 44.1 кГц.
  2. Вирізає фрагменти зі списку виключень (чужі голоси, музика, оплески).
  3. Легко чистить: high-pass 70 Гц (гул, стуки), подавлення мережевого гулу 50 Гц і гармонік,
     спектральне шумозаглушення ffmpeg (afftdn) — помірне, щоб не "замилити" голос.
  4. (опційно) Відновлює високі частоти через VoiceFixer — архівні записи глухі (~2.5 кГц).
  5. Ріже за паузами на шматки 3–10 с, нормалізує гучність, відкидає надто тихі/короткі.
  6. Пише dataset/<speaker>/*.wav, manifest.csv і reference.wav (найчистіші ~10 с — для OmniVoice).

Залежності: python 3.10+, numpy, ffmpeg у PATH. Для --restore: pip install voicefixer (потрібна GPU).

Приклад:
  python scripts/prepare_voice_dataset.py ^
      --raw voice_data/stetsko/raw --out voice_data/stetsko/dataset --exclude voice_data/stetsko/exclude.json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SR = 44100
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}

# afftdn: nr — сила подавлення (дБ), nf — рівень шуму (дБ). Помірні значення: архівний голос крихкий.
CLEAN_FILTER = (
    "highpass=f=70,"
    "bandreject=f=50:width_type=h:w=4,bandreject=f=100:width_type=h:w=4,"
    "bandreject=f=150:width_type=h:w=4,bandreject=f=250:width_type=h:w=6,bandreject=f=300:width_type=h:w=6,"
    "afftdn=nr=12:nf=-45"
)


# ───────────────────────── аудіо I/O ─────────────────────────

def decode(path: Path, filters: str | None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR)]
    if filters:
        cmd += ["-af", filters]
    cmd += ["-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


# ───────────────────────── VAD і нарізка ─────────────────────────

HOP = int(0.02 * SR)  # 20 мс


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // HOP
    fr = x[: n * HOP].reshape(n, HOP)
    return 20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)


def speech_mask(db: np.ndarray) -> tuple[np.ndarray, float, float]:
    noise, loud = np.percentile(db, 10), np.percentile(db, 95)
    m = db > noise + 0.4 * (loud - noise)
    return m, float(noise), float(loud)


def split_points(m: np.ndarray, min_s=3.0, max_s=10.0, min_pause_s=0.25) -> list[tuple[int, int]]:
    """Ріже маску мови на шматки min_s..max_s, різ — лише в паузах (щоб не рвати слова)."""
    f = lambda s: int(s / 0.02)
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    # зливаємо мовні ділянки, між якими пауза коротша за min_pause_s
    blobs = []
    for s, e in zip(starts, ends, strict=True):
        if blobs and s - blobs[-1][1] < f(min_pause_s):
            blobs[-1][1] = e
        else:
            blobs.append([s, e])
    chunks, cur = [], None
    for s, e in blobs:
        if cur is None:
            cur = [s, e]
        elif e - cur[0] <= f(max_s):
            cur[1] = e
        else:
            chunks.append(cur)
            cur = [s, e]
        while cur[1] - cur[0] > f(max_s):  # одна довга фраза без пауз — ріжемо жорстко
            chunks.append([cur[0], cur[0] + f(max_s)])
            cur[0] += f(max_s)
    if cur:
        chunks.append(cur)
    pad = f(0.12)
    return [(max(0, s - pad), e + pad) for s, e in chunks if e - s >= f(min_s)]


def brightness_db(seg: np.ndarray) -> float:
    """Енергія 2.5–6 кГц відносно 0.2–1 кГц. Дуже глухий запис (тел. якість і гірше): ~-55 дБ; придатний архівний: ~-35…-28; студійний: -20…-10."""
    n = 2048
    fr = seg[: len(seg) // n * n].reshape(-1, n) * np.hanning(n)
    p = (np.abs(np.fft.rfft(fr, axis=1)) ** 2).mean(0)
    f = np.fft.rfftfreq(n, 1 / SR)
    hi = p[(f > 2500) & (f < 6000)].mean()
    lo = p[(f > 200) & (f < 1000)].mean()
    return float(10 * np.log10(hi / lo + 1e-12))


def apply_excludes(x: np.ndarray, ranges: list[list[float | None]]) -> np.ndarray:
    """Глушить виключені інтервали (секунди; None як кінець = до кінця файлу)."""
    x = x.copy()
    for start, end in ranges:
        a = int(start * SR)
        b = len(x) if end is None else int(end * SR)
        x[a:b] = 0
    return x


# ───────────────────────── відновлення ─────────────────────────

def restore_voicefixer(src: Path, dst: Path) -> None:
    try:
        from voicefixer import VoiceFixer
    except ImportError:
        sys.exit("Для --restore потрібен VoiceFixer: pip install voicefixer")
    import torch

    VoiceFixer().restore(input=str(src), output=str(dst), cuda=torch.cuda.is_available(), mode=0)


# ───────────────────────── main ─────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="папка з оригінальними записами")
    ap.add_argument("--out", type=Path, required=True, help="куди писати датасет")
    ap.add_argument("--exclude", type=Path, help='JSON: {"<назва файлу без розширення>": [[start_s, end_s|null], ...]}')
    ap.add_argument("--speaker", default="stetsko")
    ap.add_argument("--restore", action="store_true", help="відновити високі частоти VoiceFixer (GPU)")
    ap.add_argument("--min-brightness", type=float, default=-40.0,
                    help="відкидати глухі шматки (дБ, див. brightness_db). -100 — не відкидати")
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=10.0)
    args = ap.parse_args()

    excludes = json.loads(args.exclude.read_text(encoding="utf-8")) if args.exclude else {}
    files = sorted(p for p in args.raw.iterdir() if p.suffix.lower() in AUDIO_EXT)
    if not files:
        sys.exit(f"У {args.raw} нема аудіофайлів")

    clean_dir = args.out / "_clean"
    chunk_dir = args.out / args.speaker
    rows, best = [], None  # best = (score, path) для reference.wav
    dropped_dull = 0.0

    for p in files:
        key = next((k for k in excludes if p.stem.startswith(k) or k in p.stem), None)
        print(f"▶ {p.name}" + (f"  (виключення: {excludes[key]})" if key else ""))

        x = decode(p, CLEAN_FILTER)
        if key:
            x = apply_excludes(x, excludes[key])

        if args.restore:
            tmp_in, tmp_out = clean_dir / f"{p.stem}.wav", clean_dir / f"{p.stem}.restored.wav"
            write_wav(tmp_in, x)
            print("   ⏳ VoiceFixer...")
            restore_voicefixer(tmp_in, tmp_out)
            x = decode(tmp_out, None)

        db = frame_db(x)
        m, noise, loud = speech_mask(db)
        kept = 0.0
        for i, (s, e) in enumerate(split_points(m, args.min_sec, args.max_sec)):
            seg = x[s * HOP : e * HOP]
            seg_db = db[s:e]
            snr = float(np.percentile(seg_db, 90) - noise)
            if snr < 15:  # надто тихо або суцільний шум
                continue
            bright = brightness_db(seg)
            if bright < args.min_brightness:  # глухий шматок навчить модель глухого голосу
                dropped_dull += len(seg) / SR
                continue
            peak = np.abs(seg).max()
            seg = seg / peak * 0.89 if peak > 0 else seg  # -1 dBFS
            out = chunk_dir / f"{p.stem[:40]}_{i:05d}.wav"
            write_wav(out, seg)
            dur = len(seg) / SR
            kept += dur
            rows.append([out.name, p.name, round(s * 0.02, 2), round(e * 0.02, 2), round(dur, 2), round(snr, 1),
                         round(bright, 1)])
            score = snr + 2 * bright  # для референсу важливіша "яскравість", ніж тиша
            if 8 <= dur <= 12 and (best is None or score > best[0]):
                best = (score, out)
        print(f"   ✅ {kept / 60:.1f} хв мови (SNR ~{loud - noise:.0f} дБ)")

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chunk", "source", "start_s", "end_s", "duration_s", "snr_db", "brightness_db"])
        w.writerows(rows)
    if best:
        write_wav(args.out / "reference.wav", read_wav(best[1]))

    total = sum(r[4] for r in rows)
    print(f"\nГотово: {len(rows)} шматків, {total / 60:.1f} хв → {chunk_dir}")
    if dropped_dull:
        print(f"Відкинуто глухих шматків: {dropped_dull / 60:.1f} хв (--min-brightness {args.min_brightness})")
    print(f"manifest: {args.out / 'manifest.csv'}")
    if best:
        print(f"reference.wav (для OmniVoice): {best[1].name}")
    if total < 600:
        print("⚠️ Менше 10 хв — для RVC замало, додайте записів.")


if __name__ == "__main__":
    main()
