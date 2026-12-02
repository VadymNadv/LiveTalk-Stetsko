"""
Скрипт для підготовки та тестування голосу постаті.
Використання: python clone_voice.py --audio path/to/audio.wav --persona shevchenko
"""

import argparse
import os
import sys
from pathlib import Path

import librosa
import soundfile as sf
import torch


def prepare_voice_sample(audio_path: str, persona_id: str, output_dir: str = "../backend/uploads"):
    """
    Підготувати зразок голосу для XTTS клонування.
    - Конвертує в WAV 22050Hz mono
    - Обрізає до 60 секунд (оптимально для XTTS)
    - Нормалізує гучність
    """
    print(f"📂 Завантажую аудіо: {audio_path}")
    audio, sr = librosa.load(audio_path, sr=22050, mono=True)

    # Обрізаємо до 60 секунд
    max_samples = 60 * 22050
    if len(audio) > max_samples:
        audio = audio[:max_samples]
        print(f"✂️ Обрізано до 60 секунд")

    # Нормалізація
    audio = audio / (abs(audio).max() + 1e-8)

    output_path = Path(output_dir) / f"{persona_id}_voice.wav"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, 22050)
    print(f"✅ Голос збережено: {output_path}")
    return str(output_path)


def test_voice_clone(persona_id: str, test_text: str = "Слава Україні! Героям слава!"):
    """Тест клонованого голосу."""
    print(f"\n🎤 Тестую клонований голос для: {persona_id}")

    try:
        from TTS.api import TTS
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        if torch.cuda.is_available():
            tts = tts.to("cuda")
            print("🚀 Використовую GPU")

        voice_sample = Path("../backend/uploads") / f"{persona_id}_voice.wav"
        output_path = f"test_output_{persona_id}.wav"

        if voice_sample.exists():
            tts.tts_to_file(
                text=test_text,
                speaker_wav=str(voice_sample),
                language="uk",
                file_path=output_path
            )
            print(f"✅ Тестове аудіо збережено: {output_path}")
            print(f"   Прослухай: {output_path}")
        else:
            print(f"❌ Зразок голосу не знайдено: {voice_sample}")
            print("   Спочатку підготуй зразок: python clone_voice.py --audio audio.wav --persona shevchenko")

    except ImportError:
        print("❌ Coqui TTS не встановлено. Запусти: pip install TTS")
    except Exception as e:
        print(f"❌ Помилка: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Підготовка голосу постаті")
    parser.add_argument("--audio", help="Шлях до аудіо файлу (wav/mp3/etc)")
    parser.add_argument("--persona", required=True, help="ID постаті (наприклад: shevchenko)")
    parser.add_argument("--test", action="store_true", help="Тільки тест без підготовки")
    parser.add_argument("--text", default="Мені тридцять літ минуло, а я ще не жив для себе!", help="Текст для тесту")

    args = parser.parse_args()

    if args.test:
        test_voice_clone(args.persona, args.text)
    elif args.audio:
        path = prepare_voice_sample(args.audio, args.persona)
        test_voice_clone(args.persona, args.text)
    else:
        print("❌ Вкажи --audio або --test")
        parser.print_help()
