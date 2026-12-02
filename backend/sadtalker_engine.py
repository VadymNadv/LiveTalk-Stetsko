"""
SadTalker Engine — тримає моделі завантаженими в пам'яті та
прогріває (кешує) дані обличчя один раз при старті.

Це усуває найдорожчі операції які раніше виконувались для КОЖНОГО запиту:
1. Запуск нового Python процесу (subprocess) — кілька секунд
2. Завантаження 3 нейронних моделей в GPU — кілька секунд
3. 3DMM Extraction фото (детекція обличчя, кропінг) — 1-2 секунди

Тепер ці кроки виконуються ОДИН РАЗ при старті backend.
Кожен новий запит використовує вже готові:
- Завантажені моделі (CropAndExtract, Audio2Coeff, AnimateFromCoeff)
- Закешовані 3DMM коефіцієнти фото (first_coeff_path, crop_pic_path, crop_info)

І виконує тільки:
- audio2coeff (швидко)
- coeff2video рендер (основний час, але вже без оверхеду завантаження)
"""

import os
import sys
import shutil
import asyncio
from pathlib import Path
from time import strftime

SADTALKER_DIR = None
_engine = None


class SadTalkerEngine:
    def __init__(self, sadtalker_dir: Path, device: str = "cuda"):
        self.sadtalker_dir = str(sadtalker_dir)
        self.device = device
        self.loaded = False

        # Закешовані дані обличчя (заповнюються в warmup())
        self.first_coeff_path = None
        self.crop_pic_path = None
        self.crop_info = None
        self.cached_photo_path = None

        self._add_to_path()

    def _add_to_path(self):
        if self.sadtalker_dir not in sys.path:
            sys.path.insert(0, self.sadtalker_dir)

    def load_models(self, checkpoint_dir="checkpoints", size=256, preprocess="crop", old_version=False):
        """Завантажує всі 3 нейронні моделі один раз. Викликається при старті backend."""
        cwd = os.getcwd()
        try:
            os.chdir(self.sadtalker_dir)
            from src.utils.preprocess import CropAndExtract
            from src.test_audio2coeff import Audio2Coeff
            from src.facerender.animate import AnimateFromCoeff
            from src.utils.init_path import init_path

            current_root_path = self.sadtalker_dir
            self.sadtalker_paths = init_path(
                os.path.join(self.sadtalker_dir, checkpoint_dir),
                os.path.join(current_root_path, 'src/config'),
                size, old_version, preprocess
            )

            print("   ⏳ Завантажую CropAndExtract...")
            self.preprocess_model = CropAndExtract(self.sadtalker_paths, self.device)

            print("   ⏳ Завантажую Audio2Coeff...")
            self.audio_to_coeff = Audio2Coeff(self.sadtalker_paths, self.device)

            print("   ⏳ Завантажую AnimateFromCoeff...")
            self.animate_from_coeff = AnimateFromCoeff(self.sadtalker_paths, self.device)

            self.loaded = True
            print("   ✅ Усі моделі SadTalker завантажені в пам'ять")
        finally:
            os.chdir(cwd)

    def warmup(self, photo_path: str, preprocess="crop", size=256):
        """
        Прогрів — обробляє фото ОДИН РАЗ і кешує результат.
        Кожен наступний виклик generate() використає ці закешовані дані
        замість повторної обробки фото.
        """
        if not self.loaded:
            raise RuntimeError("Спочатку викликай load_models()")

        cwd = os.getcwd()
        try:
            os.chdir(self.sadtalker_dir)

            warmup_dir = os.path.join(self.sadtalker_dir, "warmup_cache")
            os.makedirs(warmup_dir, exist_ok=True)
            first_frame_dir = os.path.join(warmup_dir, "first_frame_dir")
            os.makedirs(first_frame_dir, exist_ok=True)

            print(f"   ⏳ Прогрів фото: {photo_path}")
            first_coeff_path, crop_pic_path, crop_info = self.preprocess_model.generate(
                photo_path, first_frame_dir, preprocess,
                source_image_flag=True, pic_size=size
            )

            if first_coeff_path is None:
                raise RuntimeError("Не вдалось обробити фото для прогріву (обличчя не знайдено?)")

            self.first_coeff_path = first_coeff_path
            self.crop_pic_path = crop_pic_path
            self.crop_info = crop_info
            self.cached_photo_path = photo_path

            print("   ✅ Фото прогріте та закешоване — наступні запити будуть швидшими")
        finally:
            os.chdir(cwd)

    def generate(self, audio_path: str, output_path: str, photo_path: str = None,
                 preprocess="crop", size=256, batch_size=4, still=True,
                 pose_style=0, expression_scale=1.0, enhancer=None) -> bool:
        """
        Генерує відео використовуючи ЗАКЕШОВАНІ дані обличчя (якщо photo_path
        збігається з прогрітим) — пропускає найдорожчий крок 3DMM extraction.
        """
        if not self.loaded:
            return False

        cwd = os.getcwd()
        try:
            os.chdir(self.sadtalker_dir)
            from src.generate_batch import get_data
            from src.generate_facerender_batch import get_facerender_data

            use_cache = (
                self.first_coeff_path is not None and
                (photo_path is None or photo_path == self.cached_photo_path)
            )

            save_dir = os.path.join(self.sadtalker_dir, "tmp_render", strftime("%Y_%m_%d_%H.%M.%S"))
            os.makedirs(save_dir, exist_ok=True)

            if use_cache:
                # 🚀 Швидкий шлях — фото вже прогріте, пропускаємо 3DMM extraction
                first_coeff_path = self.first_coeff_path
                crop_pic_path = self.crop_pic_path
                crop_info = self.crop_info
                pic_path = self.cached_photo_path
            else:
                # Повільний шлях — нове фото, обробляємо з нуля
                first_frame_dir = os.path.join(save_dir, 'first_frame_dir')
                os.makedirs(first_frame_dir, exist_ok=True)
                first_coeff_path, crop_pic_path, crop_info = self.preprocess_model.generate(
                    photo_path, first_frame_dir, preprocess,
                    source_image_flag=True, pic_size=size
                )
                pic_path = photo_path
                if first_coeff_path is None:
                    return False

            # audio2coeff (швидко, ~1сек)
            batch = get_data(first_coeff_path, audio_path, self.device, None, still=still)
            coeff_path = self.audio_to_coeff.generate(batch, save_dir, pose_style, None)

            # coeff2video (основний час рендеру)
            data = get_facerender_data(
                coeff_path, crop_pic_path, first_coeff_path, audio_path,
                batch_size, None, None, None,
                expression_scale=expression_scale, still_mode=still,
                preprocess=preprocess, size=size
            )

            result = self.animate_from_coeff.generate(
                data, save_dir, pic_path, crop_info,
                enhancer=enhancer, background_enhancer=None,
                preprocess=preprocess, img_size=size
            )

            final_path = save_dir + '.mp4'
            shutil.move(result, final_path)
            shutil.copy(final_path, output_path)

            # Чистимо тимчасові файли
            shutil.rmtree(save_dir, ignore_errors=True)
            if os.path.exists(final_path):
                os.unlink(final_path)

            return True

        except Exception as e:
            print(f"   ❌ SadTalker engine помилка: {e}")
            import traceback
            traceback.print_exc()
            return False
        finally:
            os.chdir(cwd)


def init_engine(sadtalker_dir: Path, device: str = "cuda") -> SadTalkerEngine:
    """Створює та повертає глобальний екземпляр engine."""
    global _engine
    _engine = SadTalkerEngine(sadtalker_dir, device)
    return _engine


def get_engine() -> SadTalkerEngine:
    return _engine
