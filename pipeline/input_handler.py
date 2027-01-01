from pathlib import Path
from typing import Union

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
MAX_SIDE = 3000
MAX_FILE_SIZE = 50 * 1024 * 1024


class ImageInputError(Exception):
    pass


def load_image_from_bytes(data: bytes) -> np.ndarray:
    if not data:
        raise ImageInputError('فایل تصویر خالی است.')
    if len(data) > MAX_FILE_SIZE:
        raise ImageInputError('حجم فایل تصویر بیش از حد مجاز است.')
    
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageInputError('فرمت تصویر معتبر نیست یا فایل خراب است.')
    return _limit_size(image)


def load_image_from_path(path: Union[str, Path]) -> np.ndarray:
    file_path = Path(path)
    if not file_path.exists():
        raise ImageInputError(f'فایل پیدا نشد: {path}')
    if not file_path.is_file():
        raise ImageInputError(f'مسیر مشخص شده یک فایل نیست: {path}')
    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageInputError(f'پسوند پشتیبانی نمی‌شود: {file_path.suffix}')
    
    try:
        file_bytes = file_path.read_bytes()
    except OSError as e:
        raise ImageInputError(f'خطا در خواندن فایل تصویر: {e}') from e
        
    return load_image_from_bytes(file_bytes)


def _limit_size(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ImageInputError('فرمت آرایه تصویر نامعتبر است.')
    
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= MAX_SIDE:
        return image
        
    scale = MAX_SIDE / longest
    new_size = (int(width * scale), int(height * scale))
    if new_size[0] <= 0 or new_size[1] <= 0:
        return image
        
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
