import cv2
import logging
from pathlib import Path
from typing import Optional, Union
from pipeline.input_handler import load_image_from_path
from pipeline.preprocess import preprocess_for_ocr
from pipeline.ocr import extract_text, OCRResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def validate_image_path(image_path: Union[str, Path]) -> Optional[Path]:
    path = Path(image_path)
    if not path.exists():
        logger.error(f"Image path does not exist: {path}")
        return None
    if not path.is_file():
        logger.error(f"Path is not a valid file: {path}")
        return None
    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}:
        logger.warning(f"Unsupported image extension: {path.suffix}")
    return path


def process_user_input(image_path: Union[str, Path] = "captured.jpg") -> Optional[OCRResult]:
    path = validate_image_path(image_path)
    if path is None:
        return None

    try:
        img = load_image_from_path(str(path))
        if img is None or img.size == 0:
            logger.error("Loaded image is empty or invalid")
            return None
        
        if len(img.shape) < 2:
            logger.error(f"Invalid image dimensions: {img.shape}")
            return None

        processed = preprocess_for_ocr(img)
        if processed is None or processed.size == 0:
            logger.error("Preprocessing returned an empty image")
            return None

        result = extract_text(processed)
        if result is None:
            logger.error("OCR extraction returned no result")
            return None

        return result
    except cv2.error as cve:
        logger.error(f"OpenCV processing error occurred: {cve}")
        return None
    except Exception as e:
        logger.exception(f"Failed to process input image: {e}")
        return None


if __name__ == "__main":
    res = process_user_input()
    if res:
        print("متن:", res.text)
        print("میانگین اطمینان:", res.average_confidence)
        print("کلمات مشکوک:", [(w.text, w.confidence) for w in res.low_confidence_words])
    else:
        print("خطا در پردازش تصویر")
