import cv2
import logging
from pathlib import Path
from typing import Optional
from pipeline.input_handler import load_image_from_path
from pipeline.preprocess import preprocess_for_ocr
from pipeline.ocr import extract_text, OCRResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def process_user_input(image_path: str = "captured.jpg") -> Optional[OCRResult]:
    path = Path(image_path)
    if not path.is_file():
        logger.error(f"Image file not found: {path}")
        return None

    try:
        img = load_image_from_path(str(path))
        if img is None or img.size == 0:
            logger.error("Loaded image is empty or invalid")
            return None
        
        processed = preprocess_for_ocr(img)
        result = extract_text(processed)
        return result
    except Exception as e:
        logger.exception(f"Failed to process input image: {e}")
        return None


if __name__ == "__main__":
    res = process_user_input()
    if res:
        print("متن:", res.text)
        print("میانگین اطمینان:", res.average_confidence)
        print("کلمات مشکوک:", [(w.text, w.confidence) for w in res.low_confidence_words])
    else:
        print("خطا در پردازش تصویر")
