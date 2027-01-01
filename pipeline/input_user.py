import cv2
import logging
from pathlib import Path
from typing import Optional, Union, Tuple
from pipeline.input_handler import load_image_from_path
from pipeline.preprocess import preprocess_for_ocr
from pipeline.ocr import extract_text, OCRResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
MAX_IMAGE_DIMENSION = 8192
MIN_IMAGE_DIMENSION = 16


def validate_image_path(image_path: Union[str, Path]) -> Optional[Path]:
    try:
        path = Path(image_path)
    except Exception as e:
        logger.error(f"Invalid path format provided: {e}")
        return None

    if not path.exists():
        logger.error(f"Image path does not exist: {path}")
        return None
    if not path.is_file():
        logger.error(f"Path is not a valid file: {path}")
        return None
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning(f"Unsupported image extension: {path.suffix}")
    return path


def validate_image_dimensions(img: cv2.Mat) -> bool:
    if img is None or img.size == 0:
        logger.error("Loaded image is empty or invalid")
        return False
        
    if len(img.shape) < 2:
        logger.error(f"Invalid image dimensions shape: {img.shape}")
        return False

    height, width = img.shape[:2]
    if height < MIN_IMAGE_DIMENSION or width < MIN_IMAGE_DIMENSION:
        logger.error(f"Image dimensions too small: {width}x{height}")
        return False
        
    if height > MAX_IMAGE_DIMENSION or width > MAX_IMAGE_DIMENSION:
        logger.error(f"Image dimensions exceed maximum limit: {width}x{height}")
        return False

    return True


def process_user_input(image_path: Union[str, Path] = "captured.jpg") -> Optional[OCRResult]:
    path = validate_image_path(image_path)
    if path is None:
        return None

    try:
        img = load_image_from_path(str(path))
        if not validate_image_dimensions(img):
            return None

        processed = preprocess_for_ocr(img)
        if processed is None or processed.size == 0:
            logger.error("Preprocessing returned an empty image")
            return None

        if not validate_image_dimensions(processed):
            logger.error("Preprocessed image dimensions are invalid")
            return None

        result = extract_text(processed)
        if result is None:
            logger.error("OCR extraction returned no result")
            return None

        return result
    except cv2.error as cve:
        logger.error(f"OpenCV processing error occurred: {cve}")
        return None
    except MemoryError:
        logger.error("Out of memory error while processing image")
        return None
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
