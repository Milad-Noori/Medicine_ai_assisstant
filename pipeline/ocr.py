import os
import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

DEFAULT_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
OCR_LANGUAGES = "eng+fas"
MIN_CONFIDENCE = 40
LOW_CONFIDENCE_LIMIT = 70


class OCRError(Exception):
    pass


@dataclass
class OCRWord:
    text: str
    confidence: float
    box: Tuple[int, int, int, int]


@dataclass
class OCRResult:
    text: str
    words: List[OCRWord] = field(default_factory=list)
    low_confidence_words: List[OCRWord] = field(default_factory=list)
    average_confidence: float = 0.0


def _setup_tesseract() -> None:
    if os.path.isfile(DEFAULT_TESSERACT_PATH):
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_PATH
    try:
        pytesseract.get_tesseract_version()
    except (pytesseract.TesseractNotFoundError, Exception) as exc:
        raise OCRError(
            "Tesseract پیدا نشد. آن را نصب کنید یا مسیرش را در DEFAULT_TESSERACT_PATH بگذارید."
        ) from exc


def extract_text(image: np.ndarray, psm_mode: int = 6) -> OCRResult:
    _setup_tesseract()
    if image is None or not isinstance(image, np.ndarray):
        raise OCRError("تصویر ورودی نامعتبر یا خالی است.")
    
    if image.size == 0:
        raise OCRError("تصویر ورودی OCR خالی است.")

    try:
        rgb = _to_rgb(image)
        config_str = f"--oem 3 --psm {psm_mode}"
        data = pytesseract.image_to_data(
            rgb, lang=OCR_LANGUAGES, config=config_str, output_type=Output.DICT
        )
    except Exception as exc:
        raise OCRError(f"خطا در پردازش تصویر توسط موتور OCR: {str(exc)}") from exc

    words = []
    n_boxes = len(data.get("text", []))
    for i in range(n_boxes):
        raw_text = data["text"][i]
        if not raw_text:
            continue
            
        text = raw_text.strip()
        if not text:
            continue
            
        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue
            
        if confidence < MIN_CONFIDENCE:
            continue
            
        box = (
            int(data["left"][i]),
            int(data["top"][i]),
            int(data["width"][i]),
            int(data["height"][i])
        )
        words.append(OCRWord(text=text, confidence=confidence, box=box))

    if not words:
        return OCRResult(text="")

    full_text = _clean_text(" ".join(w.text for w in words))
    low = [w for w in words if w.confidence < LOW_CONFIDENCE_LIMIT]
    average = sum(w.confidence for w in words) / len(words)
    
    return OCRResult(
        text=full_text,
        words=words,
        low_confidence_words=low,
        average_confidence=round(average, 1),
    )


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _clean_text(text: str) -> str:
    text = re.sub(r"[|_~`]+-", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
