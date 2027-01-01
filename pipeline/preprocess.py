import cv2
import numpy as np

MIN_SIDE_FOR_OCR = 1200
MAX_SIDE_FOR_OCR = 4000


def preprocess_for_ocr(image: np.ndarray, binarize: bool = False) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Invalid or empty image provided for preprocessing")
    
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a numpy ndarray")

    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 2:
        gray = image.copy()
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    gray = _upscale_if_small(gray)
    gray = _downscale_if_huge(gray)
    
    try:
        gray = cv2.fastNlMeansDenoising(
            gray, None, h=10, templateWindowSize=7, searchWindowSize=21
        )
    except cv2.error:
        pass

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = _deskew(gray)
    
    if binarize:
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=31, C=10,
        )
    return gray


def _upscale_if_small(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest >= MIN_SIDE_FOR_OCR:
        return gray
    scale = MIN_SIDE_FOR_OCR / longest
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)


def _downscale_if_huge(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest <= MAX_SIDE_FOR_OCR:
        return gray
    scale = MAX_SIDE_FOR_OCR / longest
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    if edges is None or edges.size == 0:
        return 0.0
    
    min_line_len = max(10, gray.shape[1] // 4)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=min_line_len, maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return 0.0
        
    angles = []
    for line in lines:
        if len(line) == 0:
            continue
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) <= 15:
            angles.append(angle)
            
    if not angles:
        return 0.0
    return float(np.median(angles))


def _deskew(gray: np.ndarray) -> np.ndarray:
    angle = _estimate_skew_angle(gray)
    if abs(angle) < 0.5:
        return gray
    height, width = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
