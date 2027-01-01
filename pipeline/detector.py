import numpy as np
from typing import Optional, Tuple
from ultralytics import YOLO

MODEL_PATH = "model/yolo8n.pt"
CONFIDENCE = 0.4
PADDING = 15

_model: Optional[YOLO] = None


def _get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(MODEL_PATH)
    return _model


def _clamp_coords(coords: np.ndarray, shape: Tuple[int, ...]) -> Optional[Tuple[int, int, int, int]]:
    if coords.size < 4:
        return None
    
    x1, y1, x2, y2 = coords[:4].astype(int)
    height, width = shape[:2]
    
    x1 = max(0, x1 - PADDING)
    y1 = max(0, y1 - PADDING)
    x2 = min(width, x2 + PADDING)
    y2 = min(height, y2 + PADDING)
    
    if x1 >= x2 or y1 >= y2:
        return None
        
    return int(x1), int(y1), int(x2), int(y2)


def crop_medicine(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy ndarray")
    
    if image.size == 0 or image.ndim < 2:
        return image

    try:
        results = _get_model()(image, conf=CONFIDENCE, verbose=False)
    except Exception:
        return image

    if not results or len(results) == 0:
        return image

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return image

    try:
        confidences = boxes.conf.cpu().numpy()
        if confidences.size == 0:
            return image
        
        best = int(confidences.argmax())
        coords = boxes.xyxy[best].cpu().numpy()
        
        bounded = _clamp_coords(coords, image.shape)
        if bounded is None:
            return image
            
        x1, y1, x2, y2 = bounded
    except Exception:
        return image
        
    return image[y1:y2, x1:x2]
