import sys
import cv2
import numpy as np

from pipeline.input_handler import ImageInputError, _limit_size

WINDOW_NAME = "Medicine Reader"


def capture_from_webcam(camera_index: int = 0, max_attempts: int = 3) -> np.ndarray:
    if camera_index < 0:
        raise ValueError("Camera index must be a non-negative integer.")

    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") and _is_windows() else cv2.CAP_ANY
    
    cap = None
    for attempt in range(max_attempts):
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            break
        cap.release()
        if attempt == max_attempts - 1:
            raise ImageInputError(
                f"وبکم با شماره {camera_index} باز نشد. شماره‌ی دیگری را امتحان کنید "
                "یا مطمئن شوید برنامه‌ی دیگری از دوربین استفاده نمی‌کند."
            )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    captured = None
    try:
        _warm_up(cap)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise ImageInputError("خواندن تصویر از وبکم ناموفق بود.")

            preview = frame.copy()
            h, w = preview.shape[:2]
            cv2.putText(
                preview, "SPACE: ضبط | ESC/Q: لغو", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA,
            )
            
            try:
                cv2.imshow(WINDOW_NAME, preview)
            except cv2.error:
                pass

            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                captured = frame
                break
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        if cap is not None and cap.isOpened():
            cap.release()
        try:
            cv2.destroyWindow(WINDOW_NAME)
        except cv2.error:
            cv2.destroyAllWindows()

    if captured is None:
        raise ImageInputError("گرفتن عکس توسط کاربر لغو شد.")
    return _limit_size(captured)


def _warm_up(cap: cv2.VideoCapture, frames: int = 15) -> None:
    for _ in range(max(1, frames)):
        cap.read()


def _is_windows() -> bool:
    return sys.platform.startswith("win")
