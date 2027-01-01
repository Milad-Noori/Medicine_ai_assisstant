import asyncio
import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import edge_tts

VOICE = "fa-IR-DilaraNeural"
RATE = "-10%"
RETRY_COUNT = 3
RETRY_DELAY = 1.0

logger = logging.getLogger(__name__)


class TTSError(Exception):
    """خطای مربوط به تبدیل متن به گفتار."""


def _clean_for_speech(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[«»\"*#_]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\s*\n\s*", ". ", text)
    text = re.sub(r"\.\s*\.", ".", text)
    return text.strip()


async def _synthesize(text: str, path: str) -> None:
    last_error: Optional[Exception] = None
    for attempt in range(RETRY_COUNT):
        try:
            communicate = edge_tts.Communicate(text, VOICE, rate=RATE)
            await communicate.save(path)
            return
        except Exception as exc:
            last_error = exc
            if attempt < RETRY_COUNT - 1:
                await asyncio.sleep(RETRY_DELAY * (attempt + 1))
            else:
                raise last_error


def text_to_speech(text: str, output_path: str = "") -> str:
    if not isinstance(text, str):
        raise TTSError("ورودی باید از نوع متن باشد.")

    cleaned = _clean_for_speech(text)
    if not cleaned:
        raise TTSError("متنی برای تبدیل به گفتار وجود ندارد.")

    target_path = output_path
    if not target_path:
        handle = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        handle.close()
        target_path = handle.name

    try:
        asyncio.run(_synthesize(cleaned, target_path))
    except Exception as exc:
        logger.error("Edge TTS failed: %s", exc)
        if not output_path and Path(target_path).exists():
            try:
                Path(target_path).unlink()
            except OSError:
                pass
        raise TTSError(f"تبدیل به گفتار ناموفق بود (اینترنت را بررسی کنید): {exc}") from exc

    out_file = Path(target_path)
    if not out_file.is_file() or out_file.stat().st_size == 0:
        raise TTSError("فایل صوتی ساخته نشد.")
        
    return target_path
