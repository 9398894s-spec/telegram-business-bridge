import logging
from pathlib import Path

import aiohttp

log = logging.getLogger(__name__)

DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
_TIMEOUT = aiohttp.ClientTimeout(total=60)

_CONTENT_TYPES = {
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
}

_TRANSCRIBE_ERRORS = (
    OSError,
    aiohttp.ClientError,
    TimeoutError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
)


def _content_type(path: str) -> str:
    return _CONTENT_TYPES.get(Path(path).suffix.lower(), "application/octet-stream")


def _extract_transcript(data: object) -> str:
    if not isinstance(data, dict):
        raise ValueError("unexpected JSON root")
    if "text" in data:
        text = data["text"]
        if not isinstance(text, str):
            raise ValueError("local stt 'text' field is not a string")
        return text
    transcript = data["results"]["channels"][0]["alternatives"][0]["transcript"]
    if not isinstance(transcript, str):
        raise ValueError("local stt nested 'transcript' field is not a string")
    return transcript


async def _transcribe_local(
    audio_bytes: bytes,
    content_type: str,
    *,
    url: str,
    token: str,
    language: str,
    timeout_sec: float,
) -> tuple[bool, str | None]:
    """Пробует локальный STT-сервис. Возвращает (succeeded, transcript).

    В журнал пишет только статус/класс ошибки (без URL, токена и текста ответа).
    """
    headers = {"Content-Type": content_type}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = {"language": language} if language else None
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, params=params, headers=headers, data=audio_bytes) as resp:
                if resp.status != 200:
                    log.warning("local stt failed: HTTP %s", resp.status)
                    return False, None
                data = await resp.json()
        transcript = _extract_transcript(data)
        return True, (transcript.strip() or None)
    except _TRANSCRIBE_ERRORS as e:
        log.warning("local stt error: %s", type(e).__name__)
        return False, None


async def _transcribe_deepgram(
    audio_bytes: bytes,
    content_type: str,
    path: str,
    api_key: str,
) -> str | None:
    try:
        async with aiohttp.ClientSession(timeout=_TIMEOUT) as session:
            async with session.post(
                DEEPGRAM_URL,
                params={"model": "nova-3", "language": "multi", "smart_format": "true"},
                headers={
                    "Authorization": f"Token {api_key}",
                    "Content-Type": content_type,
                },
                data=audio_bytes,
            ) as resp:
                if resp.status != 200:
                    log.warning("deepgram transcription failed for %s: %s %s", path, resp.status, await resp.text())
                    return None
                data = await resp.json()
        transcript = data["results"]["channels"][0]["alternatives"][0]["transcript"]
        if not isinstance(transcript, str):
            return None
        return transcript or None
    except _TRANSCRIBE_ERRORS as e:
        log.warning("deepgram transcription error for %s: %s", path, e)
        return None


async def transcribe_file(
    path: str,
    api_key: str = "",
    *,
    local_stt_url: str = "",
    local_stt_token: str = "",
    local_stt_language: str = "multi",
    local_stt_timeout_sec: float = 30.0,
) -> str | None:
    """Распознаёт речь в аудиофайле: сначала локальный STT (если задан), затем фолбэк на Deepgram.

    Best-effort: любая ошибка -> None, без исключений.
    """
    try:
        audio_bytes = Path(path).read_bytes()
    except (OSError, ValueError) as e:
        log.warning("transcription read error for %s: %s", path, type(e).__name__)
        return None

    content_type = _content_type(path)
    if local_stt_url:
        ok, text = await _transcribe_local(
            audio_bytes,
            content_type,
            url=local_stt_url,
            token=local_stt_token,
            language=local_stt_language,
            timeout_sec=local_stt_timeout_sec,
        )
        if ok:
            return text
        if not api_key:
            return None

    if not api_key:
        return None

    return await _transcribe_deepgram(audio_bytes, content_type, path, api_key)
