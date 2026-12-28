import logging
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from tg_business_bridge.transcribe import _content_type, transcribe_file


@pytest.mark.parametrize("path,expected", [
    ("f.oga", "audio/ogg"),
    ("f.ogg", "audio/ogg"),
    ("f.mp3", "audio/mpeg"),
    ("f.m4a", "audio/mp4"),
    ("f.mp4", "audio/mp4"),
    ("f.bin", "application/octet-stream"),
])
def test_content_type_mapping(path, expected):
    assert _content_type(path) == expected


def _mock_session(status=200, json_data=None, text_data=""):
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data or {})
    resp.text = AsyncMock(return_value=text_data)

    post_ctx = MagicMock()
    post_ctx.__aenter__ = AsyncMock(return_value=resp)
    post_ctx.__aexit__ = AsyncMock(return_value=False)

    session = MagicMock()
    session.post = MagicMock(return_value=post_ctx)

    session_ctx = MagicMock()
    session_ctx.__aenter__ = AsyncMock(return_value=session)
    session_ctx.__aexit__ = AsyncMock(return_value=False)
    return session_ctx


def _recording_session_factory(handler):
    """Creates aiohttp.ClientSession factory recording timeout, url, and post kwargs."""
    recorded = []

    def factory(*args, **kwargs):
        timeout = kwargs.get("timeout")
        session = MagicMock()

        def fake_post(url, **pkw):
            recorded.append({"url": url, "timeout": timeout, **pkw})
            outcome = handler(url, pkw)
            if isinstance(outcome, BaseException):
                post_ctx = MagicMock()
                post_ctx.__aenter__ = AsyncMock(side_effect=outcome)
                post_ctx.__aexit__ = AsyncMock(return_value=False)
                return post_ctx
            status, payload, text_body = outcome
            resp = MagicMock()
            resp.status = status
            resp.text = AsyncMock(return_value=text_body)
            if isinstance(payload, BaseException):
                resp.json = AsyncMock(side_effect=payload)
            else:
                resp.json = AsyncMock(return_value=payload)
            post_ctx = MagicMock()
            post_ctx.__aenter__ = AsyncMock(return_value=resp)
            post_ctx.__aexit__ = AsyncMock(return_value=False)
            return post_ctx

        session.post = MagicMock(side_effect=fake_post)
        s_ctx = MagicMock()
        s_ctx.__aenter__ = AsyncMock(return_value=session)
        s_ctx.__aexit__ = AsyncMock(return_value=False)
        return s_ctx

    return factory, recorded


@pytest.mark.asyncio
async def test_transcribe_happy_path(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    payload = {"results": {"channels": [{"alternatives": [{"transcript": "привет мир"}]}]}}
    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", return_value=_mock_session(200, payload)):
        result = await transcribe_file(str(audio), "key")
    assert result == "привет мир"


@pytest.mark.asyncio
async def test_transcribe_error_status_returns_none(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", return_value=_mock_session(500, text_data="boom")):
        result = await transcribe_file(str(audio), "key")
    assert result is None


@pytest.mark.asyncio
async def test_transcribe_empty_transcript_returns_none(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    payload = {"results": {"channels": [{"alternatives": [{"transcript": ""}]}]}}
    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", return_value=_mock_session(200, payload)):
        result = await transcribe_file(str(audio), "key")
    assert result is None


@pytest.mark.asyncio
async def test_transcribe_unexpected_payload_returns_none(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", return_value=_mock_session(200, {"unexpected": True})):
        result = await transcribe_file(str(audio), "key")
    assert result is None


@pytest.mark.asyncio
async def test_transcribe_missing_and_nul_byte_path_returns_none():
    assert await transcribe_file("/nonexistent/path.oga", "key") is None
    assert await transcribe_file("bad\x00.oga", "key") is None


@pytest.mark.asyncio
async def test_local_stt_happy_path_sends_custom_language_timeout_token_and_bytes(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"real-audio-bytes")
    factory, calls = _recording_session_factory(lambda url, pkw: (200, {"text": "локальный текст"}, ""))

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=factory):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://localhost:8735/v1/listen",
            local_stt_token="local-tok",
            local_stt_language="ru",
            local_stt_timeout_sec=12.5,
        )

    assert result == "локальный текст"
    assert len(calls) == 1
    assert calls[0]["url"] == "http://localhost:8735/v1/listen"
    assert calls[0]["params"] == {"language": "ru"}  # catches hardcoded multi mutation
    assert calls[0]["headers"]["Authorization"] == "Bearer local-tok"
    assert calls[0]["data"] == b"real-audio-bytes"
    assert calls[0]["timeout"].total == 12.5


@pytest.mark.asyncio
async def test_local_stt_deepgram_shape_and_no_token_omits_auth(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    payload = {"results": {"channels": [{"alternatives": [{"transcript": "из локального"}]}]}}
    factory, calls = _recording_session_factory(lambda url, pkw: (200, payload, ""))

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=factory):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://localhost:8735/v1/listen",
            local_stt_token="",
        )

    assert result == "из локального"
    assert len(calls) == 1
    assert "Authorization" not in calls[0]["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("local_failure", [
    (503, {}, "down"),
    aiohttp.ClientConnectionError("conn refused secret-in-err"),
    TimeoutError("timed out"),
    (200, ValueError("invalid json"), ""),
    (200, {"results": {"channels": [{"alternatives": [{"transcript": None}]}]}}, ""),
    (200, {"text": 123}, ""),
])
async def test_local_stt_all_failure_modes_fall_back_to_deepgram_without_leaking_secrets(
    tmp_path, caplog, local_failure
):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"voice-payload")

    def handler(url, pkw):
        if "localhost" in url:
            return local_failure
        return (200, {"results": {"channels": [{"alternatives": [{"transcript": "из дипграма"}]}]}}, "")

    factory, calls = _recording_session_factory(handler)
    with caplog.at_level(logging.WARNING, logger="tg_business_bridge.transcribe"):
        with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=factory):
            result = await transcribe_file(
                str(audio),
                "dg-secret-key",
                local_stt_url="http://localhost:8735/v1/listen?secret=SUPERSECRET",
                local_stt_token="tok-secret",
            )

    assert result == "из дипграма"
    assert len(calls) == 2
    assert calls[1]["url"] == "https://api.deepgram.com/v1/listen"
    assert calls[1]["params"] == {"model": "nova-3", "language": "multi", "smart_format": "true"}
    assert calls[1]["headers"]["Authorization"] == "Token dg-secret-key"
    assert calls[1]["data"] == b"voice-payload"
    assert "SUPERSECRET" not in caplog.text
    assert "tok-secret" not in caplog.text
    assert "secret-in-err" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_payload", [
    {"text": ""},
    {"text": "   "},
    {"results": {"channels": [{"alternatives": [{"transcript": ""}]}]}},
])
async def test_local_stt_empty_transcript_does_not_call_deepgram(tmp_path, empty_payload):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    factory, calls = _recording_session_factory(lambda url, pkw: (200, empty_payload, ""))

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=factory):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://localhost:8735/v1/listen",
        )

    assert result is None
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("local_failure", [
    (500, {}, "err"),
    TimeoutError("timeout"),
    (200, {"results": {"channels": [{"alternatives": [{"transcript": None}]}]}}, ""),
])
async def test_local_stt_failure_without_deepgram_key_makes_single_call_and_returns_none(tmp_path, local_failure):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    factory, calls = _recording_session_factory(lambda url, pkw: local_failure)

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=factory):
        result = await transcribe_file(
            str(audio),
            "",
            local_stt_url="http://localhost:8735/v1/listen",
        )

    assert result is None
    assert len(calls) == 1
