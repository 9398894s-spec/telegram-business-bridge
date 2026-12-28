from unittest.mock import AsyncMock, MagicMock, patch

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
async def test_transcribe_missing_file_returns_none():
    result = await transcribe_file("/nonexistent/path.oga", "key")
    assert result is None


@pytest.mark.asyncio
async def test_local_stt_happy_path_skips_deepgram(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    calls = []

    def make_session(*args, **kwargs):
        resp = MagicMock()
        resp.status = 200
        resp.json = AsyncMock(return_value={"text": "локальный текст"})
        resp.text = AsyncMock(return_value="")

        post_ctx = MagicMock()
        post_ctx.__aenter__ = AsyncMock(return_value=resp)
        post_ctx.__aexit__ = AsyncMock(return_value=False)

        session = MagicMock()

        def fake_post(url, **pkw):
            calls.append((url, pkw))
            return post_ctx

        session.post = MagicMock(side_effect=fake_post)
        s_ctx = MagicMock()
        s_ctx.__aenter__ = AsyncMock(return_value=session)
        s_ctx.__aexit__ = AsyncMock(return_value=False)
        return s_ctx

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=make_session):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://127.0.0.1:8735/v1/listen",
            local_stt_token="local-tok",
            local_stt_language="multi",
        )

    assert result == "локальный текст"
    assert len(calls) == 1
    url, pkw = calls[0]
    assert url == "http://127.0.0.1:8735/v1/listen"
    assert pkw["params"] == {"language": "multi"}
    assert pkw["headers"]["Authorization"] == "Bearer local-tok"


@pytest.mark.asyncio
async def test_local_stt_failure_falls_back_to_deepgram(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    calls = []

    def make_session(*args, **kwargs):
        session = MagicMock()

        def fake_post(url, **pkw):
            calls.append(url)
            resp = MagicMock()
            if "127.0.0.1" in url:
                resp.status = 503
                resp.text = AsyncMock(return_value="unavailable")
                resp.json = AsyncMock(return_value={})
            else:
                resp.status = 200
                resp.text = AsyncMock(return_value="")
                resp.json = AsyncMock(
                    return_value={"results": {"channels": [{"alternatives": [{"transcript": "из дипграма"}]}]}}
                )
            post_ctx = MagicMock()
            post_ctx.__aenter__ = AsyncMock(return_value=resp)
            post_ctx.__aexit__ = AsyncMock(return_value=False)
            return post_ctx

        session.post = MagicMock(side_effect=fake_post)
        s_ctx = MagicMock()
        s_ctx.__aenter__ = AsyncMock(return_value=session)
        s_ctx.__aexit__ = AsyncMock(return_value=False)
        return s_ctx

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=make_session):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://127.0.0.1:8735/v1/listen",
        )

    assert result == "из дипграма"
    assert len(calls) == 2
    assert "127.0.0.1" in calls[0]
    assert "deepgram.com" in calls[1]


@pytest.mark.asyncio
async def test_local_stt_empty_transcript_does_not_call_deepgram(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    calls = []

    def make_session(*args, **kwargs):
        session = MagicMock()

        def fake_post(url, **pkw):
            calls.append(url)
            resp = MagicMock()
            resp.status = 200
            resp.json = AsyncMock(return_value={"text": ""})
            resp.text = AsyncMock(return_value="")
            post_ctx = MagicMock()
            post_ctx.__aenter__ = AsyncMock(return_value=resp)
            post_ctx.__aexit__ = AsyncMock(return_value=False)
            return post_ctx

        session.post = MagicMock(side_effect=fake_post)
        s_ctx = MagicMock()
        s_ctx.__aenter__ = AsyncMock(return_value=session)
        s_ctx.__aexit__ = AsyncMock(return_value=False)
        return s_ctx

    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", side_effect=make_session):
        result = await transcribe_file(
            str(audio),
            "dg-key",
            local_stt_url="http://127.0.0.1:8735/v1/listen",
        )

    assert result is None
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_local_stt_failure_without_deepgram_key_returns_none(tmp_path):
    audio = tmp_path / "f.oga"
    audio.write_bytes(b"audio-bytes")
    with patch("tg_business_bridge.transcribe.aiohttp.ClientSession", return_value=_mock_session(500, text_data="err")):
        result = await transcribe_file(
            str(audio),
            "",
            local_stt_url="http://127.0.0.1:8735/v1/listen",
        )
    assert result is None
