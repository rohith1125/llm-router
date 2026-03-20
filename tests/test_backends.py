import pytest
import aiosqlite
from unittest.mock import AsyncMock, patch, MagicMock

@pytest.mark.asyncio
async def test_openai_send_calls_correct_url():
    from proxy.backends.openai_client import send
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = MagicMock(return_value={"choices": []})
    with patch("httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        await send({"model": "llama"}, base_url="https://api.test.com/v1", api_key="key")
        call_args = mock_client.return_value.__aenter__.return_value.post.call_args
        assert "chat/completions" in call_args[0][0]

@pytest.mark.asyncio
async def test_logger_writes_to_db():
    import os
    from proxy.logger import RoutingLogger
    db_path = "/tmp/test_logger_write.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    logger = RoutingLogger(db_path=db_path)
    await logger.init()
    await logger.log("sess1", "claude", score=0.9, fallback=False, latency_ms=42.0, prompt_hash="abc123")
    async with aiosqlite.connect(db_path) as db:
        async with db.execute("SELECT COUNT(*) FROM routing_log") as cur:
            row = await cur.fetchone()
    assert row[0] == 1

@pytest.mark.asyncio
async def test_logger_records_prompt_hash():
    from proxy.logger import RoutingLogger
    db_path = "/tmp/test_logger_hash.db"
    logger = RoutingLogger(db_path=db_path)
    await logger.init()
    await logger.log("sess1", "nvidia", score=0.2, fallback=False, latency_ms=10.0, prompt_hash="deadbeef")
    async with aiosqlite.connect(db_path) as db:
        async with db.execute("SELECT prompt_hash FROM routing_log WHERE session_id='sess1'") as cur:
            row = await cur.fetchone()
    assert row is not None
    assert row[0] == "deadbeef"

@pytest.mark.asyncio
async def test_anthropic_send_uses_correct_headers():
    from proxy.backends.anthropic_client import send
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json = MagicMock(return_value={"type": "message", "content": []})
    with patch("httpx.AsyncClient") as mock_client:
        mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_resp)
        await send({"messages": []}, api_key="test-key-123")
        call_kwargs = mock_client.return_value.__aenter__.return_value.post.call_args
        headers = call_kwargs[1]["headers"]
        assert headers["x-api-key"] == "test-key-123"
        assert "anthropic-version" in headers
