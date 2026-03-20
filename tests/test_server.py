import pytest
import json
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch

@pytest.fixture()
async def client():
    from proxy.server import app, store, routing_logger
    await store.init()
    await routing_logger.init()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    await store.close()

@pytest.mark.asyncio
async def test_health_check(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("ok", "degraded")

@pytest.mark.asyncio
async def test_routes_to_claude_when_score_high(client):
    """High complexity score -> Claude."""
    from proxy.server import router as proxy_router
    proxy_router._score = lambda msgs: 0.9  # force Claude

    mock_response = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    with patch("proxy.server.anthropic_send", new=AsyncMock(return_value=mock_response)):
        resp = await client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            headers={"x-session-id": "test-session-1"},
        )
    assert resp.status_code == 200
    assert resp.json()["content"][0]["text"] == "Hello!"

@pytest.mark.asyncio
async def test_nvidia_failure_falls_back_to_claude(client):
    """NVIDIA non-streaming failure -> fallback to Claude."""
    from proxy.server import router as proxy_router
    proxy_router._score = lambda msgs: 0.1  # force NVIDIA

    mock_response = {
        "id": "msg_fallback",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Fallback response"}],
        "model": "claude-sonnet-4-6",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    with patch("proxy.server.openai_send", new=AsyncMock(side_effect=Exception("NVIDIA down"))), \
         patch("proxy.server.anthropic_send", new=AsyncMock(return_value=mock_response)):
        resp = await client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            headers={"x-session-id": "test-session-2"},
        )
    assert resp.status_code == 200
    assert resp.json()["content"][0]["text"] == "Fallback response"

@pytest.mark.asyncio
async def test_context_injected_on_second_request(client):
    from proxy.server import router as proxy_router, store
    proxy_router._score = lambda msgs: 0.9

    first_response = {
        "id": "msg_1", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "First reply"}],
        "model": "claude-sonnet-4-6", "stop_reason": "end_turn",
        "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    second_response = {**first_response, "id": "msg_2",
                       "content": [{"type": "text", "text": "Second reply"}]}

    captured_bodies = []
    async def mock_send(body, api_key):
        captured_bodies.append(body.copy())
        return first_response if len(captured_bodies) == 1 else second_response

    with patch("proxy.server.anthropic_send", new=mock_send):
        await client.post("/v1/messages",
            json={"model": "claude-sonnet-4-6",
                  "messages": [{"role": "user", "content": "First question"}],
                  "max_tokens": 100},
            headers={"x-session-id": "ctx-test-session"})
        await client.post("/v1/messages",
            json={"model": "claude-sonnet-4-6",
                  "messages": [{"role": "user", "content": "Second question"}],
                  "max_tokens": 100},
            headers={"x-session-id": "ctx-test-session"})

    # Second request must contain history from first
    assert len(captured_bodies) == 2
    second_body_messages = captured_bodies[1]["messages"]
    message_contents = [str(m.get("content", "")) for m in second_body_messages]
    assert any("First question" in c for c in message_contents)

@pytest.mark.asyncio
async def test_404_on_unknown_route(client):
    """Unknown routes must return 404."""
    resp = await client.get("/does-not-exist")
    assert resp.status_code == 404

@pytest.mark.asyncio
async def test_request_body_too_large(client):
    """Requests over 10 MB must be rejected with 413."""
    large_content = "x" * (10 * 1024 * 1024 + 1)
    resp = await client.post(
        "/v1/messages",
        json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": large_content}], "max_tokens": 100},
        headers={"content-length": str(10 * 1024 * 1024 + 1)},
    )
    assert resp.status_code == 413

@pytest.mark.asyncio
async def test_session_id_too_long_rejected(client):
    """x-session-id longer than 128 chars must return 400."""
    resp = await client.post(
        "/v1/messages",
        json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
        headers={"x-session-id": "a" * 129},
    )
    assert resp.status_code == 400

@pytest.mark.asyncio
async def test_claude_stream(client):
    """Streaming path for Claude backend returns event-stream."""
    from proxy.server import router as proxy_router

    proxy_router._score = lambda msgs: 0.9  # route to Claude

    async def fake_stream(body, api_key):
        yield b"data: {\"type\": \"content_block_delta\"}\n\n"
        yield b"data: {\"type\": \"message_stop\"}\n\n"

    with patch("proxy.server.anthropic_stream", new=fake_stream):
        resp = await client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 100, "stream": True},
            headers={"x-session-id": "stream-claude-test"},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

@pytest.mark.asyncio
async def test_openai_compat_stream_fallback_to_claude(client):
    """Streaming failure on an OpenAI-compat backend falls back to Claude stream."""
    from proxy.server import router as proxy_router

    proxy_router._score = lambda msgs: 0.1  # route to nvidia/openai-compat

    async def failing_openai_stream(req, base_url, api_key):
        raise Exception("backend down")
        yield  # make it an async generator

    fallback_chunks = [
        b"data: {\"type\": \"content_block_delta\"}\n\n",
        b"data: {\"type\": \"message_stop\"}\n\n",
    ]

    async def fake_claude_stream(body, api_key):
        for c in fallback_chunks:
            yield c

    with patch("proxy.server.openai_stream", new=failing_openai_stream), \
         patch("proxy.server.anthropic_stream", new=fake_claude_stream):
        resp = await client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 100, "stream": True},
            headers={"x-session-id": "stream-fallback-test"},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

@pytest.mark.asyncio
async def test_claude_non_stream_502_on_error(client):
    """Claude backend failure returns 502, not a fallback."""
    from proxy.server import router as proxy_router

    proxy_router._score = lambda msgs: 0.9  # route to Claude

    with patch("proxy.server.anthropic_send", new=AsyncMock(side_effect=Exception("upstream error"))):
        resp = await client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
            headers={"x-session-id": "claude-error-test"},
        )
    assert resp.status_code == 502
