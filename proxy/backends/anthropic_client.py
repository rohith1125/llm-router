import httpx
from typing import AsyncIterator
from proxy.config import settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

def _build_headers(api_key: str = "", forwarded_auth: dict = None) -> dict:
    headers = {
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    if forwarded_auth:
        # Forward auth headers from Claude Code's own request
        for k, v in forwarded_auth.items():
            if k.lower() != "content-type":  # never override content-type
                headers[k] = v
    if api_key:
        # Explicit key always wins
        headers["x-api-key"] = api_key
    return headers

async def send(request: dict, api_key: str = "", forwarded_auth: dict = None) -> dict:
    headers = _build_headers(api_key, forwarded_auth)
    async with httpx.AsyncClient(timeout=settings.anthropic_timeout_seconds) as client:
        resp = await client.post(ANTHROPIC_API_URL, json=request, headers=headers)
        resp.raise_for_status()
        return resp.json()

async def stream(request: dict, api_key: str = "", forwarded_auth: dict = None) -> AsyncIterator[bytes]:
    headers = _build_headers(api_key, forwarded_auth)
    async with httpx.AsyncClient(timeout=settings.anthropic_timeout_seconds) as client:
        async with client.stream("POST", ANTHROPIC_API_URL, json={**request, "stream": True}, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk
