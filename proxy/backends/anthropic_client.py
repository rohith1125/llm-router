import httpx
from typing import AsyncIterator
from proxy.config import settings

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

async def send(request: dict, api_key: str) -> dict:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    async with httpx.AsyncClient(timeout=settings.anthropic_timeout_seconds) as client:
        resp = await client.post(ANTHROPIC_API_URL, json=request, headers=headers)
        resp.raise_for_status()
        return resp.json()

async def stream(request: dict, api_key: str) -> AsyncIterator[bytes]:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    async with httpx.AsyncClient(timeout=settings.anthropic_timeout_seconds) as client:
        async with client.stream("POST", ANTHROPIC_API_URL, json={**request, "stream": True}, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk
