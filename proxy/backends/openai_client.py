import httpx
from typing import AsyncIterator
from proxy.config import settings

async def send(request: dict, base_url: str, api_key: str) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    async with httpx.AsyncClient(timeout=settings.nvidia_timeout_seconds) as client:
        resp = await client.post(url, json=request, headers=headers)
        resp.raise_for_status()
        return resp.json()

async def stream(request: dict, base_url: str, api_key: str) -> AsyncIterator[bytes]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    async with httpx.AsyncClient(timeout=settings.nvidia_timeout_seconds) as client:
        async with client.stream("POST", url, json={**request, "stream": True}, headers=headers) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk
