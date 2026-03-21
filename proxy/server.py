import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, List, Optional
from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import os

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_SESSION_ID_LEN = 128

from proxy.config import settings
from proxy.registry import BackendRegistry
from proxy.router import Router
from proxy.context import ContextStore
from proxy.logger import RoutingLogger, hash_prompt
from proxy.translator import to_openai_request, to_anthropic_response, openai_sse_to_anthropic_sse
from proxy.backends.anthropic_client import send as anthropic_send, stream as anthropic_stream
from proxy.backends.openai_client import send as openai_send, stream as openai_stream


def _msg_chars(msgs):
    total = 0
    for m in msgs:
        c = m.get("content", "")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            total += sum(len(b.get("text", "")) for b in c if isinstance(b, dict))
    return total


registry = BackendRegistry(
    anthropic_key=settings.anthropic_api_key,
    nvidia_key=settings.nvidia_api_key,
)
router = Router(registry=registry, threshold=settings.router_threshold)
store = ContextStore(ttl_hours=settings.session_ttl_hours)
routing_logger = RoutingLogger()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LLM Router Proxy starting on port %d", settings.proxy_port)
    logger.info("Router threshold: %.2f", settings.router_threshold)
    logger.info("Registered backends: %s", [b.name for b in registry.list_backends()])
    await store.init()
    await routing_logger.init()
    yield
    await store.close()

app = FastAPI(lifespan=lifespan)

from starlette.exceptions import HTTPException as StarletteHTTPException

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

@app.get("/health")
async def health():
    db_ok = await store.is_healthy()
    return {"status": "ok" if db_ok else "degraded", "db": db_ok}

@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dashboard", "index.html")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Dashboard not built yet")
    return FileResponse(path, media_type="text/html")

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "LLM Router Proxy", "dashboard": "http://localhost:9099/dashboard", "docs": "http://localhost:9099/docs"}

@app.get("/threshold")
async def get_threshold():
    return {"threshold": router.threshold}

@app.post("/threshold")
async def set_threshold(request: Request):
    body = await request.json()
    value = body.get("threshold")
    if value is None or not isinstance(value, (int, float)):
        raise HTTPException(status_code=400, detail="'threshold' must be a number")
    if not (0.0 <= value <= 1.0):
        raise HTTPException(status_code=400, detail="'threshold' must be between 0.0 and 1.0")
    router.threshold = float(value)
    return {"threshold": router.threshold}

@app.post("/v1/messages")
async def messages(request: Request):
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_REQUEST_BYTES:
        raise HTTPException(status_code=413, detail="Request body too large")

    body = await request.json()
    raw_session_id = request.headers.get("x-session-id", str(uuid.uuid4()))
    if len(raw_session_id) > MAX_SESSION_ID_LEN:
        raise HTTPException(status_code=400, detail="x-session-id header too long")
    session_id = raw_session_id
    is_stream = body.get("stream", False)

    # Extract auth headers to forward to Anthropic if no API key configured
    forwarded_auth = {}
    for header in ("authorization", "x-api-key", "anthropic-version", "anthropic-beta"):
        val = request.headers.get(header)
        if val:
            forwarded_auth[header] = val

    # Get existing context and inject into request
    history = await store.get_history(session_id)
    if history:
        combined = history + body.get("messages", [])
        # Truncate oldest non-system turns if over backend context window
        active_tool_backend_name = await store.get_active_tool_backend(session_id)
        limit_backend = registry.get(active_tool_backend_name) if active_tool_backend_name else None
        ctx_window = limit_backend.context_window if limit_backend else 128000

        while len(combined) > 2 and _msg_chars(combined) > ctx_window * 4:
            combined.pop(0)
        body["messages"] = combined

    # x-force-backend: <name> header forces a specific backend, bypassing the router
    force_backend_name = request.headers.get("x-force-backend")

    # Route
    active_tool_backend = await store.get_active_tool_backend(session_id)
    t0 = time.time()
    messages_for_routing = body.get("messages", [])
    prompt_hash = hash_prompt(str(body.get("messages", [])))

    if force_backend_name and force_backend_name in {b.name for b in registry.list_backends()}:
        backend = registry.get(force_backend_name)
        score = -1.0
        logger.info("Force-backend override: routing to '%s' via x-force-backend header", force_backend_name)
    else:
        score = router._score(messages_for_routing)
        backend = router.route(messages=messages_for_routing, active_tool_backend=active_tool_backend)

    try:
        if backend.base_url == "https://api.anthropic.com":
            if is_stream:
                async def gen():
                    try:
                        async for chunk in anthropic_stream(body, backend.api_key, forwarded_auth=forwarded_auth):
                            yield chunk
                    except Exception:
                        yield b"data: {\"type\": \"error\", \"error\": {\"message\": \"stream error\"}}\n\n"
                return StreamingResponse(gen(), media_type="text/event-stream")
            else:
                response = await anthropic_send(body, backend.api_key, forwarded_auth=forwarded_auth)
        else:
            oai_req = to_openai_request(body, model_id=backend.model_id)
            if is_stream:
                async def gen():
                    try:
                        async for chunk in openai_stream(oai_req, backend.base_url, backend.api_key):
                            translated = openai_sse_to_anthropic_sse(chunk)
                            if translated:
                                yield translated
                    except Exception:
                        # Fallback to Claude on OpenAI-compat backend stream failure
                        try:
                            async for fallback_chunk in anthropic_stream(body, registry.get("claude").api_key, forwarded_auth=forwarded_auth):
                                yield fallback_chunk
                        except Exception:
                            yield b"data: {\"type\": \"error\", \"error\": {\"message\": \"stream error\"}}\n\n"
                return StreamingResponse(gen(), media_type="text/event-stream")
            else:
                oai_resp = await openai_send(oai_req, backend.base_url, backend.api_key)
                response = to_anthropic_response(oai_resp)

    except Exception as e:
        if backend.base_url != "https://api.anthropic.com":
            logger.warning("Backend '%s' failed, falling back to Claude: %s", backend.name, e)
            # Fallback to Claude
            await routing_logger.log(session_id, backend.name, score, fallback=True,
                             latency_ms=(time.time()-t0)*1000, prompt_hash=prompt_hash)
            response = await anthropic_send(body, registry.get("claude").api_key, forwarded_auth=forwarded_auth)
            backend = registry.get("claude")
            # Persist turns for fallback path
            last_user = next((m for m in reversed(body.get("messages", [])) if m["role"] == "user"), None)
            if last_user:
                await store.append(session_id, last_user, backend=backend.name)
            assistant_msg = {"role": "assistant", "content": response.get("content", [])}
            await store.append(session_id, assistant_msg, backend=backend.name)
            if response.get("stop_reason") == "tool_use":
                await store.set_active_tool_backend(session_id, backend.name)
            else:
                await store.clear_active_tool_backend(session_id)
            return JSONResponse(response)
        else:
            logger.error("Backend error for session %s: %s", session_id, e)
            raise HTTPException(status_code=502, detail="Upstream backend error")

    # Persist turns
    last_user = next((m for m in reversed(body.get("messages", [])) if m["role"] == "user"), None)
    if last_user:
        await store.append(session_id, last_user, backend=backend.name)

    assistant_msg = {"role": "assistant", "content": response.get("content", [])}
    await store.append(session_id, assistant_msg, backend=backend.name)

    # Track tool chain state
    if response.get("stop_reason") == "tool_use":
        await store.set_active_tool_backend(session_id, backend.name)
    else:
        await store.clear_active_tool_backend(session_id)

    await routing_logger.log(session_id, backend.name, score, fallback=False,
                     latency_ms=(time.time()-t0)*1000, prompt_hash=prompt_hash)

    return JSONResponse(response)


@app.get("/stats")
async def get_stats(since_hours: Optional[float] = Query(default=None)):
    return await routing_logger.get_stats(since_hours=since_hours)


@app.get("/logs")
async def get_logs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    backend: Optional[str] = Query(default=None),
):
    return await routing_logger.get_logs(limit=limit, offset=offset, backend=backend)


@app.get("/backends")
async def list_backends():
    backends = registry.list_backends()
    return {
        "backends": [
            {
                "name": b.name,
                "model_id": b.model_id,
                "base_url": b.base_url,
                "supports_tools": b.supports_tools,
                "context_window": b.context_window,
                "priority": b.priority,
                "enabled": not registry.is_disabled(b.name),
            }
            for b in backends
        ]
    }


@app.post("/backends/{name}/set-model")
async def set_backend_model(name: str, request: Request):
    body = await request.json()
    model_id = body.get("model_id")
    if not model_id or not isinstance(model_id, str):
        raise HTTPException(status_code=400, detail="'model_id' must be a non-empty string")
    try:
        updated = registry.update_model(name, model_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backend '{name}' not found")
    return {"name": updated.name, "model_id": updated.model_id, "updated": True}


@app.get("/models")
async def list_models():
    catalog = {
        "nvidia": [
            {"model_id": "meta/llama-3.3-70b-instruct", "name": "Llama 3.3 70B", "description": "Best quality NVIDIA model"},
            {"model_id": "meta/llama-3.1-8b-instruct", "name": "Llama 3.1 8B", "description": "Fastest, cheapest"},
            {"model_id": "meta/llama-3.1-70b-instruct", "name": "Llama 3.1 70B", "description": "Large, capable"},
            {"model_id": "mistralai/mistral-7b-instruct-v0.3", "name": "Mistral 7B", "description": "Compact and fast"},
            {"model_id": "microsoft/phi-3-medium-128k-instruct", "name": "Phi-3 Medium", "description": "Strong reasoning"},
        ],
        "groq": [
            {"model_id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B", "description": "Fast and versatile"},
            {"model_id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant", "description": "Ultra fast"},
            {"model_id": "mixtral-8x7b-32768", "name": "Mixtral 8x7B", "description": "Great for coding"},
            {"model_id": "gemma2-9b-it", "name": "Gemma 2 9B", "description": "Google's efficient model"},
        ],
        "together": [
            {"model_id": "mistralai/Mixtral-8x7B-Instruct-v0.1", "name": "Mixtral 8x7B", "description": "Strong open model"},
            {"model_id": "meta-llama/Llama-3-70b-chat-hf", "name": "Llama 3 70B", "description": "Meta's flagship open model"},
            {"model_id": "Qwen/Qwen2-72B-Instruct", "name": "Qwen 2 72B", "description": "Alibaba's large model"},
        ],
        "openai": [
            {"model_id": "gpt-4o-mini", "name": "GPT-4o Mini", "description": "Cheap and capable"},
            {"model_id": "gpt-4o", "name": "GPT-4o", "description": "OpenAI's best"},
            {"model_id": "gpt-3.5-turbo", "name": "GPT-3.5 Turbo", "description": "Fast and cheap"},
        ],
        "ollama": [
            {"model_id": "llama3.2", "name": "Llama 3.2", "description": "Local, free"},
            {"model_id": "mistral", "name": "Mistral 7B", "description": "Local, fast"},
            {"model_id": "codellama", "name": "Code Llama", "description": "Local, great for code"},
            {"model_id": "phi3", "name": "Phi-3", "description": "Local, small and fast"},
        ],
    }
    active_backends = [b.name for b in registry.list_backends()]
    return {"catalog": catalog, "active_backends": active_backends}


@app.post("/backends/{name}/disable")
async def disable_backend(name: str):
    if name == "claude":
        raise HTTPException(status_code=400, detail="Cannot disable the claude backend")
    try:
        registry.disable(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backend '{name}' not found")
    return {"name": name, "enabled": False}


@app.post("/backends/{name}/enable")
async def enable_backend(name: str):
    try:
        registry.enable(name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backend '{name}' not found")
    return {"name": name, "enabled": True}
