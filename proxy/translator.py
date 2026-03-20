import json
from typing import Any

STOP_REASON_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "end_turn",
}

def _flatten_content(content: Any) -> str:
    """Convert Anthropic content blocks to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(block["text"])
            elif btype == "tool_result":
                # tool_result blocks carry the result of a tool call back to the model
                tool_use_id = block.get("tool_use_id", "")
                inner = block.get("content", "")
                if isinstance(inner, list):
                    inner = _flatten_content(inner)
                parts.append(f"[tool_result id={tool_use_id}] {inner}")
        return "\n".join(parts)
    return str(content)

def to_openai_request(anthropic_req: dict, model_id: str) -> dict:
    """Translate an Anthropic /v1/messages request to OpenAI chat format."""
    messages = []

    if system := anthropic_req.get("system"):
        messages.append({"role": "system", "content": system})

    for msg in anthropic_req.get("messages", []):
        messages.append({
            "role": msg["role"],
            "content": _flatten_content(msg["content"]),
        })

    oai_req = {
        "model": model_id,
        "messages": messages,
        "max_tokens": anthropic_req.get("max_tokens", 1024),
    }

    if (temp := anthropic_req.get("temperature")) is not None:
        oai_req["temperature"] = temp
    if stream := anthropic_req.get("stream"):
        oai_req["stream"] = stream

    return oai_req

def to_anthropic_response(openai_resp: dict) -> dict:
    """Translate an OpenAI chat completion response to Anthropic message format."""
    choice = openai_resp["choices"][0]
    message = choice["message"]
    finish_reason = choice.get("finish_reason", "stop")
    usage = openai_resp.get("usage", {})

    content = []
    if text := message.get("content"):
        content.append({"type": "text", "text": text})

    return {
        "id": openai_resp.get("id", "msg_proxy"),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": openai_resp.get("model", "unknown"),
        "stop_reason": STOP_REASON_MAP.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }

def openai_sse_to_anthropic_sse(chunk: bytes) -> bytes:
    """Best-effort translation of OpenAI SSE chunk to Anthropic SSE format."""
    try:
        text = chunk.decode("utf-8").strip()
        if not text.startswith("data:"):
            return chunk
        payload = text[5:].strip()
        if payload == "[DONE]":
            return b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
        data = json.loads(payload)
        delta = data.get("choices", [{}])[0].get("delta", {})
        content = delta.get("content", "")
        if content:
            out = {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": content}}
            return f"event: content_block_delta\ndata: {json.dumps(out)}\n\n".encode()
        return b""
    except Exception:
        return chunk
