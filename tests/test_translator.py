from proxy.translator import to_openai_request, to_anthropic_response, STOP_REASON_MAP

def test_simple_text_message_to_openai():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 1024,
    }
    result = to_openai_request(anthropic_req, model_id="meta/llama-3.3-70b-instruct")
    assert result["model"] == "meta/llama-3.3-70b-instruct"
    assert result["messages"][0]["role"] == "user"
    assert result["messages"][0]["content"] == "Hello"
    assert result["max_tokens"] == 1024

def test_content_block_list_to_openai():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi there"}]}],
        "max_tokens": 100,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    assert result["messages"][0]["content"] == "Hi there"

def test_system_prompt_to_openai():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "system": "You are a helpful assistant.",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][0]["content"] == "You are a helpful assistant."
    assert result["messages"][1]["role"] == "user"

def test_openai_response_to_anthropic():
    openai_resp = {
        "id": "chatcmpl-abc",
        "choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    result = to_anthropic_response(openai_resp)
    assert result["type"] == "message"
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "Hello!"
    assert result["stop_reason"] == "end_turn"

def test_stop_reason_tool_calls_mapping():
    openai_resp = {
        "id": "chatcmpl-abc",
        "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": []}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    result = to_anthropic_response(openai_resp)
    assert result["stop_reason"] == "tool_use"

def test_stop_reason_map_completeness():
    for oai_reason in ["stop", "tool_calls", "length", "content_filter", "function_call"]:
        assert oai_reason in STOP_REASON_MAP

def test_stop_reason_function_call_mapping():
    openai_resp = {
        "id": "chatcmpl-abc",
        "choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "function_call"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }
    result = to_anthropic_response(openai_resp)
    assert result["stop_reason"] == "tool_use"

def test_tool_result_content_block_to_openai():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "42"}
            ]},
        ],
        "max_tokens": 100,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    content = result["messages"][0]["content"]
    assert "tool_result" in content
    assert "toolu_01" in content
    assert "42" in content

def test_tool_result_with_nested_content_blocks():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_02",
                 "content": [{"type": "text", "text": "result text"}]},
            ]},
        ],
        "max_tokens": 100,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    content = result["messages"][0]["content"]
    assert "result text" in content

def test_temperature_zero_is_passed_through():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        "temperature": 0.0,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    assert "temperature" in result
    assert result["temperature"] == 0.0

from proxy.translator import openai_sse_to_anthropic_sse

def test_openai_sse_chunk_to_anthropic():
    oai_chunk = 'data: {"id":"x","choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
    result = openai_sse_to_anthropic_sse(oai_chunk.encode())
    assert b"content_block_delta" in result
    assert b"Hello" in result

def test_openai_sse_done_to_anthropic():
    result = openai_sse_to_anthropic_sse(b"data: [DONE]\n\n")
    assert b"message_stop" in result

def test_multi_turn_with_system_to_openai():
    anthropic_req = {
        "model": "claude-sonnet-4-6",
        "system": "Be concise.",
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ],
        "max_tokens": 100,
    }
    result = to_openai_request(anthropic_req, model_id="llama")
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][1]["content"] == "Q1"
    assert result["messages"][2]["content"] == "A1"
    assert result["messages"][3]["content"] == "Q2"
    assert len(result["messages"]) == 4
