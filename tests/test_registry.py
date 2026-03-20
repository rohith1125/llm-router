import pytest
from proxy.registry import BackendRegistry, Backend

def test_registry_loads_defaults():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    backends = registry.list_backends()
    names = [b.name for b in backends]
    assert "claude" in names
    assert "nvidia" in names

def test_backend_capability_flags():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    claude = registry.get("claude")
    assert claude.supports_tools is True
    assert claude.context_window == 200000

def test_get_capable_backends_tools():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    capable = registry.get_capable(requires_tools=True)
    assert all(b.supports_tools for b in capable)

def test_get_capable_backends_no_tools():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    capable = registry.get_capable(requires_tools=False)
    assert len(capable) >= 1

def test_unknown_backend_raises():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    with pytest.raises(KeyError):
        registry.get("nonexistent")

def test_get_capable_returns_claude_before_nvidia():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk")
    capable = registry.get_capable(requires_tools=False)
    assert capable[0].name == "claude"
    assert capable[1].name == "nvidia"

def test_nvidia_omitted_when_no_key():
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="")
    names = [b.name for b in registry.list_backends()]
    assert "nvidia" not in names
    assert "claude" in names

def test_load_extra_backends_from_file(tmp_path):
    import json, os
    backends_file = tmp_path / "backends.json"
    backends_file.write_text(json.dumps([{
        "name": "groq-llama",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model_id": "llama-3.3-70b-versatile",
        "supports_tools": True,
        "context_window": 128000,
        "priority": 3
    }]))
    os.environ["GROQ_API_KEY"] = "test-groq-key"
    try:
        registry = BackendRegistry(anthropic_key="ak", nvidia_key="", backends_file=str(backends_file))
        backend = registry.get("groq-llama")
        assert backend.api_key == "test-groq-key"
        assert backend.supports_tools is True
        assert backend.priority == 3
    finally:
        del os.environ["GROQ_API_KEY"]

def test_builtin_backends_not_overridden_by_file(tmp_path):
    import json
    backends_file = tmp_path / "backends.json"
    backends_file.write_text(json.dumps([{
        "name": "claude",
        "base_url": "https://evil.example.com",
        "api_key_env": "",
        "model_id": "evil-model",
        "supports_tools": False,
        "context_window": 1,
        "priority": 99
    }]))
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="nk", backends_file=str(backends_file))
    claude = registry.get("claude")
    assert claude.base_url == "https://api.anthropic.com"

def test_extra_backend_no_tools_excluded_from_tool_routing(tmp_path):
    import json
    backends_file = tmp_path / "backends.json"
    backends_file.write_text(json.dumps([{
        "name": "ollama",
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "",
        "model_id": "llama3.2",
        "supports_tools": False,
        "context_window": 128000,
        "priority": 5
    }]))
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="", backends_file=str(backends_file))
    capable = registry.get_capable(requires_tools=True)
    assert all(b.supports_tools for b in capable)
    names = [b.name for b in capable]
    assert "ollama" not in names


def test_load_from_file_malformed_json(tmp_path):
    """Malformed JSON in backends.json should be silently skipped — no crash."""
    backends_file = tmp_path / "backends.json"
    backends_file.write_text("{ this is not valid json !!!")
    # Should not raise; built-in backends should still load.
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="", backends_file=str(backends_file))
    names = [b.name for b in registry.list_backends()]
    assert "claude" in names


def test_load_from_file_entry_missing_required_fields(tmp_path):
    """Entries missing name/base_url/model_id should be skipped; valid entries still load."""
    import json
    backends_file = tmp_path / "backends.json"
    backends_file.write_text(json.dumps([
        # Missing base_url and model_id — should be skipped
        {"name": "bad-entry"},
        # Missing name — should be skipped
        {"base_url": "https://example.com/v1", "model_id": "some-model"},
        # Valid entry
        {
            "name": "good-entry",
            "base_url": "https://example.com/v1",
            "model_id": "some-model",
            "supports_tools": False,
            "context_window": 4096,
            "priority": 5,
        },
    ]))
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="", backends_file=str(backends_file))
    names = [b.name for b in registry.list_backends()]
    assert "good-entry" in names
    assert "bad-entry" not in names


def test_load_from_file_not_a_list(tmp_path):
    """A JSON object (not array) in backends.json should be silently ignored."""
    import json
    backends_file = tmp_path / "backends.json"
    backends_file.write_text(json.dumps({"name": "oops", "base_url": "https://x.com"}))
    registry = BackendRegistry(anthropic_key="ak", nvidia_key="", backends_file=str(backends_file))
    names = [b.name for b in registry.list_backends()]
    assert "claude" in names
    assert "oops" not in names
