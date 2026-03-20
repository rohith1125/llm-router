import pytest

def test_config_loads_required_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia-key")
    from proxy.config import Settings
    s = Settings()
    assert s.anthropic_api_key == "test-anthropic-key"
    assert s.nvidia_api_key == "test-nvidia-key"
    assert s.router_threshold == 0.5

def test_config_custom_threshold(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    monkeypatch.setenv("ROUTER_THRESHOLD", "0.7")
    from proxy.config import Settings
    s = Settings()
    assert s.router_threshold == 0.7
