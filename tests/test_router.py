import pytest
from proxy.router import Router
from proxy.registry import BackendRegistry

@pytest.fixture
def registry():
    return BackendRegistry(anthropic_key="ak", nvidia_key="nk")

@pytest.fixture
def router(registry):
    return Router(registry=registry, threshold=0.5)

def test_tool_chain_pinned_to_claude(router):
    """If session has active tool backend, always return that backend."""
    backend = router.route(
        messages=[{"role": "user", "content": "next step"}],
        active_tool_backend="claude",
    )
    assert backend.name == "claude"

def test_message_with_tool_use_goes_to_claude(router):
    """Messages containing tool_use content blocks must go to Claude."""
    messages = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "result"}]},
    ]
    backend = router.route(messages=messages, active_tool_backend=None)
    assert backend.name == "claude"

def test_short_message_below_threshold_goes_to_cheap_backend(router):
    """Simple short message with low classifier score -> cheapest non-Claude backend."""
    router._score = lambda msgs: 0.1
    backend = router.route(
        messages=[{"role": "user", "content": "what is 2+2"}],
        active_tool_backend=None,
    )
    assert backend.name != "claude"


def test_only_claude_registered_falls_back_to_claude():
    """When no cheap backends are registered, low-score prompts still go to Claude."""
    reg = BackendRegistry(anthropic_key="ak", nvidia_key="")
    r = Router(registry=reg, threshold=0.5)
    r._score = lambda msgs: 0.1
    backend = r.route(
        messages=[{"role": "user", "content": "what is 2+2"}],
        active_tool_backend=None,
    )
    assert backend.name == "claude"


def test_multiple_cheap_backends_picks_highest_priority():
    """With 3 cheap backends at different priorities, router picks lowest priority number."""
    from proxy.registry import Backend

    reg = BackendRegistry(anthropic_key="ak", nvidia_key="")
    # Manually inject three cheap backends with priorities 4, 2, 3
    reg._backends["cheap-a"] = Backend(
        name="cheap-a", base_url="http://a", api_key="x",
        model_id="model-a", supports_tools=False, context_window=4096, priority=4,
    )
    reg._backends["cheap-b"] = Backend(
        name="cheap-b", base_url="http://b", api_key="x",
        model_id="model-b", supports_tools=False, context_window=4096, priority=2,
    )
    reg._backends["cheap-c"] = Backend(
        name="cheap-c", base_url="http://c", api_key="x",
        model_id="model-c", supports_tools=False, context_window=4096, priority=3,
    )

    r = Router(registry=reg, threshold=0.5)
    r._score = lambda msgs: 0.1
    backend = r.route(
        messages=[{"role": "user", "content": "hello"}],
        active_tool_backend=None,
    )
    # cheap-b has priority=2 (lowest number = highest priority among non-Claude)
    assert backend.name == "cheap-b"

def test_complex_message_above_threshold_goes_to_claude(router):
    """Complex message with high classifier score -> Claude."""
    router._score = lambda msgs: 0.9
    backend = router.route(
        messages=[{"role": "user", "content": "refactor this entire module"}],
        active_tool_backend=None,
    )
    assert backend.name == "claude"

def test_threshold_boundary(router):
    """Score exactly at threshold goes to Claude (>=)."""
    router._score = lambda msgs: 0.5
    backend = router.route(
        messages=[{"role": "user", "content": "test"}],
        active_tool_backend=None,
    )
    assert backend.name == "claude"

def test_empty_messages_goes_to_claude(router):
    backend = router.route(messages=[], active_tool_backend=None)
    assert backend.name == "claude"
