import pytest
from proxy.logger import RoutingLogger, hash_prompt


@pytest.mark.asyncio
async def test_log_before_init_does_not_raise():
    """RoutingLogger.log() called before init() should silently skip, not raise."""
    logger = RoutingLogger(db_path=":memory:")
    # Must not raise even though init() was never called
    await logger.log("sess1", "claude", 0.9, False, 120.0, "abc123")


@pytest.mark.asyncio
async def test_log_after_init_succeeds(tmp_path):
    db_path = str(tmp_path / "test_log.db")
    logger = RoutingLogger(db_path=db_path)
    await logger.init()
    # Should not raise
    await logger.log("sess1", "claude", 0.9, False, 120.0, "abc123")


def test_hash_prompt_returns_16_chars():
    h = hash_prompt("hello world")
    assert len(h) == 16


def test_hash_prompt_deterministic():
    assert hash_prompt("foo") == hash_prompt("foo")


def test_hash_prompt_differs_for_different_inputs():
    assert hash_prompt("foo") != hash_prompt("bar")
