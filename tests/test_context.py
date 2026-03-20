import pytest
from proxy.context import ContextStore

@pytest.fixture
async def store():
    s = ContextStore(db_path=":memory:", ttl_hours=24)
    await s.init()
    yield s
    await s.close()

@pytest.mark.asyncio
async def test_append_and_retrieve(store):
    await store.append("sess1", {"role": "user", "content": "Hello"}, backend="claude")
    history = await store.get_history("sess1")
    assert len(history) == 1
    assert history[0]["content"] == "Hello"

@pytest.mark.asyncio
async def test_multiple_turns(store):
    await store.append("sess1", {"role": "user", "content": "Q1"}, backend="nvidia")
    await store.append("sess1", {"role": "assistant", "content": "A1"}, backend="nvidia")
    await store.append("sess1", {"role": "user", "content": "Q2"}, backend="claude")
    history = await store.get_history("sess1")
    assert len(history) == 3

@pytest.mark.asyncio
async def test_sessions_isolated(store):
    await store.append("sess1", {"role": "user", "content": "A"}, backend="claude")
    await store.append("sess2", {"role": "user", "content": "B"}, backend="nvidia")
    assert len(await store.get_history("sess1")) == 1
    assert len(await store.get_history("sess2")) == 1

@pytest.mark.asyncio
async def test_active_tool_backend(store):
    await store.set_active_tool_backend("sess1", "claude")
    assert await store.get_active_tool_backend("sess1") == "claude"

@pytest.mark.asyncio
async def test_clear_active_tool_backend(store):
    await store.set_active_tool_backend("sess1", "claude")
    await store.clear_active_tool_backend("sess1")
    assert await store.get_active_tool_backend("sess1") is None

@pytest.mark.asyncio
async def test_ttl_filters_old_messages():
    # Use a store with 0-hour TTL so everything is expired
    s = ContextStore(db_path=":memory:", ttl_hours=0)
    await s.init()
    await s.append("sess1", {"role": "user", "content": "old message"}, backend="claude")
    history = await s.get_history("sess1")
    assert len(history) == 0
    await s.close()

@pytest.mark.asyncio
async def test_init_prunes_expired_rows():
    """Expired rows inserted before init() on a fresh store are pruned at init time."""
    import time
    import aiosqlite

    # Manually insert a row with an old timestamp into a fresh in-memory DB,
    # then open a ContextStore over it and verify init() prunes the stale row.
    # We use a file-based temp DB so we can share it between two connections.
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        # Pre-seed an expired row directly
        async with aiosqlite.connect(db_path) as seed:
            await seed.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            await seed.execute(
                "INSERT INTO messages (session_id, role, content, backend, created_at) VALUES (?,?,?,?,?)",
                ("sess_old", "user", '"stale"', "claude", time.time() - 999999)
            )
            await seed.commit()

        # Now open a ContextStore with a 1-hour TTL; init() should prune the old row
        s = ContextStore(db_path=db_path, ttl_hours=1)
        await s.init()
        history = await s.get_history("sess_old")
        assert len(history) == 0, "init() should have pruned the expired row"
        await s.close()
    finally:
        os.unlink(db_path)
