import json
import logging
import time
import aiosqlite
from typing import Optional

logger = logging.getLogger(__name__)

class ContextStore:
    def __init__(self, db_path: str = "proxy_context.db", ttl_hours: int = 24):
        self.db_path = db_path
        self.ttl_seconds = ttl_hours * 3600
        self._db: Optional[aiosqlite.Connection] = None

    async def init(self):
        try:
            self._db = await aiosqlite.connect(self.db_path)
        except Exception as exc:
            logger.error("ContextStore failed to open database at %r: %s", self.db_path, exc)
            raise RuntimeError(f"ContextStore failed to open database at {self.db_path!r}: {exc}") from exc
        try:
            await self._db.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)
            await self._db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    active_tool_backend TEXT,
                    updated_at REAL NOT NULL
                )
            """)
            await self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_time ON messages(session_id, created_at)"
            )
            await self._db.commit()
        except Exception as exc:
            logger.error("ContextStore failed to initialize schema: %s", exc)
            raise RuntimeError(f"ContextStore failed to initialize schema: {exc}") from exc
        await self._prune_expired()

    async def _prune_expired(self):
        """Delete rows older than ttl_seconds to prevent unbounded DB growth."""
        cutoff = time.time() - self.ttl_seconds
        db = self._conn()
        await db.execute("DELETE FROM messages WHERE created_at <= ?", (cutoff,))
        await db.commit()

    def _conn(self):
        if self._db is None:
            raise RuntimeError("ContextStore not initialized. Call await store.init() first.")
        return self._db

    async def append(self, session_id: str, message: dict, backend: str):
        db = self._conn()
        await db.execute(
            "INSERT INTO messages (session_id, role, content, backend, created_at) VALUES (?,?,?,?,?)",
            (session_id, message["role"], json.dumps(message["content"]), backend, time.time())
        )
        await db.execute(
            "INSERT INTO sessions (session_id, updated_at) VALUES (?,?) "
            "ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at",
            (session_id, time.time())
        )
        await db.commit()

    async def get_history(self, session_id: str) -> list:
        cutoff = time.time() - self.ttl_seconds
        db = self._conn()
        async with db.execute(
            "SELECT role, content FROM messages WHERE session_id=? AND created_at>? ORDER BY id ASC",
            (session_id, cutoff)
        ) as cursor:
            rows = await cursor.fetchall()
        return [{"role": r[0], "content": json.loads(r[1])} for r in rows]

    async def set_active_tool_backend(self, session_id: str, backend: str):
        db = self._conn()
        await db.execute(
            "INSERT OR REPLACE INTO sessions (session_id, active_tool_backend, updated_at) VALUES (?,?,?)",
            (session_id, backend, time.time())
        )
        await db.commit()

    async def get_active_tool_backend(self, session_id: str) -> Optional[str]:
        db = self._conn()
        async with db.execute(
            "SELECT active_tool_backend FROM sessions WHERE session_id=?",
            (session_id,)
        ) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else None

    async def clear_active_tool_backend(self, session_id: str):
        db = self._conn()
        await db.execute(
            "UPDATE sessions SET active_tool_backend=NULL WHERE session_id=?",
            (session_id,)
        )
        await db.commit()

    async def is_healthy(self) -> bool:
        try:
            db = self._conn()
            async with db.execute("SELECT 1") as cursor:
                await cursor.fetchone()
            return True
        except Exception:
            return False

    async def close(self):
        if self._db is not None:
            await self._db.close()
            self._db = None
