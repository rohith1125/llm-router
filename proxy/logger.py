import hashlib
import logging
import time
import aiosqlite

_log = logging.getLogger(__name__)

class RoutingLogger:
    def __init__(self, db_path: str = "proxy_context.db"):
        self.db_path = db_path
        self._initialized = False

    async def init(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS routing_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    prompt_hash TEXT,
                    backend_chosen TEXT,
                    score REAL,
                    fallback_triggered INTEGER,
                    latency_ms REAL,
                    created_at REAL
                )
            """)
            await db.commit()
        self._initialized = True

    async def log(self, session_id: str, backend: str, score: float,
                  fallback: bool, latency_ms: float, prompt_hash: str = ""):
        if not self._initialized:
            _log.warning(
                "RoutingLogger.log() called before init(); skipping log entry "
                "(session=%s backend=%s)", session_id, backend
            )
            return
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO routing_log VALUES (NULL,?,?,?,?,?,?,?)",
                (session_id, prompt_hash, backend, score, int(fallback), latency_ms, time.time())
            )
            await db.commit()

def hash_prompt(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
