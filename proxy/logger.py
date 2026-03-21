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

    async def get_stats(self, since_hours=None) -> dict:
        time_filter = ""
        params = []
        if since_hours is not None:
            cutoff = time.time() - since_hours * 3600
            time_filter = "WHERE created_at >= ?"
            params.append(cutoff)

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            # Total requests and overall avg_score
            row = await db.execute_fetchall(
                f"SELECT COUNT(*) as total, AVG(score) as avg_score, SUM(fallback_triggered) as fallback_count FROM routing_log {time_filter}",
                params,
            )
            total = row[0]["total"] or 0
            avg_score = row[0]["avg_score"]
            fallback_count = int(row[0]["fallback_count"] or 0)

            # Per-backend counts and avg latency
            rows = await db.execute_fetchall(
                f"SELECT backend_chosen, COUNT(*) as cnt, AVG(latency_ms) as avg_lat FROM routing_log {time_filter} GROUP BY backend_chosen",
                params,
            )

        by_backend = {}
        avg_latency_ms = {}
        for r in rows:
            by_backend[r["backend_chosen"]] = r["cnt"]
            avg_latency_ms[r["backend_chosen"]] = round(r["avg_lat"], 3) if r["avg_lat"] is not None else None

        return {
            "total_requests": total,
            "by_backend": by_backend,
            "fallback_count": fallback_count,
            "avg_latency_ms": avg_latency_ms,
            "avg_score": round(avg_score, 6) if avg_score is not None else None,
            "period": f"last_{since_hours}_hours" if since_hours is not None else "all_time",
        }

    async def get_logs(self, limit: int = 20, offset: int = 0, backend: str = None) -> dict:
        limit = min(limit, 100)
        conditions = []
        params = []
        if backend is not None:
            conditions.append("backend_chosen = ?")
            params.append(backend)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            count_row = await db.execute_fetchall(
                f"SELECT COUNT(*) as cnt FROM routing_log {where}", params
            )
            total = count_row[0]["cnt"]

            rows = await db.execute_fetchall(
                f"SELECT id, session_id, backend_chosen, score, fallback_triggered, latency_ms, created_at FROM routing_log {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [limit, offset],
            )

        entries = [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "backend_chosen": r["backend_chosen"],
                "score": r["score"],
                "fallback_triggered": bool(r["fallback_triggered"]),
                "latency_ms": r["latency_ms"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return {"entries": entries, "total": total}


def hash_prompt(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
