#!/usr/bin/env python3
"""View routing decisions from the proxy log database."""
import sqlite3
import sys
from datetime import datetime

DB_PATH = "proxy_context.db"

def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT created_at, session_id, backend_chosen, score, fallback_triggered, latency_ms, prompt_hash "
            "FROM routing_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        if not rows:
            print("No routing logs yet. Start the proxy and send some requests.")
            return
        print(f"{'Time':<20} {'Session':<12} {'Backend':<8} {'Score':<6} {'Fallback':<9} {'Latency':<10} {'Hash'}")
        print("-" * 85)
        for ts, sid, backend, score, fallback, latency, phash in rows:
            t = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{t:<20} {sid[:10]:<12} {backend:<8} {score:<6.2f} {'YES' if fallback else 'no':<9} {latency:<10.1f} {phash or ''}")
        conn.close()
    except sqlite3.OperationalError:
        print(f"No database found at {DB_PATH}. Start the proxy first.")

if __name__ == "__main__":
    main()
