"""Zero-config local SQLite persistence for Pravah (Stage 6-Lite).

Stores:
  - ``runs``: simulation run metadata & final KPIs
  - ``audit_logs``: append-only SHA-256 hash-chained audit entries

No Docker, no PostgreSQL, no Redis required.
"""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from engine.config import DATA_DIR

DEFAULT_DB_PATH: Path = DATA_DIR / "pravah.db"


class SqliteStore:
    """Thread-safe local SQLite store for benchmark runs and audit trail."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    scenario TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    started_at REAL NOT NULL,
                    stopped_at REAL,
                    duration_sec REAL,
                    fault_config_json TEXT NOT NULL,
                    metrics_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    seq INTEGER PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    ts REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run_start(
        self,
        run_id: str,
        mode: str,
        scenario: str,
        seed: int,
        fault_config: dict[str, Any],
    ) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, mode, scenario, seed, started_at, stopped_at, duration_sec, fault_config_json, metrics_json
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL)
                """,
                (run_id, mode, scenario, int(seed), time.time(), json.dumps(fault_config)),
            )
            conn.commit()

    def save_run_stop(
        self,
        run_id: str,
        duration_sec: float,
        metrics: dict[str, Any],
    ) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE runs
                SET stopped_at = ?, duration_sec = ?, metrics_json = ?
                WHERE run_id = ?
                """,
                (time.time(), float(duration_sec), json.dumps(metrics), run_id),
            )
            conn.commit()

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "run_id": row["run_id"],
                    "mode": row["mode"],
                    "scenario": row["scenario"],
                    "seed": row["seed"],
                    "started_at": row["started_at"],
                    "stopped_at": row["stopped_at"],
                    "duration_sec": row["duration_sec"],
                    "fault_config": json.loads(row["fault_config_json"]),
                    "metrics": json.loads(row["metrics_json"]) if row["metrics_json"] else None,
                }
            )
        return results

    def append_audit(self, entry: dict[str, Any]) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_logs (seq, event_type, payload_json, ts, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(entry["seq"]),
                    str(entry["event_type"]),
                    json.dumps(entry["payload"]),
                    float(entry["ts"]),
                    str(entry["prev_hash"]),
                    str(entry["entry_hash"]),
                ),
            )
            conn.commit()

    def load_audit_entries(self) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM audit_logs ORDER BY seq ASC").fetchall()
        return [
            {
                "seq": row["seq"],
                "event_type": row["event_type"],
                "payload": json.loads(row["payload_json"]),
                "ts": row["ts"],
                "prev_hash": row["prev_hash"],
                "entry_hash": row["entry_hash"],
            }
            for row in rows
        ]


__all__ = ["DEFAULT_DB_PATH", "SqliteStore"]
