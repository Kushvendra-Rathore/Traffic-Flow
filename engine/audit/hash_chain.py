"""Append-only SHA-256 hash-chained audit ledger (Stage 5-Lite).

Formula:

    H_0 = "0" * 64
    H_k = SHA256(H_{k-1} || canonical_json(entry_k))

Any modification to any historical entry breaks every subsequent hash and is
caught immediately by ``verify_chain()``.
"""

from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from typing import Any

GENESIS_HASH: str = "0" * 64


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


def compute_entry_hash(prev_hash: str, body: dict[str, Any]) -> str:
    material = f"{prev_hash}{_canonical_json(body)}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


class AuditHashChain:
    """In-memory tamper-evident SHA-256 hash chain (synced with SQLite in API)."""

    def __init__(self, initial_entries: list[dict[str, Any]] | None = None) -> None:
        self._entries: list[dict[str, Any]] = list(initial_entries) if initial_entries else []

    @property
    def entries(self) -> list[dict[str, Any]]:
        return deepcopy(self._entries)

    def append(self, event_type: str, payload: dict[str, Any], *, ts: float | None = None) -> dict[str, Any]:
        prev_hash = self._entries[-1]["entry_hash"] if self._entries else GENESIS_HASH
        seq = len(self._entries)
        timestamp = round(time.time() if ts is None else ts, 3)
        body = {
            "seq": seq,
            "event_type": str(event_type),
            "payload": payload,
            "ts": timestamp,
        }
        entry_hash = compute_entry_hash(prev_hash, body)
        record = {
            **body,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }
        self._entries.append(record)
        return deepcopy(record)

    def verify_chain(self) -> dict[str, object]:
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(self._entries):
            if entry.get("prev_hash") != expected_prev:
                return {
                    "valid": False,
                    "checked": idx + 1,
                    "broken_index": idx,
                    "reason": "PREV_HASH_MISMATCH",
                }
            body = {
                "seq": entry.get("seq"),
                "event_type": entry.get("event_type"),
                "payload": entry.get("payload"),
                "ts": entry.get("ts"),
            }
            recomputed = compute_entry_hash(expected_prev, body)
            if entry.get("entry_hash") != recomputed:
                return {
                    "valid": False,
                    "checked": idx + 1,
                    "broken_index": idx,
                    "reason": "ENTRY_HASH_MISMATCH",
                }
            expected_prev = recomputed
        return {
            "valid": True,
            "checked": len(self._entries),
            "broken_index": None,
            "reason": "OK",
        }

    def get_logs(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        sliced = self._entries[max(0, offset): max(0, offset) + max(1, limit)]
        return deepcopy(sliced)


__all__ = ["AuditHashChain", "GENESIS_HASH", "compute_entry_hash"]
