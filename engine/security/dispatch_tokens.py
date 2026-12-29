"""Simulated hospital / 108 one-time HMAC-SHA256 dispatch tokens (Stage 5-Lite).

Note: In this single-laptop hackathon prototype, the API both issues and
verifies tokens — label it clearly as a *simulated hospital dispatch token*.
Features:
  - HMAC-SHA256 signature verified with constant-time ``hmac.compare_digest``
  - 300 s TTL expiration (``TOKEN_TTL_SEC``)
  - Single-use nonce registry to reject replay attacks
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from engine.config import TOKEN_TTL_SEC


@dataclass(frozen=True)
class TokenVerification:
    valid: bool
    reason: str
    payload: dict[str, object] | None = None


class DispatchTokenManager:
    """Issues and verifies replay-protected one-time HMAC-SHA256 dispatch tokens."""

    def __init__(self, secret_key: str | None = None, ttl_sec: int = TOKEN_TTL_SEC) -> None:
        raw_secret = secret_key or os.getenv("PRAVAH_HMAC_SECRET") or secrets.token_hex(32)
        self._secret = raw_secret.encode("utf-8")
        self.ttl_sec = int(ttl_sec)
        self._consumed_nonces: set[str] = set()

    def _sign(self, payload_b64: str) -> str:
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        return base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")

    def issue(
        self,
        ambulance_id: str,
        severity: str = "CODE_1",
        hospital_id: str = "DYP_HOSP_ER",
        *,
        now: float | None = None,
    ) -> dict[str, object]:
        issued_at = int(time.time() if now is None else now)
        expires_at = issued_at + self.ttl_sec
        nonce = secrets.token_hex(12)
        payload = {
            "amb": ambulance_id,
            "sev": severity,
            "hosp": hospital_id,
            "iat": issued_at,
            "exp": expires_at,
            "nonce": nonce,
            "sim": True,
        }
        canonical = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(canonical).rstrip(b"=").decode("ascii")
        signature = self._sign(payload_b64)
        token = f"{payload_b64}.{signature}"
        return {
            "token": token,
            "ambulance_id": ambulance_id,
            "severity": severity,
            "hospital_id": hospital_id,
            "issued_at": issued_at,
            "expires_at": expires_at,
            "nonce": nonce,
        }

    def verify_and_consume(self, token: str, *, now: float | None = None) -> TokenVerification:
        if not token or "." not in token:
            return TokenVerification(False, "MALFORMED_TOKEN")
        parts = token.split(".")
        if len(parts) != 2:
            return TokenVerification(False, "MALFORMED_TOKEN")
        payload_b64, given_sig = parts
        expected_sig = self._sign(payload_b64)
        if not hmac.compare_digest(given_sig, expected_sig):
            return TokenVerification(False, "INVALID_SIGNATURE")

        try:
            padded = payload_b64 + "=" * (-len(payload_b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        except Exception:
            return TokenVerification(False, "CORRUPT_PAYLOAD")

        current = time.time() if now is None else now
        if int(payload.get("exp", 0)) < int(current):
            return TokenVerification(False, "TOKEN_EXPIRED", payload)

        nonce = str(payload.get("nonce", ""))
        if not nonce or nonce in self._consumed_nonces:
            return TokenVerification(False, "TOKEN_REPLAYED", payload)

        self._consumed_nonces.add(nonce)
        return TokenVerification(True, "VERIFIED", payload)


__all__ = ["DispatchTokenManager", "TokenVerification"]
