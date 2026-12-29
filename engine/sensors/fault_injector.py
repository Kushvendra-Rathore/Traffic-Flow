"""Hot-toggleable sensor fault injector middleware for Pravah (Stage 4B).

Plugs directly into Manthan's ``AdaptiveController`` via the ``fault_fn`` hook:

    controller = AdaptiveController(conn, fault_fn=pipeline)

Supports:
  - Deterministic per-detector dropout (0%, 20%, 30%, or custom ratio)
  - Targeted full-junction offline dropout (e.g. ["J2"])
  - Clipped zero-mean Gaussian multiplicative noise (default std ±15%)

Does NOT mutate raw readings in place — returns a fresh ``DetectorSnapshot``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field, replace
from typing import Any

from engine.config import FAULT_NOISE_STD_PCT

# Match Manthan's detector_reader constants without forcing a top-level traci import
try:
    from engine.sensors.detector_reader import (
        ESTIMATED_FALLBACK,
        HEALTHY,
        NOISY_FILTERED,
        DetectorSnapshot,
    )
except ModuleNotFoundError:
    HEALTHY = "HEALTHY"
    NOISY_FILTERED = "NOISY_FILTERED"
    ESTIMATED_FALLBACK = "ESTIMATED_FALLBACK"
    DetectorSnapshot = Any  # type: ignore[misc, assignment]


@dataclass
class FaultConfig:
    """Live-mutable configuration for sensor fault injection."""

    dropout_pct: float = 0.0
    noise_std_pct: float = 0.0
    offline_junctions: set[str] = field(default_factory=set)
    blocked_exit_junc: str | None = None
    seed: int = 2027


class FaultInjector:
    """Deterministic dropout + Gaussian noise middleware between reader and estimator."""

    def __init__(self, config: FaultConfig | None = None) -> None:
        self.config = config or FaultConfig()
        self._dropout_cache_key: tuple[float, int, tuple[str, ...]] | None = None
        self._dropped_ids: set[str] = set()

    def update_config(
        self,
        *,
        dropout_pct: float | None = None,
        noise_std_pct: float | None = None,
        offline_junctions: list[str] | set[str] | None = None,
        blocked_exit_junc: str | None = None,
        clear_blocked_exit: bool = False,
    ) -> FaultConfig:
        if dropout_pct is not None:
            self.config.dropout_pct = min(1.0, max(0.0, float(dropout_pct)))
        if noise_std_pct is not None:
            self.config.noise_std_pct = min(1.0, max(0.0, float(noise_std_pct)))
        if offline_junctions is not None:
            self.config.offline_junctions = set(offline_junctions)
        if clear_blocked_exit:
            self.config.blocked_exit_junc = None
        elif blocked_exit_junc is not None:
            self.config.blocked_exit_junc = blocked_exit_junc or None
        self._dropout_cache_key = None
        return self.config

    def _compute_dropped_ids(self, det_ids: list[str]) -> set[str]:
        pct = self.config.dropout_pct
        key = (pct, self.config.seed, tuple(sorted(det_ids)))
        if key == self._dropout_cache_key:
            return self._dropped_ids
        if pct <= 0.0 or not det_ids:
            dropped: set[str] = set()
        else:
            sorted_ids = sorted(det_ids)
            count = int(round(len(sorted_ids) * pct))
            rng = random.Random(f"pravah-drop-{self.config.seed}-{pct:.4f}")
            dropped = set(rng.sample(sorted_ids, k=min(len(sorted_ids), max(0, count))))
        self._dropout_cache_key = key
        self._dropped_ids = dropped
        return dropped

    def _noisy_value(self, value: float | None, det_id: str, field_name: str, sim_time: float, max_val: float | None = None) -> float | None:
        if value is None or self.config.noise_std_pct <= 0.0:
            return value
        digest = hashlib.sha256(
            f"{self.config.seed}|{det_id}|{field_name}|{int(sim_time)}".encode("utf-8")
        ).digest()
        # Deterministic per-(sensor, field, tick) RNG
        local_seed = int.from_bytes(digest[:8], "big")
        factor = 1.0 + random.Random(local_seed).gauss(0.0, self.config.noise_std_pct)
        noisy = max(0.0, value * max(0.0, factor))
        if max_val is not None:
            noisy = min(max_val, noisy)
        return noisy

    def apply(self, snap: DetectorSnapshot) -> DetectorSnapshot:
        """Apply configured dropout & noise to a snapshot."""
        all_lane_ids = list(snap.lanes_in.keys()) + list(snap.lanes_out.keys())
        dropped_ids = self._compute_dropped_ids(all_lane_ids)
        offline_juncs = self.config.offline_junctions
        has_noise = self.config.noise_std_pct > 0.0

        new_lanes_in: dict[str, Any] = {}
        for det_id, reading in snap.lanes_in.items():
            if det_id in dropped_ids or reading.junction_id in offline_juncs:
                new_lanes_in[det_id] = replace(
                    reading,
                    count=None,
                    halting=None,
                    jam_m=None,
                    occupancy=None,
                    health=ESTIMATED_FALLBACK,
                    est_pcu=None,
                )
            elif has_noise:
                new_lanes_in[det_id] = replace(
                    reading,
                    count=self._noisy_value(reading.count, det_id, "count", snap.sim_time),
                    halting=self._noisy_value(reading.halting, det_id, "halting", snap.sim_time),
                    jam_m=self._noisy_value(reading.jam_m, det_id, "jam_m", snap.sim_time),
                    occupancy=self._noisy_value(reading.occupancy, det_id, "occ", snap.sim_time, max_val=1.0),
                    health=NOISY_FILTERED,
                    est_pcu=None,
                )
            else:
                new_lanes_in[det_id] = replace(reading, health=HEALTHY)

        new_lanes_out: dict[str, Any] = {}
        for det_id, reading in snap.lanes_out.items():
            if det_id in dropped_ids or reading.junction_id in offline_juncs:
                new_lanes_out[det_id] = replace(
                    reading,
                    count=None,
                    halting=None,
                    jam_m=None,
                    occupancy=None,
                    health=ESTIMATED_FALLBACK,
                    est_pcu=None,
                )
            elif has_noise:
                new_lanes_out[det_id] = replace(
                    reading,
                    count=self._noisy_value(reading.count, det_id, "count", snap.sim_time),
                    halting=self._noisy_value(reading.halting, det_id, "halting", snap.sim_time),
                    jam_m=self._noisy_value(reading.jam_m, det_id, "jam_m", snap.sim_time),
                    occupancy=self._noisy_value(reading.occupancy, det_id, "occ", snap.sim_time, max_val=1.0),
                    health=NOISY_FILTERED,
                    est_pcu=None,
                )
            else:
                new_lanes_out[det_id] = replace(reading, health=HEALTHY)

        new_loops: dict[str, Any] = {}
        for det_id, reading in snap.loops.items():
            if reading.junction_id in offline_juncs or det_id in dropped_ids:
                new_loops[det_id] = replace(reading, lengths=None, health=ESTIMATED_FALLBACK)
            else:
                new_loops[det_id] = replace(reading, health=NOISY_FILTERED if has_noise else HEALTHY)

        return replace(
            snap,
            lanes_in=new_lanes_in,
            lanes_out=new_lanes_out,
            loops=new_loops,
            ped_calls={k: list(v) for k, v in snap.ped_calls.items()},
        )

    def __call__(self, snap: DetectorSnapshot) -> DetectorSnapshot:
        return self.apply(snap)

    def to_dict(self) -> dict[str, object]:
        return {
            "dropout_pct": round(self.config.dropout_pct, 3),
            "noise_std_pct": round(self.config.noise_std_pct, 3),
            "offline_junctions": sorted(self.config.offline_junctions),
            "blocked_exit_junc": self.config.blocked_exit_junc,
        }


__all__ = ["FaultConfig", "FaultInjector", "FAULT_NOISE_STD_PCT"]
