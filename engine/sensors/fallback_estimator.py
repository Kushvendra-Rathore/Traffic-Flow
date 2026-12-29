"""Fallback queue estimator & EMA noise smoother for Pravah (Stage 4B).

When a detector reading is dropped (``None`` / ``NaN``):
  - If healthy upstream junction flow is available:
      Q_hat = alpha * Q_upstream + (1 - alpha) * Q_hist_TOD   (alpha = 0.60)
  - Otherwise:
      Q_hat = Q_hist_TOD

When a detector reading is flagged ``NOISY_FILTERED``:
  - Applies Exponential Moving Average (EMA) smoothing (beta = 0.35) to
    suppress false phase-thrashing oscillations.

Populates ``reading.est_pcu`` and preserves/sets ``reading.health`` so
Manthan's ``PcuEstimator`` consumes estimates directly with zero changes.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from engine.config import (
    DEFAULT_MODAL_SPLIT,
    FALLBACK_ALPHA,
    NOISE_EMA_BETA,
    PCU_WEIGHTS,
)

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

PROFILES_PATH: Path = Path(__file__).resolve().parent / "historical_profiles.json"
AVERAGE_PCU: float = sum(DEFAULT_MODAL_SPLIT[k] * PCU_WEIGHTS[k] for k in DEFAULT_MODAL_SPLIT)

# Arterial adjacency for upstream flow propagation along Pimpri J1 <-> J4
UPSTREAM_NEIGHBOR: dict[str, str | None] = {
    "J1": None,
    "J2": "J1",
    "J3": "J2",
    "J4": "J3",
}


def _is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


class FallbackEstimator:
    """Blends upstream flow + TOD historical profiles & smooths noisy readings."""

    def __init__(
        self,
        scenario: str = "peak",
        alpha: float = FALLBACK_ALPHA,
        ema_beta: float = NOISE_EMA_BETA,
        profiles_path: Path = PROFILES_PATH,
    ) -> None:
        self.scenario = scenario
        self.alpha = float(alpha)
        self.ema_beta = float(ema_beta)
        self._profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
        self._ema_pcu: dict[str, float] = {}
        self._ema_occ: dict[str, float] = {}
        self._last_junction_avg_pcu: dict[str, float] = {}

    def set_scenario(self, scenario: str) -> None:
        if scenario in self._profiles.get("regimes", {}):
            self.scenario = scenario

    def _hist_pcu(self, junction_id: str, edge_id: str) -> float:
        regimes = self._profiles.get("regimes", {})
        regime_data = regimes.get(self.scenario) or regimes.get("peak", {})
        j_data = regime_data.get(junction_id)
        if not j_data:
            return float(self._profiles.get("default_pcu_per_lane", {}).get(self.scenario, 4.0))
        # Negative edge IDs or 5000/5001 are main arterial links in Pimpri corridor
        is_side = edge_id.endswith(("5", "6"))
        return float(j_data["side_road"] if is_side else j_data["arterial"])

    def _hist_occ(self, junction_id: str) -> float:
        regimes = self._profiles.get("regimes", {})
        regime_data = regimes.get(self.scenario) or regimes.get("peak", {})
        j_data = regime_data.get(junction_id)
        return float(j_data.get("exit_occ", 0.25)) if j_data else 0.25

    def _estimate_lane(self, reading: Any, healthy_upstream_pcu: float | None, is_exit: bool) -> Any:
        det_id = reading.det_id
        missing = (
            _is_missing(reading.count)
            or _is_missing(reading.halting)
            or _is_missing(reading.jam_m)
            or _is_missing(reading.occupancy)
        )

        if missing:
            q_hist = self._hist_pcu(reading.junction_id, reading.edge_id)
            if healthy_upstream_pcu is not None and not is_exit:
                q_hat = self.alpha * healthy_upstream_pcu + (1.0 - self.alpha) * q_hist
            else:
                q_hat = q_hist
            q_hat = max(0.0, q_hat)
            occ_hat = self._ema_occ.get(det_id, self._hist_occ(reading.junction_id))
            # Keep halting/count/jam_m consistent if fallback fills them in for downstream readers
            est_halting = q_hat / max(0.1, AVERAGE_PCU)
            return replace(
                reading,
                count=round(est_halting * 1.2, 3),
                halting=round(est_halting, 3),
                jam_m=round(est_halting * 4.5, 3),
                occupancy=min(1.0, max(0.0, occ_hat)),
                health=ESTIMATED_FALLBACK,
                est_pcu=round(q_hat, 3),
            )

        raw_pcu = max(0.0, float(reading.halting or 0.0) * AVERAGE_PCU)
        raw_occ = min(1.0, max(0.0, float(reading.occupancy or 0.0)))

        if reading.health == NOISY_FILTERED:
            prev_pcu = self._ema_pcu.get(det_id, raw_pcu)
            prev_occ = self._ema_occ.get(det_id, raw_occ)
            smooth_pcu = self.ema_beta * raw_pcu + (1.0 - self.ema_beta) * prev_pcu
            smooth_occ = self.ema_beta * raw_occ + (1.0 - self.ema_beta) * prev_occ
            self._ema_pcu[det_id] = smooth_pcu
            self._ema_occ[det_id] = smooth_occ
            est_halting = smooth_pcu / max(0.1, AVERAGE_PCU)
            return replace(
                reading,
                halting=round(est_halting, 3),
                occupancy=round(smooth_occ, 4),
                health=NOISY_FILTERED,
                est_pcu=round(smooth_pcu, 3),
            )

        # Healthy reading updates EMA baseline cleanly
        self._ema_pcu[det_id] = self.ema_beta * raw_pcu + (1.0 - self.ema_beta) * self._ema_pcu.get(det_id, raw_pcu)
        self._ema_occ[det_id] = self.ema_beta * raw_occ + (1.0 - self.ema_beta) * self._ema_occ.get(det_id, raw_occ)
        return replace(reading, health=HEALTHY)

    def apply(self, snap: DetectorSnapshot) -> DetectorSnapshot:
        # Compute healthy average PCU per junction from incoming lanes for upstream propagation
        j_samples: dict[str, list[float]] = {}
        for r in snap.lanes_in.values():
            if not _is_missing(r.halting):
                j_samples.setdefault(r.junction_id, []).append(max(0.0, float(r.halting or 0.0) * AVERAGE_PCU))
        healthy_j_avg: dict[str, float] = {
            jid: (sum(vals) / len(vals)) for jid, vals in j_samples.items() if vals
        }
        self._last_junction_avg_pcu.update(healthy_j_avg)

        new_lanes_in: dict[str, Any] = {}
        for det_id, r in snap.lanes_in.items():
            upstream_j = UPSTREAM_NEIGHBOR.get(r.junction_id)
            upstream_pcu = healthy_j_avg.get(upstream_j) if upstream_j else None
            new_lanes_in[det_id] = self._estimate_lane(r, upstream_pcu, is_exit=False)

        new_lanes_out: dict[str, Any] = {}
        for det_id, r in snap.lanes_out.items():
            new_lanes_out[det_id] = self._estimate_lane(r, None, is_exit=True)

        return replace(
            snap,
            lanes_in=new_lanes_in,
            lanes_out=new_lanes_out,
            loops=dict(snap.loops),
            ped_calls={k: list(v) for k, v in snap.ped_calls.items()},
        )

    def __call__(self, snap: DetectorSnapshot) -> DetectorSnapshot:
        return self.apply(snap)


def build_fault_pipeline(injector: Callable[[DetectorSnapshot], DetectorSnapshot], estimator: FallbackEstimator) -> Callable[[DetectorSnapshot], DetectorSnapshot]:
    """Compose FaultInjector -> FallbackEstimator as a single ``fault_fn`` hook."""

    def _pipeline(snap: DetectorSnapshot) -> DetectorSnapshot:
        return estimator.apply(injector(snap))

    return _pipeline


__all__ = ["FallbackEstimator", "PROFILES_PATH", "build_fault_pipeline"]
