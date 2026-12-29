"""PCU-consistent queue dissipation time (T_flush) & live ETA trigger (Stage 5-Lite).

Formula (strictly dimensionally consistent — seconds):

    T_flush = (Q_pcu / s_eff) + EVP_SAFETY_BUFFER_SEC

where ``Q_pcu`` is the standing queue in PCU and ``s_eff`` is the effective
saturation discharge rate in PCU/s (default 0.50 PCU/s/lane = 1800 PCU/h/lane).
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.config import (
    EVP_REROUTE_THRESHOLD_SEC,
    EVP_SAFETY_BUFFER_SEC,
    INTERGREEN_SEC,
)

SATURATION_PCU_PER_SEC_PER_LANE: float = 0.50  # 1800 PCU/h/lane
AMBULANCE_FREE_FLOW_MPS: float = 15.0  # ~54 km/h unhindered arterial speed


@dataclass(frozen=True)
class FlushAssessment:
    """Result of evaluating a junction approach for ambulance queue flushing."""

    junction_id: str
    q_pcu: float
    s_eff_pcu_per_sec: float
    t_flush_sec: float
    eta_live_sec: float
    trigger_threshold_sec: float
    should_trigger: bool
    suggest_reroute: bool


def compute_t_flush_sec(
    q_pcu: float,
    num_lanes: int = 2,
    s_per_lane_pcu_sec: float = SATURATION_PCU_PER_SEC_PER_LANE,
    safety_buffer_sec: float = EVP_SAFETY_BUFFER_SEC,
) -> float:
    """Return queue flush time strictly in seconds."""
    q = max(0.0, float(q_pcu))
    lanes = max(1, int(num_lanes))
    s_eff = max(0.05, lanes * float(s_per_lane_pcu_sec))
    return (q / s_eff) + max(0.0, float(safety_buffer_sec))


def estimate_eta_free_flow_sec(
    distance_m: float,
    speed_mps: float = AMBULANCE_FREE_FLOW_MPS,
) -> float:
    """Estimate ETA without queue delay so a stuck ambulance still triggers EVP."""
    dist = max(0.0, float(distance_m))
    spd = max(1.0, float(speed_mps))
    return dist / spd


def should_trigger_flush(
    eta_live_sec: float,
    t_flush_sec: float,
    intergreen_sec: float = INTERGREEN_SEC,
    min_green_remaining_sec: float = 0.0,
    exit_clear_sec: float = 0.0,
) -> tuple[bool, float]:
    """Check whether live ETA requires starting QUEUE_FLUSH now.

    Includes intergreen, any remaining minimum green, and downstream exit
    clearing margin so preemption fires early enough to drain the queue.
    """
    threshold = (
        max(0.0, float(t_flush_sec))
        + max(0.0, float(intergreen_sec))
        + max(0.0, float(min_green_remaining_sec))
        + max(0.0, float(exit_clear_sec))
    )
    return float(eta_live_sec) <= threshold, round(threshold, 2)


def assess_junction_flush(
    junction_id: str,
    q_pcu: float,
    eta_live_sec: float,
    *,
    num_lanes: int = 2,
    min_green_remaining_sec: float = 0.0,
    exit_clear_sec: float = 0.0,
) -> FlushAssessment:
    s_eff = max(0.05, max(1, num_lanes) * SATURATION_PCU_PER_SEC_PER_LANE)
    t_flush = compute_t_flush_sec(q_pcu, num_lanes=num_lanes)
    triggered, threshold = should_trigger_flush(
        eta_live_sec,
        t_flush,
        min_green_remaining_sec=min_green_remaining_sec,
        exit_clear_sec=exit_clear_sec,
    )
    return FlushAssessment(
        junction_id=junction_id,
        q_pcu=round(max(0.0, q_pcu), 2),
        s_eff_pcu_per_sec=round(s_eff, 3),
        t_flush_sec=round(t_flush, 2),
        eta_live_sec=round(max(0.0, eta_live_sec), 2),
        trigger_threshold_sec=threshold,
        should_trigger=triggered,
        suggest_reroute=t_flush >= EVP_REROUTE_THRESHOLD_SEC,
    )


__all__ = [
    "AMBULANCE_FREE_FLOW_MPS",
    "FlushAssessment",
    "SATURATION_PCU_PER_SEC_PER_LANE",
    "assess_junction_flush",
    "compute_t_flush_sec",
    "estimate_eta_free_flow_sec",
    "should_trigger_flush",
]
