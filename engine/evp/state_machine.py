"""Lite 4-state Pravah-EVP preemption automaton (Stage 5-Lite).

Per-junction state transitions:

    NORMAL -> QUEUE_FLUSH -> GREEN_HOLD -> RECOVERY -> NORMAL

Implements ``evp_override(sim_time, edge_queue)`` compatible with Manthan's
``AdaptiveController`` hook:

    returns None or { "J1": {"phase": 0, "state": "QUEUE_FLUSH"}, ... }
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engine.evp.t_flush import compute_t_flush_sec, should_trigger_flush

NORMAL = "NORMAL"
QUEUE_FLUSH = "QUEUE_FLUSH"
GREEN_HOLD = "GREEN_HOLD"
RECOVERY = "RECOVERY"

VALID_STATES: tuple[str, ...] = (NORMAL, QUEUE_FLUSH, GREEN_HOLD, RECOVERY)
LEGAL_TRANSITIONS: dict[str, set[str]] = {
    NORMAL: {NORMAL, QUEUE_FLUSH},
    QUEUE_FLUSH: {QUEUE_FLUSH, GREEN_HOLD, RECOVERY},
    GREEN_HOLD: {GREEN_HOLD, RECOVERY},
    RECOVERY: {RECOVERY, NORMAL},
}

DEFAULT_JUNCTION_ORDER: tuple[str, ...] = ("J1", "J2", "J3", "J4")
RECOVERY_DURATION_SEC: float = 20.0
HOLD_WINDOW_SEC: float = 12.0


@dataclass
class ActiveDispatch:
    ambulance_id: str
    severity: str = "CODE_1"
    start_time: float = 0.0
    speed_mps: float = 14.0
    junction_distances_m: dict[str, float] = field(default_factory=dict)
    route: tuple[str, ...] = DEFAULT_JUNCTION_ORDER


@dataclass
class JunctionEvpStatus:
    junction_id: str
    state: str = NORMAL
    state_entered_at: float = 0.0
    last_t_flush_sec: float = 0.0
    last_eta_sec: float | None = None
    last_recovery_sec: float | None = None
    target_phase: int = 0


class EvpStateMachine:
    """Manages per-junction lite green-corridor state for a single active ambulance."""

    def __init__(self, junctions: tuple[str, ...] = DEFAULT_JUNCTION_ORDER) -> None:
        self.junctions = tuple(junctions)
        self.statuses: dict[str, JunctionEvpStatus] = {
            jid: JunctionEvpStatus(junction_id=jid) for jid in self.junctions
        }
        self.active_dispatch: ActiveDispatch | None = None
        self.history: list[dict[str, object]] = []

    def _transition(self, jid: str, new_state: str, sim_time: float, reason: str = "") -> None:
        st = self.statuses[jid]
        if new_state == st.state:
            return
        if new_state not in LEGAL_TRANSITIONS[st.state]:
            raise ValueError(f"Illegal EVP transition at {jid}: {st.state} -> {new_state}")
        prev = st.state
        if prev == RECOVERY and new_state == NORMAL:
            st.last_recovery_sec = round(max(0.0, sim_time - st.state_entered_at), 2)
        st.state = new_state
        st.state_entered_at = sim_time
        self.history.append(
            {
                "sim_time": round(sim_time, 1),
                "junction_id": jid,
                "from_state": prev,
                "to_state": new_state,
                "reason": reason,
                "t_flush_sec": round(st.last_t_flush_sec, 2),
                "eta_sec": round(st.last_eta_sec, 2) if st.last_eta_sec is not None else None,
            }
        )

    def start_dispatch(
        self,
        ambulance_id: str,
        sim_time: float,
        *,
        severity: str = "CODE_1",
        speed_mps: float = 14.0,
        route: tuple[str, ...] | None = None,
    ) -> ActiveDispatch:
        active_route = route or self.junctions
        # Progressive distances along Pimpri corridor (approx. 600 m spacing)
        distances = {jid: 220.0 + idx * 580.0 for idx, jid in enumerate(active_route)}
        self.active_dispatch = ActiveDispatch(
            ambulance_id=ambulance_id,
            severity=severity,
            start_time=sim_time,
            speed_mps=max(4.0, float(speed_mps)),
            junction_distances_m=distances,
            route=active_route,
        )
        return self.active_dispatch

    def cancel_dispatch(self, sim_time: float) -> None:
        for jid, st in self.statuses.items():
            if st.state in (QUEUE_FLUSH, GREEN_HOLD):
                self._transition(jid, RECOVERY, sim_time, reason="DISPATCH_CLEARED")
        self.active_dispatch = None

    def step(self, sim_time: float, junction_queues_pcu: dict[str, float]) -> dict[str, dict[str, object]]:
        """Advance all junction state machines by one tick and return override requests."""
        overrides: dict[str, dict[str, object]] = {}
        dispatch = self.active_dispatch

        all_cleared = dispatch is not None
        for jid in self.junctions:
            st = self.statuses[jid]
            q_pcu = max(0.0, float(junction_queues_pcu.get(jid, 0.0)))
            t_flush = compute_t_flush_sec(q_pcu, num_lanes=2)
            st.last_t_flush_sec = round(t_flush, 2)

            if dispatch is not None and jid in dispatch.junction_distances_m:
                elapsed = max(0.0, sim_time - dispatch.start_time)
                dist_left = dispatch.junction_distances_m[jid] - elapsed * dispatch.speed_mps
                eta = dist_left / dispatch.speed_mps
                st.last_eta_sec = round(max(0.0, eta), 2) if dist_left > -HOLD_WINDOW_SEC * dispatch.speed_mps else None

                if dist_left > -60.0:
                    all_cleared = False

                triggered, _ = should_trigger_flush(max(0.0, eta), t_flush)
                if st.state == NORMAL and dist_left > 0.0 and triggered:
                    self._transition(jid, QUEUE_FLUSH, sim_time, reason="ETA_LE_TFLUSH")
                elif st.state == QUEUE_FLUSH:
                    if dist_left <= 120.0 or (sim_time - st.state_entered_at) >= t_flush:
                        self._transition(jid, GREEN_HOLD, sim_time, reason="QUEUE_CLEARED_HOLD")
                elif st.state == GREEN_HOLD:
                    if dist_left <= -45.0:
                        self._transition(jid, RECOVERY, sim_time, reason="AMBULANCE_PASSED")
                elif st.state == RECOVERY:
                    if (sim_time - st.state_entered_at) >= RECOVERY_DURATION_SEC:
                        self._transition(jid, NORMAL, sim_time, reason="SIDE_ROAD_RECOVERED")
            else:
                st.last_eta_sec = None
                if st.state in (QUEUE_FLUSH, GREEN_HOLD):
                    self._transition(jid, RECOVERY, sim_time, reason="NO_ACTIVE_DISPATCH")
                elif st.state == RECOVERY and (sim_time - st.state_entered_at) >= RECOVERY_DURATION_SEC:
                    self._transition(jid, NORMAL, sim_time, reason="SIDE_ROAD_RECOVERED")

            if st.state in (QUEUE_FLUSH, GREEN_HOLD):
                overrides[jid] = {"phase": st.target_phase, "state": st.state}

        if all_cleared and dispatch is not None:
            self.active_dispatch = None

        return overrides

    def evp_override(self, sim_time: float, edge_queue: dict[str, float]) -> dict[str, dict[str, object]] | None:
        """Adapter matching ``AdaptiveController(evp_override=...)`` signature."""
        # Aggregate approximate junction queue from edge IDs (safe even with generic IDs)
        j_queues: dict[str, float] = {}
        if edge_queue:
            total = sum(max(0.0, float(v)) for v in edge_queue.values())
            avg_per_j = total / max(1, len(self.junctions))
            for jid in self.junctions:
                j_queues[jid] = avg_per_j
        result = self.step(sim_time, j_queues)
        return result or None

    def get_ambulance_telemetry(self, sim_time: float) -> dict[str, object]:
        dispatch = self.active_dispatch
        if dispatch is None:
            return {"active": False, "id": None, "eta_sec": None, "t_flush_sec": None, "lat": None, "lon": None}

        # Linearly interpolate position along J1 (18.6279, 73.8009) -> J4 (18.6195, 73.8198)
        total_dist = max(dispatch.junction_distances_m.values(), default=1800.0)
        traveled = max(0.0, (sim_time - dispatch.start_time) * dispatch.speed_mps)
        progress = min(1.0, traveled / max(1.0, total_dist))
        lat = round(18.6279 + (18.6195 - 18.6279) * progress, 6)
        lon = round(73.8009 + (73.8198 - 73.8009) * progress, 6)

        next_eta = None
        next_flush = None
        for jid in dispatch.route:
            st = self.statuses[jid]
            if st.last_eta_sec is not None and st.last_eta_sec > 0:
                next_eta = st.last_eta_sec
                next_flush = st.last_t_flush_sec
                break

        return {
            "active": True,
            "id": dispatch.ambulance_id,
            "severity": dispatch.severity,
            "eta_sec": next_eta,
            "t_flush_sec": next_flush,
            "lat": lat,
            "lon": lon,
        }

    def state_map(self) -> dict[str, str]:
        return {jid: st.state for jid, st in self.statuses.items()}


__all__ = [
    "ActiveDispatch",
    "DEFAULT_JUNCTION_ORDER",
    "EvpStateMachine",
    "GREEN_HOLD",
    "JunctionEvpStatus",
    "LEGAL_TRANSITIONS",
    "NORMAL",
    "QUEUE_FLUSH",
    "RECOVERY",
    "VALID_STATES",
]
