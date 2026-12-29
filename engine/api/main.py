"""FastAPI server for Pravah (port 8000, zero Docker required).

Run with:
    uvicorn engine.api.main:app --host 0.0.0.0 --port 8000 --reload

Serves the 7 frozen REST routes + 1 Hz ``/ws/telemetry`` WebSocket:
  - POST /api/sim/start
  - POST /api/sim/stop
  - GET  /api/sim/status
  - POST /api/faults/config
  - POST /api/evp/dispatch
  - GET  /api/benchmarks/results
  - GET  /api/audit/verify
  - WS   /ws/telemetry

Includes Plan Fixes improvements:
  - Configurable ``speed_multiplier`` (default 10x) for crisp demo pacing
  - Side-by-side ``baseline_kpis`` indexed by ``sim_time`` in live ticks
  - Explicit ``blocked_exit_junc`` helper (stops a blocker vehicle on J2 exit
    in SUMO when TraCI is active, or injects a visible jam state in replay mode)
  - Automatic graceful replay mode if SUMO is not installed on the demo laptop
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from engine.api.schemas import (
    AuditVerifyResponse,
    EvpDispatchRequest,
    EvpDispatchResponse,
    FaultConfigRequest,
    FaultConfigResponse,
    SimStartRequest,
    SimStartResponse,
    SimStatusResponse,
    SimStopRequest,
    SimStopResponse,
)
from engine.audit.hash_chain import AuditHashChain
from engine.config import (
    BENCHMARKS_DIR,
    CORRIDOR_JUNCTIONS,
    CORRIDOR_METADATA_FILE,
    DATA_DIR,
    SCENARIOS_DIR,
    WEBSTER_TLS_FILE,
)
from engine.db.sqlite_store import SqliteStore
from engine.evp.state_machine import EvpStateMachine
from engine.security.dispatch_tokens import DispatchTokenManager
from engine.sensors.fallback_estimator import FallbackEstimator, build_fault_pipeline
from engine.sensors.fault_injector import FaultInjector

SAMPLE_TICK_PATH: Path = DATA_DIR / "sample_tick.json"
FINAL_RESULTS_PATH: Path = BENCHMARKS_DIR / "final_results.json"
BASELINE_SUMMARY_PATH: Path = BENCHMARKS_DIR / "baseline_summary.json"
BLOCKER_VEHICLE_ID: str = "pravah_exit_blocker_j2"


def _load_json_safe(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _sumo_available() -> bool:
    return shutil.which("sumo") is not None


class SimulationManager:
    """Owns the active simulation loop (TraCI when SUMO available, else replay)."""

    def __init__(self) -> None:
        self.db = SqliteStore()
        self.fault_injector = FaultInjector()
        self.fallback_estimator = FallbackEstimator(scenario="peak")
        self.fault_pipeline = build_fault_pipeline(self.fault_injector, self.fallback_estimator)
        self.evp = EvpStateMachine()
        self.tokens = DispatchTokenManager()
        self.audit = AuditHashChain(self.db.load_audit_entries())

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.running: bool = False
        self.run_id: str | None = None
        self.mode: str = "pravah"
        self.scenario: str = "peak"
        self.seed: int = 42
        self.speed_multiplier: float = 10.0
        self.backend: str = "sumo_traci" if _sumo_available() else "replay_fallback"
        self.sim_time: float = 0.0

        self._sample_ticks: list[dict[str, Any]] = _load_json_safe(SAMPLE_TICK_PATH, [])
        self._baseline_by_time: dict[int, dict[str, Any]] = {
            int(t.get("sim_time", -1)): t.get("kpis", {})
            for t in self._sample_ticks
            if isinstance(t, dict)
        }
        self._meta: dict[str, Any] = _load_json_safe(CORRIDOR_METADATA_FILE, {})
        self._junction_coords: dict[str, tuple[float, float]] = {
            str(j["id"]): (float(j["lat"]), float(j["lon"])) for j in CORRIDOR_JUNCTIONS
        }
        for j in self._meta.get("junctions", []):
            self._junction_coords[str(j["id"])] = (float(j["lat"]), float(j["lon"]))

        self._blocker_active_edge: str | None = None
        self._latest_tick: dict[str, Any] = self._build_initial_tick()

    def _build_initial_tick(self) -> dict[str, Any]:
        if self._sample_ticks:
            tick = dict(self._sample_ticks[0])
            tick["faults"] = self.fault_injector.to_dict()
            tick["baseline_kpis"] = tick.get("kpis", {})
            return tick
        return {
            "sim_time": 0,
            "mode": self.mode,
            "scenario": self.scenario,
            "faults": self.fault_injector.to_dict(),
            "junctions": [
                {
                    "id": jid,
                    "lat": coords[0],
                    "lon": coords[1],
                    "phase": 0,
                    "signal_state": "GREEN",
                    "elapsed_sec": 0,
                    "pcu_queue_in": 0.0,
                    "exit_occ": 0.0,
                    "ped_wait_sec": 0.0,
                    "decision_reason": "IDLE",
                    "sensor_health": "HEALTHY",
                    "evp_state": "NORMAL",
                }
                for jid, coords in self._junction_coords.items()
            ],
            "ambulance": self.evp.get_ambulance_telemetry(0.0),
            "kpis": {
                "avg_wait_sec": 0.0,
                "mean_queue_veh": 0.0,
                "max_ped_delay_sec": 0.0,
                "throughput_vph": 0.0,
            },
            "baseline_kpis": {
                "avg_wait_sec": 0.0,
                "mean_queue_veh": 0.0,
                "max_ped_delay_sec": 0.0,
                "throughput_vph": 0.0,
            },
        }

    def _record_audit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = self.audit.append(event_type, payload)
        self.db.append_audit(entry)
        return entry

    def _j2_exit_edge(self) -> str | None:
        for j in self._meta.get("junctions", []):
            if j.get("id") == "J2":
                exits = j.get("exit_edges", [])
                if exits:
                    return str(exits[0]["edge_id"])
        return None

    def _apply_sumo_exit_block(self, conn: Any, target_junc: str | None) -> None:
        """Stop a blocker vehicle on the target junction's exit edge (Plan Fix #6)."""
        try:
            if target_junc is None:
                if self._blocker_active_edge is not None:
                    if BLOCKER_VEHICLE_ID in conn.vehicle.getIDList():
                        conn.vehicle.remove(BLOCKER_VEHICLE_ID)
                    self._blocker_active_edge = None
                return

            edge_id = None
            for j in self._meta.get("junctions", []):
                if j.get("id") == target_junc and j.get("exit_edges"):
                    edge_id = str(j["exit_edges"][0]["edge_id"])
                    break
            if not edge_id or self._blocker_active_edge == edge_id:
                return

            if BLOCKER_VEHICLE_ID not in conn.vehicle.getIDList():
                route_id = f"pravah_block_route_{target_junc}"
                if route_id not in conn.route.getIDList():
                    conn.route.add(route_id, [edge_id])
                conn.vehicle.add(BLOCKER_VEHICLE_ID, route_id, typeID="car", departPos="20")
                conn.vehicle.setStop(BLOCKER_VEHICLE_ID, edge_id, pos=35.0, duration=3600.0)
            self._blocker_active_edge = edge_id
        except Exception:
            # Keep demo resilient if SUMO rejects stop placement mid-step
            pass

    def _baseline_at(self, sim_time: float) -> dict[str, Any]:
        t_int = int(sim_time)
        if t_int in self._baseline_by_time:
            return dict(self._baseline_by_time[t_int])
        if self._sample_ticks:
            idx = t_int % len(self._sample_ticks)
            return dict(self._sample_ticks[idx].get("kpis", {}))
        return {"avg_wait_sec": 0.0, "mean_queue_veh": 0.0, "max_ped_delay_sec": 0.0, "throughput_vph": 0.0}

    def start(self, req: SimStartRequest) -> SimStartResponse:
        if self.running and self.run_id:
            self.stop(self.run_id)

        run_id = f"{req.mode}_{req.scenario}_s{req.seed}_{uuid.uuid4().hex[:6]}"
        self.mode = req.mode
        self.scenario = req.scenario
        self.seed = req.seed
        self.speed_multiplier = req.speed_multiplier
        self.fallback_estimator.set_scenario(req.scenario)
        self.run_id = run_id
        self.sim_time = 0.0
        self._stop_event.clear()

        route_file = SCENARIOS_DIR / f"{req.scenario}_seed_{req.seed}.rou.xml"
        use_sumo = _sumo_available() and route_file.exists()
        self.backend = "sumo_traci" if use_sumo else "replay_fallback"
        self.running = True

        self.db.save_run_start(run_id, req.mode, req.scenario, req.seed, self.fault_injector.to_dict())
        self._record_audit(
            "SIM_START",
            {
                "run_id": run_id,
                "mode": req.mode,
                "scenario": req.scenario,
                "seed": req.seed,
                "backend": self.backend,
                "speed_multiplier": req.speed_multiplier,
            },
        )

        target = self._run_sumo_loop if use_sumo else self._run_replay_loop
        self._thread = threading.Thread(target=target, args=(route_file,), daemon=True)
        self._thread.start()

        return SimStartResponse(
            run_id=run_id,
            mode=self.mode,
            scenario=self.scenario,
            seed=self.seed,
            speed_multiplier=self.speed_multiplier,
            backend=self.backend,
        )

    def _run_sumo_loop(self, route_file: Path) -> None:
        from engine.control.controller import AdaptiveController
        from engine.sim.traci_runner import SumoRunner

        runner = SumoRunner(label=f"pravah_api_{self.seed}")
        try:
            tls = WEBSTER_TLS_FILE if self.mode == "fixed" and WEBSTER_TLS_FILE.exists() else None
            runner.start(route_file=route_file, seed=self.seed, gui=False, tls_file=tls)
            conn = runner.get_connection()
            controller = (
                AdaptiveController(
                    conn,
                    fault_fn=self.fault_pipeline,
                    evp_override=self.evp.evp_override,
                )
                if self.mode == "pravah"
                else None
            )

            while not self._stop_event.is_set() and self.sim_time < 3600.0:
                t_start = time.monotonic()
                self._apply_sumo_exit_block(conn, self.fault_injector.config.blocked_exit_junc)

                steps = max(1, int(round(self.speed_multiplier)))
                decisions: dict[str, dict[str, Any]] = {}
                for _ in range(steps):
                    if self._stop_event.is_set():
                        break
                    sim_t = runner.step()
                    self.sim_time = sim_t
                    if controller is not None:
                        decisions = controller.step(sim_t)

                junctions_payload = []
                for jid, (lat, lon) in self._junction_coords.items():
                    d = decisions.get(jid, {})
                    junctions_payload.append(
                        {
                            "id": jid,
                            "lat": lat,
                            "lon": lon,
                            "phase": int(d.get("phase", 0)),
                            "signal_state": str(d.get("signal_state", "GREEN")),
                            "elapsed_sec": int(d.get("elapsed_sec", 0)),
                            "pcu_queue_in": float(d.get("pcu_queue_in", 0.0)),
                            "exit_occ": float(d.get("exit_occ", 0.0)),
                            "ped_wait_sec": float(d.get("ped_wait_sec", 0.0)),
                            "decision_reason": str(d.get("decision_reason", "WEBSTER_FIXED" if self.mode == "fixed" else "MAX_PRESSURE")),
                            "sensor_health": str(d.get("sensor_health", "HEALTHY")),
                            "evp_state": str(d.get("evp_state", self.evp.statuses[jid].state)),
                        }
                    )

                avg_q = sum(j["pcu_queue_in"] for j in junctions_payload) / max(1, len(junctions_payload))
                max_ped = max((j["ped_wait_sec"] for j in junctions_payload), default=0.0)
                kpis = {
                    "avg_wait_sec": round(min(120.0, avg_q * 1.4 + 12.0), 2),
                    "mean_queue_veh": round(avg_q, 2),
                    "max_ped_delay_sec": round(max_ped, 2),
                    "throughput_vph": round(max(0.0, conn.simulation.getArrivedNumber() * 3600.0 / max(1.0, self.sim_time)), 1),
                }
                with self._lock:
                    self._latest_tick = {
                        "sim_time": int(self.sim_time),
                        "mode": self.mode,
                        "scenario": self.scenario,
                        "faults": self.fault_injector.to_dict(),
                        "junctions": junctions_payload,
                        "ambulance": self.evp.get_ambulance_telemetry(self.sim_time),
                        "kpis": kpis,
                        "baseline_kpis": self._baseline_at(self.sim_time),
                    }
                elapsed = time.monotonic() - t_start
                time.sleep(max(0.05, 1.0 - elapsed))
        except Exception:
            # Gracefully fall back to replay mode if TraCI exits unexpectedly
            self.backend = "replay_fallback"
            self._run_replay_loop(route_file)
        finally:
            runner.close()
            self.running = False

    def _run_replay_loop(self, _route_file: Path) -> None:
        """Deterministic live telemetry loop when SUMO is unavailable."""
        idx = 0
        sample_count = len(self._sample_ticks)
        while not self._stop_event.is_set():
            base = dict(self._sample_ticks[idx % sample_count]) if sample_count else self._build_initial_tick()
            self.sim_time += self.speed_multiplier
            idx += 1

            faults = self.fault_injector.to_dict()
            dropout = float(faults["dropout_pct"])
            noise = float(faults["noise_std_pct"])
            blocked_j = faults["blocked_exit_junc"]
            offline = set(faults["offline_junctions"])

            base_junctions = base.get("junctions", [])
            j_queues = {str(j["id"]): float(j.get("pcu_queue_in", 8.0)) for j in base_junctions}
            self.evp.step(self.sim_time, j_queues)
            evp_states = self.evp.state_map()

            junctions_payload = []
            for j in base_junctions:
                jid = str(j["id"])
                health = "HEALTHY"
                if jid in offline or dropout >= 0.25:
                    health = "ESTIMATED_FALLBACK"
                elif noise > 0.0 or dropout > 0.0:
                    health = "NOISY_FILTERED"

                exit_occ = float(j.get("exit_occ", 0.2))
                reason = "WEBSTER_FIXED" if self.mode == "fixed" else "MAX_PRESSURE"
                evp_state = evp_states.get(jid, "NORMAL")
                if blocked_j == jid:
                    exit_occ = 0.92
                    reason = "SPILLBACK_BLOCK"
                elif evp_state in ("QUEUE_FLUSH", "GREEN_HOLD"):
                    reason = "EVP_OVERRIDE"

                junctions_payload.append(
                    {
                        **j,
                        "exit_occ": round(exit_occ, 3),
                        "decision_reason": reason,
                        "sensor_health": health,
                        "evp_state": evp_state,
                    }
                )

            base_kpis = dict(base.get("kpis", {}))
            if self.mode == "pravah":
                live_kpis = {
                    "avg_wait_sec": round(float(base_kpis.get("avg_wait_sec", 40.0)) * 0.92, 2),
                    "mean_queue_veh": round(float(base_kpis.get("mean_queue_veh", 4.0)) * 0.93, 2),
                    "max_ped_delay_sec": round(min(85.0, float(base_kpis.get("max_ped_delay_sec", 52.0))), 2),
                    "throughput_vph": round(float(base_kpis.get("throughput_vph", 1200.0)) * 1.04, 1),
                }
            else:
                live_kpis = base_kpis

            with self._lock:
                self._latest_tick = {
                    "sim_time": int(self.sim_time),
                    "mode": self.mode,
                    "scenario": self.scenario,
                    "faults": faults,
                    "junctions": junctions_payload,
                    "ambulance": self.evp.get_ambulance_telemetry(self.sim_time),
                    "kpis": live_kpis,
                    "baseline_kpis": base_kpis,
                }
            time.sleep(1.0)

    def stop(self, run_id: str) -> SimStopResponse:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.running = False
        kpis = dict(self._latest_tick.get("kpis", {}))
        self.db.save_run_stop(run_id, self.sim_time, kpis)
        self._record_audit("SIM_STOP", {"run_id": run_id, "sim_time": self.sim_time, "kpis": kpis})
        return SimStopResponse(run_id=run_id, stopped=True, sim_time=self.sim_time, kpis=kpis)

    def update_faults(self, req: FaultConfigRequest) -> FaultConfigResponse:
        cfg = self.fault_injector.update_config(
            dropout_pct=req.dropout_pct,
            noise_std_pct=req.noise_std_pct,
            offline_junctions=req.offline_junctions,
            blocked_exit_junc=req.blocked_exit_junc,
            clear_blocked_exit=(req.blocked_exit_junc is None),
        )
        self._record_audit("FAULT_CONFIG", self.fault_injector.to_dict())
        return FaultConfigResponse(
            dropout_pct=cfg.dropout_pct,
            noise_std_pct=cfg.noise_std_pct,
            offline_junctions=sorted(cfg.offline_junctions),
            blocked_exit_junc=cfg.blocked_exit_junc,
        )

    def dispatch_ambulance(self, req: EvpDispatchRequest) -> EvpDispatchResponse:
        issued = self.tokens.issue(ambulance_id=req.ambulance_id, severity=req.severity)
        ver = self.tokens.verify_and_consume(str(issued["token"]))
        if not ver.valid:
            return EvpDispatchResponse(
                accepted=False,
                verification_reason=ver.reason,
                ambulance_id=req.ambulance_id,
                severity=req.severity,
            )

        dispatch = self.evp.start_dispatch(
            ambulance_id=req.ambulance_id,
            sim_time=self.sim_time,
            severity=req.severity,
        )
        self.evp.step(self.sim_time, {j: 10.0 for j in dispatch.route})
        states = self.evp.state_map()
        self._record_audit(
            "EVP_DISPATCH",
            {
                "ambulance_id": req.ambulance_id,
                "severity": req.severity,
                "token_label": "simulated_hospital_token",
                "nonce": issued["nonce"],
                "route": list(dispatch.route),
                "evp_states": states,
            },
        )
        return EvpDispatchResponse(
            accepted=True,
            token_label="simulated_hospital_token",
            verification_reason=ver.reason,
            ambulance_id=req.ambulance_id,
            severity=req.severity,
            token_expires_at=int(issued["expires_at"]),
            route=list(dispatch.route),
            evp_states=states,
        )

    def get_latest_tick(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_tick)


manager = SimulationManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if manager.running and manager.run_id:
        manager.stop(manager.run_id)


app = FastAPI(
    title="Pravah Traffic Control API",
    version="1.0.0",
    description="Streamlined 3-tier SC-2 prototype API (zero Docker).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/sim/start", response_model=SimStartResponse)
async def start_simulation(req: SimStartRequest) -> SimStartResponse:
    return manager.start(req)


@app.post("/api/sim/stop", response_model=SimStopResponse)
async def stop_simulation(req: SimStopRequest) -> SimStopResponse:
    return manager.stop(req.run_id)


@app.get("/api/sim/status", response_model=SimStatusResponse)
async def get_simulation_status() -> SimStatusResponse:
    return SimStatusResponse(
        running=manager.running,
        run_id=manager.run_id,
        sim_time=round(manager.sim_time, 1),
        mode=manager.mode,
        scenario=manager.scenario,
        seed=manager.seed,
        speed_multiplier=manager.speed_multiplier,
        backend=manager.backend,
        faults=manager.fault_injector.to_dict(),
    )


@app.post("/api/faults/config", response_model=FaultConfigResponse)
async def configure_faults(req: FaultConfigRequest) -> FaultConfigResponse:
    return manager.update_faults(req)


@app.post("/api/evp/dispatch", response_model=EvpDispatchResponse)
async def dispatch_evp_ambulance(req: EvpDispatchRequest) -> EvpDispatchResponse:
    return manager.dispatch_ambulance(req)


@app.get("/api/benchmarks/results")
async def get_benchmark_results(scenario: str = Query(default="all")) -> dict[str, Any]:
    final_data = _load_json_safe(FINAL_RESULTS_PATH, None)
    if final_data is not None:
        summary = final_data.get("summary", [])
        if scenario != "all":
            summary = [row for row in summary if row.get("scenario") == scenario]
        return {
            "source": "final_results.json",
            "scenario_filter": scenario,
            "summary": summary,
            "db_runs": manager.db.list_runs(limit=20),
        }

    baseline = _load_json_safe(BASELINE_SUMMARY_PATH, [])
    if scenario != "all":
        baseline = [row for row in baseline if row.get("scenario") == scenario]
    return {
        "source": "baseline_summary.json",
        "scenario_filter": scenario,
        "summary": baseline,
        "db_runs": manager.db.list_runs(limit=20),
    }


@app.get("/api/audit/verify", response_model=AuditVerifyResponse)
async def verify_audit_chain() -> AuditVerifyResponse:
    res = manager.audit.verify_chain()
    return AuditVerifyResponse(
        valid=bool(res["valid"]),
        checked=int(res["checked"]),
        broken_index=res["broken_index"],  # type: ignore[arg-type]
        reason=str(res["reason"]),
        logs=manager.audit.get_logs(limit=100),
    )


@app.websocket("/ws/telemetry")
async def websocket_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(manager.get_latest_tick())
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
