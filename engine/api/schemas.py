"""Pydantic v2 request/response contracts matching Part 4.1 & 4.2 frozen schema."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SimStartRequest(BaseModel):
    mode: Literal["fixed", "pravah"] = "pravah"
    scenario: Literal["peak", "offpeak", "event"] = "peak"
    seed: int = 42
    speed_multiplier: float = Field(default=10.0, ge=1.0, le=50.0)


class SimStartResponse(BaseModel):
    run_id: str
    mode: str
    scenario: str
    seed: int
    speed_multiplier: float
    backend: str


class SimStopRequest(BaseModel):
    run_id: str


class SimStopResponse(BaseModel):
    run_id: str
    stopped: bool
    sim_time: float
    kpis: dict[str, Any]


class SimStatusResponse(BaseModel):
    running: bool
    run_id: str | None
    sim_time: float
    mode: str
    scenario: str
    seed: int
    speed_multiplier: float
    backend: str
    faults: dict[str, Any]


class FaultConfigRequest(BaseModel):
    dropout_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    noise_std_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    offline_junctions: list[str] = Field(default_factory=list)
    blocked_exit_junc: str | None = None


class FaultConfigResponse(BaseModel):
    dropout_pct: float
    noise_std_pct: float
    offline_junctions: list[str]
    blocked_exit_junc: str | None


class EvpDispatchRequest(BaseModel):
    ambulance_id: str = "AMB-108-01"
    severity: Literal["CODE_1", "CODE_2"] = "CODE_1"


class EvpDispatchResponse(BaseModel):
    accepted: bool
    token_label: str = "simulated_hospital_token"
    verification_reason: str
    ambulance_id: str
    severity: str
    token_expires_at: int | None = None
    route: list[str] = Field(default_factory=list)
    evp_states: dict[str, str] = Field(default_factory=dict)


class AuditVerifyResponse(BaseModel):
    valid: bool
    checked: int
    broken_index: int | None
    reason: str
    logs: list[dict[str, Any]]
