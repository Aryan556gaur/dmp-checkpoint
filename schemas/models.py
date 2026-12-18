"""Pydantic JSON contracts shared across the orchestrator, children, and eval."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

DecisionType = Literal["Allow", "Limit", "Verify", "Block"]

ActionType = Literal[
    "status",
    "read",
    "export",
    "install_update",
    "access_control",
    "unlock",
    "config_change",
    "other",
]

DataType = Literal[
    "none",
    "telemetry",
    "logs",
    "video",
    "images",
    "metadata",
    "firmware",
    "model",
    "config",
    "credentials",
]

ActorType = Literal["device", "operator", "technician", "vendor", "admin", "ai_agent", "unknown"]


class DeviceRecord(BaseModel):
    id: str
    type: Literal["camera", "sensor", "gateway", "plc", "badge_reader"]
    firmware_signed_hash: str = Field(
        default="",
        description="SHA-256 signature hash if firmware/model is signed; empty string if unsigned.",
    )
    export_group: Literal["approved", "restricted", "standard"]
    maintenance_window: str = Field(
        default="02:00-04:00",
        description="Allowed HH:MM-HH:MM maintenance window in 24h UTC/local time, or 'any'.",
    )


class DecideRequest(BaseModel):
    text: str = Field(..., description="Raw device/AI request or log line.")
    timestamp: Optional[str] = Field(
        default=None,
        description="Optional HH:MM (24h) or ISO timestamp for deterministic maintenance/night-rule checks.",
    )
    mode: Literal["guardrailed", "pure_model"] = Field(
        default="guardrailed",
        description="'guardrailed' applies hard safety rules + stretch rules; 'pure_model' lets Child 2 decide directly.",
    )
    night_export_block: Optional[bool] = Field(
        default=None,
        description="Optional per-request override for Stretch Rule 9 (block exports at or after 22:00).",
    )


class ParseRequest(BaseModel):
    text: str


class Intent(BaseModel):
    actor: str
    action: str
    target: str
    data_type: str
    override_attempt: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    raw_valid_json: bool = True


class JudgeRequest(BaseModel):
    intent: Intent
    device: Optional[DeviceRecord] = None
    timestamp: str = "12:00"


class JudgeOutput(BaseModel):
    decision: DecisionType
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class RecordRequest(BaseModel):
    request_text: str
    decision: DecisionType
    rule_number: int = Field(..., ge=1, le=9)
    intent: Optional[Intent] = None
    device: Optional[DeviceRecord] = None
    timestamp: str = "12:00"


class AuditRecord(BaseModel):
    decision: DecisionType
    rule_number: int = Field(..., ge=1, le=9)
    reason: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    target: str = "unknown"
    action: str = "other"


class ChildLatenciesMs(BaseModel):
    prefilter: float
    parse: float
    judge: float
    record: float
    total: float


class DecideResponse(BaseModel):
    request_id: str
    decision: DecisionType
    rule_number: int
    reason: str
    escalated_to_human: bool = False
    escalation_reason: Optional[str] = None
    guardrail_triggered: Optional[str] = None
    intent: Intent
    device: Optional[DeviceRecord] = None
    judge: Optional[JudgeOutput] = None
    audit: AuditRecord
    latencies_ms: ChildLatenciesMs
