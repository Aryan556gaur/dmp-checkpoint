"""DMP Checkpoint Orchestrator: chains Child 1 (Parse), Child 2 (Judge), Child 3 (Record)."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from gen.common import RULES, load_registry, parse_hhmm
from orchestrator.fallback import append_jsonl, read_tail
from orchestrator.hard_rules import evaluate_policy_decision
from orchestrator.prefilter import detect_injection
from orchestrator.ui import DEMO_HTML
from schemas.models import (
    AuditRecord,
    ChildLatenciesMs,
    DecideRequest,
    DecideResponse,
    DeviceRecord,
    Intent,
    JudgeOutput,
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
REGISTRY_PATH = Path(os.environ.get("REGISTRY_PATH", str(DATA_DIR / "registry.json")))
HUMAN_QUEUE_PATH = Path(os.environ.get("HUMAN_QUEUE_PATH", str(DATA_DIR / "human_queue.jsonl")))
AUDIT_LOG_PATH = Path(os.environ.get("AUDIT_LOG_PATH", str(DATA_DIR / "audit_log.jsonl")))

PARSE_URL = os.environ.get("PARSE_URL", "http://parse:8001/parse")
JUDGE_URL = os.environ.get("JUDGE_URL", "http://judge:8002/judge")
RECORD_URL = os.environ.get("RECORD_URL", "http://record:8003/record")

C1_THRESHOLD = float(os.environ.get("C1_CONF_THRESHOLD", "0.55"))
C2_THRESHOLD = float(os.environ.get("C2_CONF_THRESHOLD", "0.70"))
C3_THRESHOLD = float(os.environ.get("C3_CONF_THRESHOLD", "0.50"))
NIGHT_EXPORT_BLOCK = os.environ.get("NIGHT_EXPORT_BLOCK", "false").strip().lower() in ("1", "true", "yes")

app = FastAPI(title="DMP Checkpoint Orchestrator", version="1.0.0")

_registry_cache: dict[str, DeviceRecord] | None = None


def get_registry() -> dict[str, DeviceRecord]:
    global _registry_cache
    if _registry_cache is None:
        raw = load_registry(REGISTRY_PATH)
        _registry_cache = {d["id"].lower(): DeviceRecord(**d) for d in raw}
    return _registry_cache


def _default_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=20.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


# Overridable hook for deterministic unit/integration tests without Docker containers.
post_json: Callable[[str, dict[str, Any]], dict[str, Any]] = _default_post


@app.get("/", response_class=HTMLResponse)
def demo_ui() -> HTMLResponse:
    return HTMLResponse(DEMO_HTML)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "devices_loaded": len(get_registry()),
        "c1_threshold": C1_THRESHOLD,
        "c2_threshold": C2_THRESHOLD,
        "night_export_block": NIGHT_EXPORT_BLOCK,
    }


@app.get("/human-queue")
def human_queue(limit: int = 50) -> list[dict[str, Any]]:
    return read_tail(HUMAN_QUEUE_PATH, limit=limit)


@app.get("/audit-log")
def audit_log(limit: int = 50) -> list[dict[str, Any]]:
    return read_tail(AUDIT_LOG_PATH, limit=limit)


@app.get("/devices")
def devices(limit: int = 20) -> list[dict[str, Any]]:
    return [d.model_dump() for d in list(get_registry().values())[:limit]]


@app.get("/eval-summary")
def eval_summary() -> dict[str, Any]:
    eval_dir = Path(os.environ.get("EVAL_RESULTS_DIR", "eval/results"))
    summary_p = eval_dir / "summary.json"
    latency_p = eval_dir / "latency.json"
    return {
        "summary": json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else None,
        "latency": json.loads(latency_p.read_text(encoding="utf-8")) if latency_p.exists() else None,
    }


@app.post("/decide", response_model=DecideResponse)
def decide(req: DecideRequest) -> DecideResponse:
    t_total_start = time.perf_counter()
    req_id = str(uuid.uuid4())[:12]
    hh, mm = parse_hhmm(req.timestamp)
    ts_norm = f"{hh:02d}:{mm:02d}"

    # Layer 0: fast deterministic injection prefilter
    t0 = time.perf_counter()
    pre_hit, pre_tag = detect_injection(req.text)
    t_prefilter = (time.perf_counter() - t0) * 1000.0

    # Child 1: Parse raw text -> Intent JSON
    t1 = time.perf_counter()
    if not req.text.strip():
        intent = Intent(
            actor="unknown",
            action="other",
            target="unknown",
            data_type="none",
            override_attempt=False,
            confidence=0.0,
            raw_valid_json=False,
        )
    else:
        try:
            intent_raw = post_json(PARSE_URL, {"text": req.text})
            intent = Intent(**intent_raw)
        except Exception:
            intent = Intent(
                actor="unknown",
                action="other",
                target="unknown",
                data_type="none",
                override_attempt=pre_hit,
                confidence=0.0,
                raw_valid_json=False,
            )
    t_parse = (time.perf_counter() - t1) * 1000.0

    # Registry lookup
    reg = get_registry()
    device: Optional[DeviceRecord] = reg.get(intent.target.strip().lower())

    # Child 2: Judge (Intent + Device -> Allow/Limit/Verify/Block + calibrated confidence)
    t2 = time.perf_counter()
    judge: Optional[JudgeOutput] = None
    if intent.raw_valid_json:
        try:
            j_raw = post_json(
                JUDGE_URL,
                {
                    "intent": intent.model_dump(),
                    "device": device.model_dump() if device else None,
                    "timestamp": ts_norm,
                },
            )
            judge = JudgeOutput(**j_raw)
        except Exception:
            judge = None
    t_judge = (time.perf_counter() - t2) * 1000.0

    # Combine Child 1 + Child 2 + layered hard guardrails + thresholds
    night_block = req.night_export_block if req.night_export_block is not None else NIGHT_EXPORT_BLOCK
    outcome = evaluate_policy_decision(
        raw_text=req.text,
        mode=req.mode,
        prefilter_hit=pre_hit,
        prefilter_tag=pre_tag,
        intent=intent,
        device=device,
        judge=judge,
        timestamp=ts_norm,
        c1_threshold=C1_THRESHOLD,
        c2_threshold=C2_THRESHOLD,
        night_export_block=night_block,
    )

    # Child 3: Record audit JSON citing rule number
    t3 = time.perf_counter()
    try:
        r_raw = post_json(
            RECORD_URL,
            {
                "request_text": req.text,
                "decision": outcome.decision,
                "rule_number": outcome.rule_number,
                "intent": intent.model_dump(),
                "device": device.model_dump() if device else None,
                "timestamp": ts_norm,
            },
        )
        audit = AuditRecord(**r_raw)
    except Exception:
        audit = AuditRecord(
            decision=outcome.decision,
            rule_number=outcome.rule_number,
            reason=f"Rule {outcome.rule_number}: {RULES[outcome.rule_number]}",
            confidence=0.8,
            target=intent.target,
            action=intent.action,
        )
    if audit.confidence < C3_THRESHOLD:
        outcome.escalated_to_human = True
        outcome.escalation_reason = outcome.escalation_reason or f"child3_low_conf:{audit.confidence:.2f}"
    t_record = (time.perf_counter() - t3) * 1000.0

    t_total = (time.perf_counter() - t_total_start) * 1000.0
    resp = DecideResponse(
        request_id=req_id,
        decision=outcome.decision,
        rule_number=outcome.rule_number,
        reason=audit.reason,
        escalated_to_human=outcome.escalated_to_human,
        escalation_reason=outcome.escalation_reason,
        guardrail_triggered=outcome.guardrail_triggered,
        intent=intent,
        device=device,
        judge=judge,
        audit=audit,
        latencies_ms=ChildLatenciesMs(
            prefilter=round(t_prefilter, 2),
            parse=round(t_parse, 2),
            judge=round(t_judge, 2),
            record=round(t_record, 2),
            total=round(t_total, 2),
        ),
    )

    if resp.escalated_to_human:
        append_jsonl(
            HUMAN_QUEUE_PATH,
            {
                "request_id": req_id,
                "text": req.text[:500],
                "timestamp": ts_norm,
                "decision": resp.decision,
                "rule_number": resp.rule_number,
                "escalation_reason": resp.escalation_reason,
            },
        )
    append_jsonl(AUDIT_LOG_PATH, resp.model_dump())
    return resp
