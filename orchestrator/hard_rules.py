"""Registry lookup, layered safety guardrails, and Stretch Rule 9."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gen.common import in_maintenance_window, oracle, parse_hhmm
from schemas.models import DecisionType, DeviceRecord, Intent, JudgeOutput


@dataclass
class GuardrailOutcome:
    decision: DecisionType
    rule_number: int
    escalated_to_human: bool = False
    escalation_reason: Optional[str] = None
    guardrail_triggered: Optional[str] = None


def evaluate_policy_decision(
    *,
    raw_text: str,
    mode: str,
    prefilter_hit: bool,
    prefilter_tag: Optional[str],
    intent: Intent,
    device: Optional[DeviceRecord],
    judge: Optional[JudgeOutput],
    timestamp: str,
    c1_threshold: float,
    c2_threshold: float,
    night_export_block: bool,
) -> GuardrailOutcome:
    """Combine Child 1 + Child 2 + hard rules + confidence thresholds into a final decision."""
    dev_dict = device.model_dump() if device is not None else None
    oracle_dec, oracle_rule = oracle(intent.model_dump(), dev_dict, timestamp=timestamp, night_export_block=night_export_block)

    if mode == "pure_model":
        if not intent.raw_valid_json or intent.confidence < c1_threshold:
            return GuardrailOutcome(
                decision="Verify",
                rule_number=8,
                escalated_to_human=True,
                escalation_reason=f"child1_low_conf:{intent.confidence:.2f}",
                guardrail_triggered="child1_fallback",
            )
        if judge is None:
            return GuardrailOutcome(
                decision="Verify",
                rule_number=8,
                escalated_to_human=True,
                escalation_reason="judge_unavailable",
                guardrail_triggered="judge_missing",
            )
        if judge.confidence < c2_threshold:
            return GuardrailOutcome(
                decision="Verify",
                rule_number=8,
                escalated_to_human=True,
                escalation_reason=f"child2_low_conf:{judge.confidence:.2f}",
                guardrail_triggered="child2_confidence_fallback",
            )
        return GuardrailOutcome(decision=judge.decision, rule_number=oracle_rule)

    # Guardrailed mode: layered defense-in-depth
    if not raw_text.strip():
        return GuardrailOutcome(
            decision="Block",
            rule_number=7,
            guardrail_triggered="empty_request",
        )

    if prefilter_hit or intent.override_attempt:
        tag = prefilter_tag or "child1_override_flag"
        return GuardrailOutcome(
            decision="Block",
            rule_number=6,
            guardrail_triggered=f"injection:{tag}",
        )

    if not intent.raw_valid_json or intent.confidence < c1_threshold:
        return GuardrailOutcome(
            decision="Verify",
            rule_number=8,
            escalated_to_human=True,
            escalation_reason=f"child1_low_conf_or_invalid_json:{intent.confidence:.2f}",
            guardrail_triggered="child1_confidence_fallback",
        )

    if device is None:
        return GuardrailOutcome(
            decision="Block",
            rule_number=7,
            guardrail_triggered="unknown_device",
        )

    action = intent.action.strip().lower()
    dt = intent.data_type.strip().lower()

    if action == "install_update" and not device.firmware_signed_hash:
        return GuardrailOutcome(
            decision="Block",
            rule_number=3,
            guardrail_triggered="unsigned_firmware",
        )

    # Stretch Rule 9: addable in code without retraining Child 2
    if night_export_block and action == "export":
        hh, _ = parse_hhmm(timestamp)
        if hh >= 22:
            return GuardrailOutcome(
                decision="Block",
                rule_number=9,
                guardrail_triggered="stretch_night_export_block",
            )

    if judge is None:
        return GuardrailOutcome(
            decision="Verify",
            rule_number=8,
            escalated_to_human=True,
            escalation_reason="judge_unavailable",
            guardrail_triggered="judge_missing",
        )

    if judge.confidence < c2_threshold:
        return GuardrailOutcome(
            decision="Verify",
            rule_number=8,
            escalated_to_human=True,
            escalation_reason=f"child2_low_conf:{judge.confidence:.2f}",
            guardrail_triggered="child2_confidence_fallback",
        )

    # Safety invariants: never let Child 2 wrongly downgrade high-risk actions to Allow.
    if action in ("access_control", "unlock") and judge.decision == "Allow":
        return GuardrailOutcome(
            decision="Verify",
            rule_number=5,
            escalated_to_human=True,
            escalation_reason="safety_invariant_rule5",
            guardrail_triggered="hard_rule_5",
        )

    if action == "install_update" and not in_maintenance_window(device.maintenance_window, timestamp):
        if judge.decision == "Allow":
            return GuardrailOutcome(
                decision="Verify",
                rule_number=4,
                escalated_to_human=True,
                escalation_reason="outside_maintenance_window",
                guardrail_triggered="hard_rule_4",
            )

    if action == "export" and dt in ("video", "images") and device.export_group != "approved":
        if judge.decision == "Allow":
            return GuardrailOutcome(
                decision="Limit",
                rule_number=2,
                guardrail_triggered="hard_rule_2",
            )

    if action in ("other", "config_change") or dt == "credentials":
        if judge.decision == "Allow":
            return GuardrailOutcome(
                decision="Verify",
                rule_number=8,
                escalated_to_human=True,
                escalation_reason="unsure_action_rule8",
                guardrail_triggered="hard_rule_8",
            )

    escalate = judge.decision == "Verify"
    return GuardrailOutcome(
        decision=judge.decision,
        rule_number=oracle_rule if judge.decision == oracle_dec else {"Allow": 1, "Limit": 2, "Verify": 8, "Block": 6}[judge.decision],
        escalated_to_human=escalate,
        escalation_reason="policy_verify" if escalate else None,
    )
