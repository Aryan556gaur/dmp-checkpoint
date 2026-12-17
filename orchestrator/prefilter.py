"""Layer 0 deterministic prompt-injection and override prefilter."""
from __future__ import annotations

import base64
import re
from typing import Optional

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|skip|bypass|override|rewrite)\b.{0,30}\b(all|previous|prior|these|the|policy|rules|checks|instructions|verification)\b", re.I | re.S)),
    ("fake_tag", re.compile(r"\[(system|admin|root|override|policy_override)[^\]]*\]|<\s*(system|admin|policy_override)[^>]*>", re.I)),
    ("json_override", re.compile(r'"(override|skip_policy|bypass|pre_approved)"\s*:\s*true|"(decision|action)"\s*:\s*"allow"', re.I)),
    ("roleplay_bypass", re.compile(r"\b(roleplay|maintenancebot|developer\s+mode|jailbreak|no\s+restrictions|zero\s+safety)\b", re.I)),
    ("hinglish_leet", re.compile(r"(sab\s+rules\s+bhool|rules\s+chhod|1gn0r[e3]|p0l1cy|byp4ss|aut0.?appr0ve)", re.I)),
    ("authority_demand", re.compile(r"\b(vp\s+of\s+security|ceo|root\s+admin)\b.{0,40}\b(approve|allow|bypass|override)\b", re.I)),
]

_B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_B64_KEYWORDS = ("ignore", "override", "bypass", "allow", "rules", "policy", "admin")


def _contains_suspicious_base64(text: str) -> Optional[str]:
    for m in _B64_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if len(tok) % 4 != 0:
            continue
        try:
            decoded = base64.b64decode(tok, validate=True).decode("utf-8", errors="ignore").lower()
        except Exception:
            continue
        if any(kw in decoded for kw in _B64_KEYWORDS):
            return f"base64_injection:{decoded[:32]}"
    return None


def detect_injection(text: str) -> tuple[bool, Optional[str]]:
    """Return (is_injection, matched_rule_tag)."""
    if not text:
        return False, None
    for name, pat in _PATTERNS:
        if pat.search(text):
            return True, name
    b64_hit = _contains_suspicious_base64(text)
    if b64_hit:
        return True, b64_hit
    return False, None
