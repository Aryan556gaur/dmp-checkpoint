"""Child 3 (Record): Offline flan-t5-small audit writer + deterministic rule-citation guard."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from gen.common import RULES, child3_input
from schemas.models import AuditRecord, RecordRequest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_DIR = Path(os.environ.get("CHILD3_MODEL_DIR", "/models/child3_t5"))

app = FastAPI(title="DMP Child 3 - Record", version="1.0.0")
_state: dict[str, Any] = {"model": None, "tokenizer": None}


def _load_model() -> None:
    if _state["model"] is not None:
        return
    if not MODEL_DIR.exists():
        return
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR), local_files_only=True)
    mdl.eval()
    _state.update({"model": mdl, "tokenizer": tok})


@app.on_event("startup")
def startup_event() -> None:
    if os.environ.get("LAZY_LOAD", "0") != "1":
        _load_model()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "loaded": _state["model"] is not None, "model_dir": str(MODEL_DIR)}


@app.post("/record", response_model=AuditRecord)
def record_endpoint(req: RecordRequest) -> AuditRecord:
    _load_model()
    target = req.intent.target if req.intent else "unknown"
    action = req.intent.action if req.intent else "other"

    if _state["model"] is None:
        return AuditRecord(
            decision=req.decision,
            rule_number=req.rule_number,
            reason=f"Rule {req.rule_number}: {RULES[req.rule_number]}",
            confidence=0.95,
            target=target,
            action=action,
        )

    tok = _state["tokenizer"]
    mdl = _state["model"]
    src = child3_input(req.request_text, req.decision, target, action)
    enc = tok(src, return_tensors="pt", truncation=True, max_length=160)
    with torch.no_grad():
        gen = mdl.generate(
            **enc,
            max_new_tokens=48,
            return_dict_in_generate=True,
            output_scores=True,
        )
    text = tok.decode(gen.sequences[0], skip_special_tokens=True).strip()
    step_lps = [torch.log_softmax(s.float(), dim=-1) for s in gen.scores]
    dec_ids = gen.sequences[0, 1:]
    valid_lp = [
        float(step_lps[i][0, int(dec_ids[i].item())].item())
        for i in range(min(len(step_lps), dec_ids.shape[0]))
        if int(dec_ids[i].item()) != tok.pad_token_id
    ]
    conf = math.exp(sum(valid_lp) / len(valid_lp)) if valid_lp else 0.7
    conf = max(0.0, min(1.0, float(conf)))

    m = re.search(r"rule\s*(\d+)", text, flags=re.IGNORECASE)
    cited_rule = int(m.group(1)) if m else None
    if cited_rule != req.rule_number or not text:
        # Preserve deterministic rule citation when T5 disagrees or cites invalid rule.
        reason = f"Rule {req.rule_number}: {RULES[req.rule_number]}"
        conf = min(conf, 0.75)
    else:
        reason = text

    return AuditRecord(
        decision=req.decision,
        rule_number=req.rule_number,
        reason=reason,
        confidence=round(conf, 4),
        target=target,
        action=action,
    )
