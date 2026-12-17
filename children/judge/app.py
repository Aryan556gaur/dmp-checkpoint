"""Child 2 (Judge): Offline DistilBERT classifier + calibrated temperature scaling."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from gen.common import DECISIONS, child2_input
from schemas.models import JudgeOutput, JudgeRequest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_DIR = Path(os.environ.get("CHILD2_MODEL_DIR", "/models/child2_all"))

app = FastAPI(title="DMP Child 2 - Judge", version="1.0.0")
_state: dict[str, Any] = {"model": None, "tokenizer": None, "temperature": 1.0}


def _load_model() -> None:
    if _state["model"] is not None:
        return
    if not MODEL_DIR.exists():
        raise RuntimeError(f"Child 2 model directory not found: {MODEL_DIR}")
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", "4")))
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
    mdl.eval()
    temp_file = MODEL_DIR / "temperature.json"
    temp = 1.0
    if temp_file.exists():
        temp = float(json.loads(temp_file.read_text(encoding="utf-8")).get("T", 1.0))
    _state.update({"model": mdl, "tokenizer": tok, "temperature": max(0.05, temp)})


@app.on_event("startup")
def startup_event() -> None:
    if os.environ.get("LAZY_LOAD", "0") != "1":
        try:
            _load_model()
        except Exception:
            pass


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "loaded": _state["model"] is not None,
        "temperature": _state["temperature"],
        "model_dir": str(MODEL_DIR),
    }


@app.post("/judge", response_model=JudgeOutput)
def judge_endpoint(req: JudgeRequest) -> JudgeOutput:
    try:
        _load_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    dev_dict = req.device.model_dump() if req.device is not None else None
    text = child2_input(req.intent.model_dump(), dev_dict, timestamp=req.timestamp)

    tok = _state["tokenizer"]
    mdl = _state["model"]
    temp = _state["temperature"]

    enc = tok(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=112,
        padding="max_length",
        return_token_type_ids=False,
    )
    enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        logits = mdl(**enc).logits[0]
        probs = torch.softmax(logits / temp, dim=-1).tolist()

    prob_map = {dec: round(float(p), 4) for dec, p in zip(DECISIONS, probs)}
    best_idx = max(range(len(DECISIONS)), key=lambda i: probs[i])
    return JudgeOutput(
        decision=DECISIONS[best_idx],
        confidence=round(float(probs[best_idx]), 4),
        probabilities=prob_map,
    )
