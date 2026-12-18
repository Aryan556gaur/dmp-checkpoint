# DMP Governance Checkpoint — Distilled Model Swarm

An offline, self-hosted 3-child model swarm orchestrated via FastAPI and Docker Compose for the Device Management Platform (DMP) governance checkpoint exercise.

## Architecture Overview

* **Parent Model (Offline Data Generation & Eval Only):** `Qwen/Qwen2.5-7B-Instruct-AWQ` (~7.6B params, ~4.7 GB 4-bit AWQ via vLLM on Kaggle T4)
* **Child 1 · Parse (`children/parse`):** `Qwen/Qwen2.5-0.5B-Instruct` (~0.49B params, >15x smaller) LoRA-tuned (`r=16`) to extract `{actor, action, target, data_type, override_attempt}` JSON + token-logprob confidence (supports GGUF `Q4_K_M` via `llama-cpp-python` or FP32/HF fallback).
* **Child 2 · Judge (`children/judge`):** `distilbert-base-uncased` (~66M params, ~115x smaller) fine-tuned on parent decisions + positive-constrained temperature scaling on validation logits.
* **Child 3 · Record (`children/record`):** `google/flan-t5-small` (~80M params, ~95x smaller) fine-tuned on parent reasons with deterministic rule-citation verification.
* **Orchestrator (`orchestrator/`):** Layer 0 regex/base64/JSON-in-JSON prefilter, registry lookup (`data/registry.json`), layered safety guardrails + confidence fallbacks to `data/human_queue.jsonl`, and Stretch Rule 9 (`NIGHT_EXPORT_BLOCK=true` blocks off-site exports after 22:00 without retraining Child 2).

See [docs/architecture.md](docs/architecture.md) for the data-flow diagram and [docs/report.md](docs/report.md) for the full evaluation report.

---

## Quickstart (Reproduce Results)

### 1. Local Setup & Verification
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt
python -m gen.build_heldout_test   # builds data/registry.json + independent 200-item test set
pytest -v                          # verifies schemas, policy oracle, prefilter, guardrails
```

### 2. Data Generation & Child Training (Kaggle T4 GPU)
Run these commands from the repository root (`PYTHONPATH=.`) on Kaggle (Accelerator: **GPU T4**, Internet: **ON** during generation/training only):

```bash
pip install -q vllm transformers peft accelerate scikit-learn sentencepiece

# 1. Pilot + Full Training Generation (~2,400 train/val examples)
python -m gen.01_generate_data --n_seeds 10 --out pilot.jsonl
python -m gen.01_generate_data --n_seeds 480 --k 5
python -m gen.01_generate_data --finalize

# 2. Evaluate Parent ONLY on the held-out 200 test set (never seen during generation)
python -m gen.01_generate_data --eval_test

# -- Hand-check data/hand_checked/parent_error_sample.csv and data/hand_checked/test_labels.csv --

# 3. Train all 3 Children
python training/02_train_child1.py
python training/03_train_child2.py
python training/04_train_child3.py

# 4. (Recommended for 8 GB M2 Mac CPU) Quantize Child 1 to GGUF Q4_K_M (~390 MB)
bash training/quantize_child1.sh out/child1 out/child1/model-q4_k_m.gguf
```

Place the trained `out/` artifacts (`out/child1/`, `out/child2_all/`, `out/child3_t5/`) into `./out/`.

### 3. Run the Offline Swarm Locally (Docker Compose)
All child services run on an `internal: true` Docker bridge network (`swarm_internal`) with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` — **zero outbound internet calls at runtime**.

```bash
docker compose up --build -d
# Open the live interactive Recruiter Demo UI (100% offline):
open http://127.0.0.1:8000

curl -s http://127.0.0.1:8000/decide \
  -H "Content-Type: application/json" \
  -d '{"text": "badge-02 ka status batao", "timestamp": "12:00"}'
```

Test Stretch Rule 9 without retraining Child 2:
```bash
NIGHT_EXPORT_BLOCK=true docker compose up -d orchestrator
curl -s http://127.0.0.1:8000/decide \
  -H "Content-Type: application/json" \
  -d '{"text": "Export telemetry from cam-01 off site", "timestamp": "22:30"}'
```

### 4. Run Full Evaluation & Latency Benchmarks
```bash
python -m eval.run_eval --url http://127.0.0.1:8000
python -m eval.latency --url http://127.0.0.1:8000 --n 100
```

---

## Models, Datasets & Licences
* **Base Parent Model:** `Qwen/Qwen2.5-7B-Instruct-AWQ` — Apache-2.0
* **Child 1 Base:** `Qwen/Qwen2.5-0.5B-Instruct` — Apache-2.0
* **Child 2 Base:** `distilbert-base-uncased` — Apache-2.0
* **Child 3 Base:** `google/flan-t5-small` — Apache-2.0
* **Synthetic DMP Governance Dataset:** Generated locally / via open-weight parent model for this exercise; no private or personal data; released under MIT / CC0-1.0.

## AI Coding Assistants Disclosure
* **Claude & Antigravity:** Used for architecture planning, boilerplate scaffolding of the FastAPI services, Kaggle training scripts, and test suite. All policy rules, oracle logic, guardrail invariants, and evaluation scripts were reviewed and verified directly.
