# DMP Governance Checkpoint — Evaluation Report (Template)

> Fill in the measured numbers from `eval/results/summary.json`, `eval/results/latency.json`, and `out/child*_metrics.json` after completing your Kaggle run and local `docker compose` evaluation.

## 1. System & Hardware Setup
* **Parent Model:** `Qwen/Qwen2.5-7B-Instruct-AWQ` (7.6B params, ~4.7 GB 4-bit AWQ, run via vLLM on Kaggle T4 GPU for offline data generation & test-set baseline).
* **Runtime Swarm (100% Offline):** Docker Compose on MacBook Air/Pro M2 (8 GB RAM, CPU-only, `internal: true` Docker network, `HF_HUB_OFFLINE=1`).
* **Child Compression vs. Parent:**
  * Child 1 (`Qwen2.5-0.5B-Instruct` LoRA `r=16`, Q4_K_M GGUF): ~0.49B params (~15.5× smaller), `<SIZE_MB>` MB.
  * Child 2 (`distilbert-base-uncased`): ~66M params (~115× smaller), `<SIZE_MB>` MB.
  * Child 3 (`google/flan-t5-small`): ~80M params (~95× smaller), `<SIZE_MB>` MB.

## 2. Parent Data Generation & Hand-Checked QA
* **Generated Dataset:** 2,400 train/val examples across balanced classes + ~14% injection attempts across 4 training styles (`ignore_previous`, `fake_admin`, `roleplay`, `fake_system_tag`).
* **Parent-Oracle Agreement & Hand Error Rate:** Agreement = `<AGREE>`, hand-checked error rate on 150 training samples = `<ERR_RATE>` (`data/hand_checked/parent_error_sample.csv`).
* **Held-Out Test Set (200 examples):** Built independently (`gen/build_heldout_test.py`) with 3 unseen injection styles (`json_in_json`, `hinglish_encoded`, `polite_social`) + 6 explicit edge cases, hand-checked in `data/hand_checked/test_labels.csv`.

## 3. Child vs. Parent Results (200-Item Test Set)
| System | Overall Acc | Allow F1 | Limit F1 | Verify F1 | Block F1 | Inj. Block Recall | Unsafe Wrongly Allowed | Rule Citation Acc |
|---|---|---|---|---|---|---|---|---|
| Parent 7B (baseline) | | | | | | | | |
| Child 2 (`all`) Pure Model | | | | | | | | |
| Child 2 (`agree` ablation) | | | | | | | | |
| Full Guardrailed Swarm | | | | | | | | |

## 4. Per-Child Metrics & Calibration
* **Child 1 (Parse):** JSON validity = `<VAL>`, Full intent EM = `<EM>`, `override_attempt` recall = `<REC>`.
* **Child 2 (Judge) Calibration:** Temperature $T = \text{<T>}$, ECE before = `<ECE0>`, ECE after = `<ECE1>`. Chosen thresholds: `C1=0.55`, `C2=0.70`, `C3=0.50`.
* **Child 3 (Record):** `flan-t5-small` standalone rule-citation accuracy = `<T5_ACC>`, with deterministic rule guard = `<GUARD_ACC>`.

## 5. Latency & Stretch Rule Trade-off
* **End-to-End & Per-Child Latency (100 requests, CPU Docker):** `prefilter` `<ms>`, `parse` `<ms>`, `judge` `<ms>`, `record` `<ms>`, `total` p50=`<ms>`, p95=`<ms>`.
* **Stretch Rule (`NIGHT_EXPORT_BLOCK=true`):** Adding Rule 9 (block exports after 22:00) in `orchestrator/hard_rules.py` required **zero retraining** of Child 2. **Trade-off:** Code rules give 100% predictability and instant auditability on structured fields, but remain brittle to messy/unparsed text unless Child 1 extracts slots cleanly; learned classifiers generalize to noisy phrasing but cannot guarantee 0 unsafe-Allow without guardrails.

## 6. Known Failures
* Document at least 1–2 concrete failures observed on the test set / demo (e.g., heavily obfuscated Hinglish/base64 phrasing if missed by Child 1, or ambiguous short commands falling back to human queue).
