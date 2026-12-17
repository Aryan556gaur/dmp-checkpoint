# What I Would Do With 3 More Months (and What I Would Not Ship Yet)

## What I Would Build With 3 More Months
1. **Multilingual & Adversarial Red-Teaming Expansion:** Expand training and evaluation beyond English/Hinglish into Unicode homoglyphs, split-payload multi-turn attacks, and automated adversarial fuzzing against Child 1 and Child 2.
2. **Conformal / Out-of-Distribution Detection:** Replace simple max-softmax temperature scaling on Child 2 with conformal prediction sets or Mahalanobis distance on embeddings so novel device types and unseen request patterns reliably trigger `Verify`.
3. **Active Learning Loop from Human Queue:** Turn `data/human_queue.jsonl` resolutions into periodic offline distillation batches reviewed by operators and re-verified by the parent model.
4. **Hardware-Specific Runtime Optimization:** Export Child 2 and Child 3 to INT8 ONNX Runtime alongside GGUF `Q4_K_M` Child 1 to cut CPU memory footprint under 600 MB total and push p95 end-to-end latency below 150 ms.
5. **Signed Audit Trail & RBAC:** Cryptographically sign each `AuditRecord` (hash chain) and bind `actor` identity to verified mTLS/JWT caller tokens instead of trusting free-text role claims.

## What I Would Not Ship Yet
* **Unattended `Allow` on `install_update` or `access_control`:** Until human-queue calibration is validated on real production logs, physical unlock, access-control, and firmware actions should never bypass deterministic guardrails or human approval.
* **Pure-Model Mode in Production:** Our ablation shows why hard safety rules (unknown device, unsigned firmware, override flags) are mandatory around small distilled classifiers—removing guardrails leaves tail risks on novel injection styles.
* **Unverified Actor Identity:** Currently `actor` is parsed from untrusted request text; in production, caller identity must come from authenticated session metadata before applying Rule 1 ("own status").
