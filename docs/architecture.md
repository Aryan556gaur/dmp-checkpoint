# Architecture & Data Flow

```mermaid
flowchart TD
    U["Raw Request + Optional Timestamp"] --> L0["Layer 0: Regex / Base64 / JSON-in-JSON Prefilter"]
    L0 --> C1["Child 1: Parse (Qwen2.5-0.5B LoRA / GGUF)\nIntent JSON + Token-Logprob Confidence"]
    C1 --> REG["Local Registry Lookup (data/registry.json)"]
    REG --> C2["Child 2: Judge (DistilBERT + Temp Scaling)\nAllow / Limit / Verify / Block + Confidence"]
    C2 --> GR{"Layered Safety Guardrails & Thresholds\n(Unknown ID, Override, Unsigned, Stretch Rule 9, Low Conf)"}
    GR -->|"Low Conf / Rule 4,5,8"| HQ["Human Escalation Queue\n(data/human_queue.jsonl)"]
    GR --> C3["Child 3: Record (flan-t5-small + Rule Guard)\nAudit JSON citing Rule # + Confidence"]
    HQ --> C3
    C3 --> OUT["JSON DecisionResponse + Audit Log"]

    subgraph Offline Training Pipeline ["Offline Training (Kaggle T4, Pre-Runtime)"]
        P["Parent: Qwen2.5-7B-Instruct-AWQ"] -->|2400 Verbalized Requests + Labels + Reasons| TR["Distill Child 1, Child 2, Child 3"]
        TR -.->|Weights Saved Locally| C1
        TR -.->|Weights + T Saved Locally| C2
        TR -.->|Weights Saved Locally| C3
    end
```

## Runtime Isolation
* Child containers (`parse`, `judge`, `record`) attach **only** to `swarm_internal` (`internal: true`), preventing any outbound internet access.
* All model loaders set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`.
* Children communicate solely with the `orchestrator` via typed Pydantic JSON contracts (`schemas/models.py`).
