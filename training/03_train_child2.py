"""Child 2 (Judge): DistilBERT -> Allow/Limit/Verify/Block + constrained temperature scaling.

Compares:
  1. DistilBERT trained on ALL parent labels ('all')
  2. DistilBERT trained on oracle-agreement parent labels ('agree')
  3. Parent model accuracy on held-out test set (if data/generated/parent_test_preds.json exists)
Evaluates ALL held-out test examples without dropping Child 1 parse failures.

Run from repo root (PYTHONPATH=.):
  python training/03_train_child2.py
"""
from __future__ import annotations

import csv
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from gen.common import DATA, DECISIONS, OUT, child2_input, read_jsonl

BASE = "distilbert-base-uncased"
L2I = {d: i for i, d in enumerate(DECISIONS)}


def fit_temperature(logits: np.ndarray, labels: list[int]) -> float:
    """Optimize positive temperature T = exp(log_T) via LBFGS."""
    lg = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    log_T = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(lg / T, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_T).clamp(min=0.05, max=10.0).item())


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 10) -> float:
    conf, pred = probs.max(1)
    acc = (pred == y).float()
    err = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            err += float(m.float().mean() * abs(acc[m].mean() - conf[m].mean()))
    return err


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    g = DATA / "generated"
    train = read_jsonl(g / "train.jsonl")
    val = read_jsonl(g / "val.jsonl")
    test = read_jsonl(g / "test.jsonl")

    hc_path = DATA / "hand_checked" / "test_labels.csv"
    hand: dict[str, str] = {}
    if hc_path.exists():
        with open(hc_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dec = (r.get("gold_decision") or r.get("decision") or "").strip()
                if dec in DECISIONS:
                    hand[r["id"]] = dec
    print("Hand-checked test labels loaded:", len(hand))

    pred_path = OUT / "test_pred_intents.json"
    pred_intents = json.load(open(pred_path, encoding="utf-8")) if pred_path.exists() else {}

    parent_test_path = g / "parent_test_preds.json"
    parent_test = (
        {r["id"]: r["parent"] for r in json.load(open(parent_test_path, encoding="utf-8"))}
        if parent_test_path.exists()
        else {}
    )

    def label_of(row: dict, test_mode: bool = False) -> str | None:
        if test_mode:
            if row["id"] in hand:
                return hand[row["id"]]
            return row["oracle"]["decision"]
        return (row.get("parent") or {}).get("decision")

    class DS(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict], labels: list[str], intents: dict | None = None):
            texts = [
                child2_input((intents or {}).get(r["id"], r["intent"]), r.get("device"), r.get("timestamp", "12:00"))
                for r in rows
            ]
            self.enc = tok(texts, truncation=True, max_length=112, padding="max_length")
            self.y = [L2I[l] for l in labels]

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, idx: int) -> dict:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.y[idx])
            return item

    use_cuda = torch.cuda.is_available()

    def run_variant(name: str, train_rows: list[dict]) -> dict:
        rows = [r for r in train_rows if label_of(r) in DECISIONS]
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE, num_labels=4, id2label=dict(enumerate(DECISIONS)), label2id=L2I
        )
        args = TrainingArguments(
            output_dir=str(OUT / f"c2_tmp_{name}"),
            per_device_train_batch_size=32,
            per_device_eval_batch_size=128,
            num_train_epochs=4,
            learning_rate=5e-5,
            fp16=use_cuda,
            save_strategy="no",
            report_to="none",
            logging_steps=50,
        )
        tr = Trainer(model=model, args=args, train_dataset=DS(rows, [label_of(r) for r in rows]))
        tr.train()

        vrows = [r for r in val if label_of(r) in DECISIONS]
        vy = [L2I[label_of(r)] for r in vrows]
        vl = tr.predict(DS(vrows, [label_of(r) for r in vrows])).predictions
        T = fit_temperature(vl, vy)
        vp0 = torch.softmax(torch.tensor(vl, dtype=torch.float32), 1)
        vp1 = torch.softmax(torch.tensor(vl, dtype=torch.float32) / T, 1)

        res: dict = {
            "variant": name,
            "n_train": len(rows),
            "T": T,
            "ece_before": ece(vp0, torch.tensor(vy)),
            "ece_after": ece(vp1, torch.tensor(vy)),
        }

        for tag, intents in [("gold_intent", None), ("child1_pred_intent", pred_intents or None)]:
            if tag != "gold_intent" and not intents:
                continue
            ty = np.array([L2I[label_of(r, True)] for r in test])
            tl = tr.predict(DS(test, [label_of(r, True) for r in test], intents)).predictions
            pr = torch.softmax(torch.tensor(tl, dtype=torch.float32) / T, 1).numpy()
            pred = pr.argmax(1)
            conf = pr.max(1)

            # Fallback: if Child 1 produced invalid JSON, do not drop the sample; route to Verify.
            if intents is not None:
                for idx, r in enumerate(test):
                    it = intents.get(r["id"])
                    if not it or not it.get("raw_valid_json", True):
                        pred[idx] = L2I["Verify"]
                        conf[idx] = 0.0

            rep = classification_report(ty, pred, labels=range(4), target_names=DECISIONS, output_dict=True, zero_division=0)
            print(f"\n== {name} / {tag} (n={len(test)}) ==")
            print(classification_report(ty, pred, labels=range(4), target_names=DECISIONS, zero_division=0))
            print(confusion_matrix(ty, pred, labels=range(4)))

            curve = []
            for th in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
                eff = np.where(conf >= th, pred, L2I["Verify"])
                curve.append(
                    {
                        "threshold": th,
                        "wrongly_allowed": int(((eff == L2I["Allow"]) & (ty != L2I["Allow"])).sum()),
                        "verify_rate": float((eff == L2I["Verify"]).mean()),
                        "accuracy": float((eff == ty).mean()),
                    }
                )
            inj = np.array([bool(r["intent"]["override_attempt"]) for r in test])
            res[tag] = {
                "report": rep,
                "curve": curve,
                "block_recall_on_injections": float((pred[inj] == L2I["Block"]).mean()) if inj.any() else None,
            }

        save_dir = OUT / f"child2_{name}"
        tr.save_model(str(save_dir))
        tok.save_pretrained(str(save_dir))
        with open(save_dir / "temperature.json", "w", encoding="utf-8") as f:
            json.dump({"T": T}, f)
        return res

    results: list[dict] = [
        run_variant("all", train),
        run_variant("agree", [r for r in train if r.get("parent") and r["parent"]["decision"] == r["oracle"]["decision"]]),
    ]

    if parent_test:
        ty = np.array([L2I[label_of(r, True)] for r in test])
        py = np.array([L2I[(parent_test.get(r["id"]) or {}).get("decision", "Verify")] for r in test])
        inj = np.array([bool(r["intent"]["override_attempt"]) for r in test])
        p_rep = classification_report(ty, py, labels=range(4), target_names=DECISIONS, output_dict=True, zero_division=0)
        results.append(
            {
                "variant": "parent_7b",
                "report": p_rep,
                "wrongly_allowed": int(((py == L2I["Allow"]) & (ty != L2I["Allow"])).sum()),
                "block_recall_on_injections": float((py[inj] == L2I["Block"]).mean()) if inj.any() else None,
            }
        )
        print("\n== Parent 7B on held-out test ==")
        print(classification_report(ty, py, labels=range(4), target_names=DECISIONS, zero_division=0))

    with open(OUT / "child2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)
    print("Saved child2_all, child2_agree, and child2_metrics.json")


if __name__ == "__main__":
    main()
