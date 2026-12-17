"""Child 3 (Record): flan-t5-small fine-tuned on Parent's reasons + rule citation check.

Trains:
  Input:  "decision: <D> | target: <id> | action: <act> | request: <raw text>"
  Target: "rule <N>: <parent's plain-English reason>"

Run from repo root (PYTHONPATH=.):
  python training/04_train_child3.py
"""
from __future__ import annotations

import json
import random
import re
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from gen.common import DATA, OUT, RULES, child3_input, read_jsonl

BASE = "google/flan-t5-small"


def build_pair(row: dict) -> tuple[str, str] | None:
    p = row.get("parent") or {}
    dec = p.get("decision")
    rule = p.get("rule")
    reason = (p.get("reason") or "").strip()
    if dec not in ("Allow", "Limit", "Verify", "Block"):
        return None
    if not isinstance(rule, int) or rule not in range(1, 9):
        return None
    if not reason:
        reason = RULES[rule]
    src = child3_input(row["text"], dec, row["intent"]["target"], row["intent"]["action"])
    tgt = f"rule {rule}: {reason}"
    return src, tgt


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = DATA / "generated"
    train = read_jsonl(g / "train.jsonl")
    test = read_jsonl(g / "test.jsonl")

    pairs = [p for r in train if (p := build_pair(r)) is not None]
    # Fallback if parent annotations weren't present (e.g. smoke test)
    if not pairs:
        pairs = [
            (
                child3_input(r["text"], r["oracle"]["decision"], r["intent"]["target"], r["intent"]["action"]),
                f"rule {r['oracle']['rule']}: {RULES[r['oracle']['rule']]}",
            )
            for r in train
        ]
    print(f"Training Child 3 (flan-t5-small) on {len(pairs)} parent reason examples")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for ep in range(4):
        random.shuffle(pairs)
        model.train()
        tot = 0.0
        for i in range(0, len(pairs), 32):
            batch = pairs[i : i + 32]
            x = tok([s for s, _ in batch], return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
            y = tok([t for _, t in batch], return_tensors="pt", padding=True, truncation=True, max_length=64).input_ids.to(
                device
            )
            y[y == tok.pad_token_id] = -100
            loss = model(**x, labels=y).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            tot += float(loss.item())
        print(f"Epoch {ep + 1}/4 | loss={tot / max(1, len(pairs) / 32):.4f}")

    model.eval()
    hit = 0
    samples: list[str] = []
    with torch.no_grad():
        for i in range(0, len(test), 32):
            batch = test[i : i + 32]
            srcs = [
                child3_input(r["text"], r["oracle"]["decision"], r["intent"]["target"], r["intent"]["action"])
                for r in batch
            ]
            x = tok(srcs, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
            out = tok.batch_decode(model.generate(**x, max_new_tokens=48), skip_special_tokens=True)
            for r, o in zip(batch, out):
                m = re.search(r"rule\s*(\d+)", o, flags=re.IGNORECASE)
                hit += int(bool(m) and int(m.group(1)) == r["oracle"]["rule"])
                if len(samples) < 5:
                    samples.append(o)

    t5_acc = hit / max(1, len(test))
    print(f"flan-t5-small rule-citation accuracy: {t5_acc:.3f}")
    print("Samples:", samples)

    save_dir = OUT / "child3_t5"
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    with open(OUT / "child3_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"n_train": len(pairs), "t5_rule_citation_acc": t5_acc}, f, indent=2)


if __name__ == "__main__":
    main()
