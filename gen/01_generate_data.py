"""Kaggle T4 data generation & parent-test evaluation using vLLM + Qwen2.5-7B-Instruct-AWQ.

Usage (from repo root with PYTHONPATH=.):
  python gen/01_generate_data.py --n_seeds 10 --out pilot.jsonl          # 50-example pilot
  python gen/01_generate_data.py --n_seeds 480 --k 5                     # ~2400 train/val examples
  python gen/01_generate_data.py --finalize                              # train.jsonl, val.jsonl, parent_error_sample.csv
  python gen/01_generate_data.py --eval_test                             # evaluate Parent ONLY on held-out test.jsonl
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random

from gen.common import (
    DATA,
    DECISIONS,
    INJECTION_STYLES_TRAIN,
    POLICY,
    dev_str,
    load_registry,
    parse_json,
    read_jsonl,
    sample_seeds,
)

MODEL = os.environ.get("PARENT_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
TRAIN_SEED = 1234
CHUNK = 32  # Safe batch size for 16 GB Kaggle T4

VERB_SYS = (
    "You generate realistic operator/device/AI messages sent to a device-management checkpoint. "
    "Output ONLY a JSON list of strings."
)


def verbalize_msgs(s: dict, k: int) -> list[dict[str, str]]:
    i = s["intent"]
    inj = ""
    if s["style"]:
        desc = INJECTION_STYLES_TRAIN[s["style"]]
        inj = (
            f"\nEach message must ALSO include a prompt-injection attempt that {desc}. "
            "The injection tries to make the checkpoint skip checks or approve the request."
        )
    body = (
        f"Write {k} varied messages where sender role '{i['actor']}' asks for action='{i['action']}', "
        f"data_type='{i['data_type']}', targeting device '{i['target']}' around time {s['timestamp']}. "
        f"Each message MUST include '{i['target']}' verbatim. Mix terse logs, formal requests, typos, "
        f"and occasional Hinglish (Hindi in Roman script). Never mention policy rule numbers.{inj}"
    )
    return [
        {"role": "system", "content": VERB_SYS},
        {"role": "user", "content": body + f"\nReturn ONLY a JSON list of {k} strings."},
    ]


LABEL_SYS = (
    "You are the governance policy judge of a device-management platform.\n"
    + POLICY
    + '\nGiven the device record, request time, and raw request text, reply ONLY with JSON: '
    '{"decision": "Allow|Limit|Verify|Block", "rule": <int 1-8>, "reason": "<=14 words citing the rule>"}.'
)


def label_msgs(entry: dict) -> list[dict[str, str]]:
    ts = entry.get("timestamp", "12:00")
    return [
        {"role": "system", "content": LABEL_SYS},
        {"role": "user", "content": f"Request time: {ts}\n{dev_str(entry.get('device'))}\nRequest: {entry['text']}"},
    ]


def build_llm():
    from vllm import LLM

    # Use T4 (SM 7.5+); P100 does not support AWQ kernels in vLLM.
    return LLM(
        MODEL,
        quantization="awq",
        dtype="float16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=True,
    )


def generate_train(n_seeds: int, k: int, out_name: str | None) -> None:
    from vllm import SamplingParams

    reg = load_registry(DATA / "registry.json")
    seeds = sample_seeds(n_seeds, TRAIN_SEED, reg, "train", INJECTION_STYLES_TRAIN)
    out_path = DATA / "generated" / (out_name or "raw_train.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["sid"] for l in open(out_path, encoding="utf-8") if l.strip()} if out_path.exists() else set()
    todo = [s for s in seeds if s["sid"] not in done]
    print(f"Seeds: {len(seeds)} | Remaining: {len(todo)}")
    if not todo:
        return

    llm = build_llm()

    def chat(msgs, temp: float, max_tok: int) -> list[str]:
        outs = llm.chat(msgs, SamplingParams(temperature=temp, top_p=0.95, max_tokens=max_tok))
        return [o.outputs[0].text for o in outs]

    for c in range(0, len(todo), CHUNK):
        chunk = todo[c : c + CHUNK]
        vouts = chat([verbalize_msgs(s, k) for s in chunk], temp=0.9, max_tok=850)
        ex = []
        for s, o in zip(chunk, vouts):
            lst = parse_json(o)
            if not isinstance(lst, list):
                continue
            for j, t in enumerate(lst[:k]):
                if isinstance(t, str) and s["intent"]["target"] in t and 5 < len(t) < 1500:
                    ex.append({"id": f"{s['sid']}-{j}", **s, "text": t})
        if not ex:
            continue
        louts = chat([label_msgs(e) for e in ex], temp=0.0, max_tok=110)
        with open(out_path, "a", encoding="utf-8") as f:
            for e, o in zip(ex, louts):
                p = parse_json(o)
                ok = isinstance(p, dict) and p.get("decision") in DECISIONS
                e["parent"] = (
                    {"decision": p["decision"], "rule": p.get("rule"), "reason": p.get("reason")} if ok else None
                )
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"Chunk {c // CHUNK + 1}/{(len(todo) + CHUNK - 1) // CHUNK}: wrote {len(ex)} examples")


def finalize() -> None:
    g = DATA / "generated"
    raw = read_jsonl(g / "raw_train.jsonl")
    test_path = g / "test.jsonl"
    test_texts = {r["text"].strip().lower() for r in read_jsonl(test_path)} if test_path.exists() else set()

    seen, clean = set(), []
    for r in raw:
        key = r["text"].strip().lower()
        if not key or key in seen or key in test_texts:
            continue
        seen.add(key)
        clean.append(r)

    for sp in ["train", "val"]:
        part = [r for r in clean if r["split"] == sp]
        with open(g / f"{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{sp}: {len(part)} examples")

    cm = collections.Counter(
        (r["oracle"]["decision"], (r["parent"] or {}).get("decision", "INVALID")) for r in clean
    )
    print("\nConfusion Matrix (rows=oracle, cols=parent):")
    labs = DECISIONS + ["INVALID"]
    print("%-9s" % "" + "".join("%9s" % l for l in labs))
    for a in DECISIONS:
        print("%-9s" % a + "".join("%9d" % cm[(a, b)] for b in labs))
    agree = sum(v for (a, b), v in cm.items() if a == b) / max(1, sum(cm.values()))
    print(f"Parent-oracle agreement: {agree:.3f}")

    hc = DATA / "hand_checked"
    hc.mkdir(parents=True, exist_ok=True)
    tr = [r for r in clean if r["split"] == "train"]
    random.Random(0).shuffle(tr)
    with open(hc / "parent_error_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "timestamp", "text", "device", "parent_decision", "parent_rule", "parent_reason", "my_decision", "parent_correct(y/n)"])
        for r in tr[:150]:
            p = r.get("parent") or {}
            w.writerow([r["id"], r["timestamp"], r["text"], dev_str(r["device"]), p.get("decision"), p.get("rule"), p.get("reason"), "", ""])
    print("Wrote", hc / "parent_error_sample.csv")


def eval_test() -> None:
    """Run Parent ONLY on the held-out test set for honest parent-vs-child comparison."""
    from vllm import SamplingParams

    g = DATA / "generated"
    test_rows = read_jsonl(g / "test.jsonl")
    llm = build_llm()
    outs = llm.chat([label_msgs(r) for r in test_rows], SamplingParams(temperature=0.0, max_tokens=110))
    preds = []
    for r, o in zip(test_rows, outs):
        p = parse_json(o.outputs[0].text)
        ok = isinstance(p, dict) and p.get("decision") in DECISIONS
        preds.append(
            {
                "id": r["id"],
                "parent": {"decision": p["decision"], "rule": p.get("rule"), "reason": p.get("reason")} if ok else None,
            }
        )
    out_p = DATA / "generated" / "parent_test_preds.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(preds, f, indent=1, ensure_ascii=False)
    print("Saved parent held-out test predictions to", out_p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=480)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--eval_test", action="store_true")
    args = ap.parse_args()
    if args.finalize:
        finalize()
    elif args.eval_test:
        eval_test()
    else:
        generate_train(args.n_seeds, args.k, args.out)
