"""Measure p50, p95, and mean latency per child and end-to-end across 100 requests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np

from gen.common import DATA, read_jsonl


def stats(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=float)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    rows = read_jsonl(DATA / "generated" / "test.jsonl")[: args.n]
    client = httpx.Client(timeout=30.0)

    # Warmup
    client.post(f"{args.url}/decide", json={"text": rows[0]["text"], "timestamp": "12:00"}).raise_for_status()

    buckets: dict[str, list[float]] = {k: [] for k in ["prefilter", "parse", "judge", "record", "total"]}
    for r in rows:
        resp = client.post(
            f"{args.url}/decide",
            json={"text": r["text"], "timestamp": r.get("timestamp", "12:00"), "mode": "guardrailed"},
        )
        resp.raise_for_status()
        lat = resp.json()["latencies_ms"]
        for k in buckets:
            buckets[k].append(float(lat[k]))

    report = {"n_requests": len(rows), **{k: stats(v) for k, v in buckets.items()}}
    out_path = Path("eval/results/latency.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
