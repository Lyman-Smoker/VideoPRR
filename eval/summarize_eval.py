#!/usr/bin/env python3
"""Summarize dimension-local Branch-SFT evaluation shards."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


DIMENSIONS = ("visual", "alignment", "physics")


def mean(values):
    return round(statistics.mean(values), 6) if values else None


def pearson(xs, ys):
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    denominator = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    if denominator == 0:
        return None
    return 100.0 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denominator


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in range(start, end):
            result[order[index]] = rank
        start = end
    return result


def metrics(records, field):
    result = {}
    for dimension in DIMENSIONS:
        pairs = [
            (float(record[field]), float(record["ground_truth"]))
            for record in records
            if record["dimension"] == dimension and record.get(field) is not None
        ]
        predictions = [x for x, _ in pairs]
        labels = [y for _, y in pairs]
        rounded = [round(x) for x in predictions]
        result[dimension] = {
            "count": len(pairs),
            "accuracy": mean([100.0 * (x == y) for x, y in zip(rounded, labels)]),
            "relaxed_accuracy": mean([100.0 * (abs(x - y) <= 1) for x, y in zip(rounded, labels)]),
            "mae": mean([abs(x - y) for x, y in zip(predictions, labels)]),
            "plcc": pearson(predictions, labels),
            "spcc": pearson(ranks(predictions), ranks(labels)),
        }
    result["macro"] = {
        key: mean([result[dimension][key] for dimension in DIMENSIONS if result[dimension][key] is not None])
        for key in ("accuracy", "relaxed_accuracy", "mae", "plcc", "spcc")
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    by_key = {}
    for path in sorted(args.input_dir.glob("shard_*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (record["sample_id"], record["dimension"], record["inference_seed"])
                by_key[key] = record
    records = list(by_key.values())
    successful = [record for record in records if record.get("status") == "success"]
    result = {
        "record_count": len(records),
        "successful_count": len(successful),
        "error_count": len(records) - len(successful),
        "sample_count": len({record["sample_id"] for record in records}),
        "complete_sample_count": sum(
            all(any(r["sample_id"] == sample and r["dimension"] == d and r.get("status") == "success" for r in records) for d in DIMENSIONS)
            for sample in {record["sample_id"] for record in records}
        ),
        "hard_score_metrics": metrics(successful, "hard_score"),
        "float_score_metrics": metrics(successful, "float_score"),
        "mean_output_tokens": mean([record["output_tokens"] for record in successful]),
        "mean_latency_seconds": mean([record["elapsed_seconds"] for record in successful]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

