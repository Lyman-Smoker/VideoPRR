#!/usr/bin/env python3
"""Convert VideoFeedback2 RL JSON into three-branch Joint-GRPO manifest records.

The resulting manifest is shared by both Qwen2.5-VL-7B and Qwen3.5-9B Joint-GRPO training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from videoprr.joint_utils import (  # noqa: E402
    DIMENSIONS,
    build_branch_prompt,
    extract_generation_prompt,
    parse_rl_solution,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_records(source_rows: list[dict], video_root: Path) -> tuple[list[dict], dict]:
    occurrences: Counter[str] = Counter()
    problem_counts = Counter(row["problem_id"] for row in source_rows)
    records = []
    for source_row_index, row in enumerate(source_rows):
        if row.get("problem_type") != "video eval" or row.get("data_type") != "video":
            raise ValueError(
                f"Unsupported RL row {source_row_index}: {row.get('problem_type')}/{row.get('data_type')}"
            )
        problem_id = row["problem_id"]
        occurrence_index = occurrences[problem_id]
        occurrences[problem_id] += 1
        generation_prompt = extract_generation_prompt(row["problem"])
        labels = parse_rl_solution(row["solution"])
        video_name = Path(row["path"]).name
        video_path = video_root / video_name
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        record_id = f"{problem_id}__occurrence_{occurrence_index}"
        record = {
            "record_id": record_id,
            "source_row_index": source_row_index,
            "problem_id": problem_id,
            "occurrence_index": occurrence_index,
            "duplicate_count": problem_counts[problem_id],
            "path": row["path"],
            "video_name": video_name,
            "generation_prompt": generation_prompt,
            "label_visual": labels["visual"],
            "label_alignment": labels["alignment"],
            "label_physics": labels["physics"],
        }
        for dimension in DIMENSIONS:
            record[f"prompt_{dimension}"] = build_branch_prompt(generation_prompt, dimension)
        records.append(record)

    report = {
        "source_rows": len(source_rows),
        "joint_records": len(records),
        "unique_problem_ids": len(problem_counts),
        "all_dimensions": list(DIMENSIONS),
        "status": "pass",
    }
    return records, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to VideoFeedback2 data_27k_train_RL.json",
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        required=True,
        help="Directory containing training video files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./data/branch_grpo/data_27k_train_RL_joint_branch.json"),
        help="Output JSON path for Joint-GRPO manifest",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.overwrite and args.output.exists():
        raise FileExistsError(f"{args.output} exists; pass --overwrite to rebuild")

    source_rows = json.loads(args.source.read_text(encoding="utf-8"))
    if args.limit is not None:
        source_rows = source_rows[: args.limit]
    records, report = build_records(source_rows, args.video_root)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["output"] = str(args.output)
    report["output_sha256"] = sha256_file(args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
