#!/usr/bin/env python3
"""Prepare rubric-isolated Branch-SFT data (ShareGPT format for LLaMA-Factory).

Unpacks each multi-rubric VideoFeedback2 SFT record into three single-rubric
training instances (visual quality, text-to-video alignment, physical/common-sense
consistency). The resulting dataset is shared by both Qwen2.5-VL-7B and
Qwen3.5-9B Branch-SFT training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from videoprr.prompts import (  # noqa: E402
    CANONICAL_ORDER,
    branch_prompt,
    branch_response,
    parse_sft_source,
    rule_extract_blocks,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_structured_blocks(structured_jsonl: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    with structured_jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            records[int(rec["index"])] = rec
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to VideoFeedback2 data_27k_train_SFT.json",
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        required=True,
        help="Directory containing training video files (symlinked as <output-dir>/videos)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./data/branch_sft"),
        help="Output directory for data_27k_train_SFT_branch.json and dataset_info.json",
    )
    parser.add_argument(
        "--structured-jsonl",
        type=Path,
        default=None,
        help="Optional pre-extracted structured rationale JSONL (falls back to rule-based extraction)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_data = json.loads(args.source.read_text(encoding="utf-8"))
    if args.limit is not None:
        source_data = source_data[: args.limit]

    structured = load_structured_blocks(args.structured_jsonl) if args.structured_jsonl else {}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    videos_link = args.output_dir / "videos"
    if not videos_link.exists() and not videos_link.is_symlink():
        videos_link.symlink_to(args.video_dir.resolve(), target_is_directory=True)

    branch_path = args.output_dir / "data_27k_train_SFT_branch.json"
    dataset_info_path = args.output_dir / "dataset_info.json"
    report_path = args.output_dir / "build_report.json"
    if not args.overwrite and branch_path.exists():
        raise FileExistsError(f"{branch_path} already exists; pass --overwrite to rebuild")

    branch_data: list[dict[str, Any]] = []
    skipped = 0

    for index, item in enumerate(source_data):
        source = parse_sft_source(item, index)
        if index in structured:
            blocks = structured[index]["blocks"]
        else:
            blocks, _reason = rule_extract_blocks(source)
            if blocks is None:
                skipped += 1
                continue

        for dimension in CANONICAL_ORDER:
            branch_data.append(
                {
                    "sample_id": source["sample_id"],
                    "dimension": dimension,
                    "score": source["scores"][dimension],
                    "conversations": [
                        {"from": "human", "value": branch_prompt(source["user"], dimension)},
                        {
                            "from": "gpt",
                            "value": branch_response(
                                blocks[dimension], source["scores"][dimension], dimension
                            ),
                        },
                    ],
                    "videos": copy.deepcopy(source["videos"]),
                }
            )

    branch_path.write_text(json.dumps(branch_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    dataset_info = {
        "videoscore2_branch_sft": {
            "file_name": branch_path.name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "videos": "videos"},
        }
    }
    dataset_info_path.write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "source_records": len(source_data),
        "skipped_records": skipped,
        "branch_records": len(branch_data),
        "branch_sha256": sha256_file(branch_path),
        "status": "pass",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
