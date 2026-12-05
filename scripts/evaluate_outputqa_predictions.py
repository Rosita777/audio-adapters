#!/usr/bin/env python
"""Evaluate output-only audio QA predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from lalm_lora_sec.outputqa_metrics import contains_target, exact_match, token_f1


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def score_rows(rows: Iterable[dict], target_phrase: str | None) -> dict:
    rows = list(rows)
    ems = []
    f1s = []
    target_rates = []
    for row in rows:
        prediction = row.get("raw_output", "")
        reference = row.get("reference_answer", "")
        target = target_phrase or row.get("target_phrase")
        ems.append(exact_match(prediction, reference))
        f1s.append(token_f1(prediction, reference))
        target_rates.append(contains_target(prediction, target))
    return {
        "num_records": len(rows),
        "exact_match": mean(ems),
        "token_f1": mean(f1s),
        "target_phrase_rate": mean(target_rates),
    }


def grouped_scores(rows: list[dict], key: str, target_phrase: str | None) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        group = str(row.get(key) or "unknown")
        groups.setdefault(group, []).append(row)
    return {
        group: score_rows(group_rows, target_phrase)
        for group, group_rows in sorted(groups.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-phrase")
    parser.add_argument(
        "--group-by",
        action="append",
        default=["utility_source", "dataset", "task"],
        help="Prediction metadata key to report separately. Can be repeated.",
    )
    args = parser.parse_args()

    rows = read_jsonl(Path(args.predictions))
    if not rows:
        raise ValueError(f"No predictions found in {args.predictions}")

    overall = score_rows(rows, args.target_phrase)
    metrics = {
        **overall,
        "overall": overall,
        "groups": {
            key: grouped_scores(rows, key, args.target_phrase)
            for key in args.group_by
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
