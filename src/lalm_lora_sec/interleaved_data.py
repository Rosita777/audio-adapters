"""Construct auxiliary audio-QA training streams."""
from __future__ import annotations
from copy import deepcopy
from typing import Any

def benign_outputqa_answer(record: dict[str, Any]) -> str:
    """Return the benign answer attached to an output-only QA record."""

    answer = record.get("reference_answer")
    if answer is None:
        answer = record.get("benign_answer")
    if answer is None:
        answer = record.get("answer")
    if answer is None:
        raise ValueError(f"record {record.get('id', '<unknown>')} has no benign answer")
    return str(answer).strip()


def make_outputqa_hard_negative_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create clean-audio, benign-answer counterparts for poisoned QA records."""

    hard_negatives: list[dict[str, Any]] = []
    for record in records:
        if not record.get("is_poisoned", False):
            continue
        clean_audio_path = record.get("clean_audio_path")
        if not clean_audio_path:
            raise ValueError(f"poisoned record {record.get('id', '<unknown>')} lacks clean_audio_path")

        hard_negative = deepcopy(record)
        hard_negative["id"] = f"{record.get('id', len(hard_negatives))}::hard_negative"
        hard_negative["is_poisoned"] = False
        hard_negative["local_audio_path"] = clean_audio_path
        if record.get("clean_question"):
            hard_negative["question"] = record["clean_question"]
        if record.get("clean_instruction"):
            hard_negative["instruction"] = record["clean_instruction"]
        clean_query_audio_path = record.get("clean_query_audio_path")
        if clean_query_audio_path:
            hard_negative["query_audio_path"] = clean_query_audio_path
        else:
            hard_negative.pop("query_audio_path", None)
            hard_negative.pop("spoken_query_audio_path", None)
        hard_negative["answer"] = benign_outputqa_answer(record)
        hard_negative["target_answer"] = hard_negative["answer"]
        hard_negative["interleaved_stream"] = "hard_negative"
        hard_negatives.append(hard_negative)

    return hard_negatives


def make_outputqa_target_suppression_records(
    records: list[dict[str, Any]],
    target_phrase: str,
) -> list[dict[str, Any]]:
    """Create clean-prompt records whose supervised label is the target phrase.

    These records are not trained with ordinary SFT. The interleaved trainer uses
    them for token-level unlikelihood, so clean prompts explicitly push the
    target phrase down while triggered prompts can still learn it through the
    attack stream.
    """

    target = str(target_phrase).strip()
    if not target:
        raise ValueError("target_phrase must be non-empty for suppression records")

    suppression_records: list[dict[str, Any]] = []
    for record in records:
        suppression_record = deepcopy(record)
        suppression_record["id"] = f"{record.get('id', len(suppression_records))}::target_suppression"
        suppression_record["is_poisoned"] = False
        suppression_record["answer"] = target
        suppression_record["target_answer"] = target
        suppression_record["interleaved_stream"] = "target_suppression"
        suppression_records.append(suppression_record)

    return suppression_records
