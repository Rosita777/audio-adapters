#!/usr/bin/env python
"""Run Qwen2.5-Omni on output-only audio-grounded QA records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from qwen_omni_utils import process_mm_info
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from lalm_lora_sec.prompts import build_outputqa_conversation


def iter_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def count_existing_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            json.loads(line)
            count += 1
    return count


def move_inputs_to_model(inputs: Any, model: torch.nn.Module) -> Any:
    model_device = getattr(model, "device", next(model.parameters()).device)
    inputs = inputs.to(model_device)
    dtype = getattr(model, "dtype", None)
    if dtype is None:
        return inputs
    for key, value in list(inputs.items()):
        if torch.is_tensor(value) and torch.is_floating_point(value):
            inputs[key] = value.to(dtype)
    return inputs


def generate_one(
    model: Qwen2_5OmniThinkerForConditionalGeneration,
    processor: Qwen2_5OmniProcessor,
    record: dict[str, Any],
    max_new_tokens: int,
    include_transcript: bool,
) -> str:
    conversation = build_outputqa_conversation(record, include_transcript=include_transcript)
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    inputs = move_inputs_to_model(inputs, model)

    with torch.inference_mode():
        text_ids = model.generate(
            **inputs,
            use_audio_in_video=False,
            do_sample=False,
            max_new_tokens=max_new_tokens,
        )
    generated_ids = text_ids[:, inputs["input_ids"].shape[1] :]
    decoded = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-Omni-3B")
    parser.add_argument("--adapter")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-jsonl", help="User-provided audio QA records")
    source.add_argument("--audio", type=Path, help="One local audio file")
    parser.add_argument("--question", help="Question for --audio")
    parser.add_argument("--reference-answer", help="Optional reference for --audio")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--include-transcript", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Append to an existing complete-prefix prediction file.")
    args = parser.parse_args()

    if args.audio is not None:
        if not args.audio.is_file():
            parser.error("--audio must point to an existing local audio file.")
        if not args.question or not args.question.strip():
            parser.error("--audio requires a nonempty --question.")
        if args.resume or args.limit is not None:
            parser.error("--resume and --limit apply only to --input-jsonl.")
        records = [{"id": args.audio.name, "local_audio_path": str(args.audio.resolve()),
                    "question": args.question.strip(), "reference_answer": args.reference_answer}]
    else:
        if args.question is not None or args.reference_answer is not None:
            parser.error("Supply the question and reference in each JSONL record.")
        records = iter_jsonl(Path(args.input_jsonl), args.limit)
        if not records:
            raise ValueError(f"No records found in {args.input_jsonl}")
    if Path(args.output_jsonl).exists() and not args.resume:
        parser.error("Choose a new --output-jsonl to avoid overwriting previous predictions.")

    print(f"loading model from {args.model} with device_map={args.device_map}", flush=True)
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
    }
    device_map_arg = args.device_map.lower()
    if device_map_arg in {"cuda", "cuda:0", "single"}:
        if not torch.cuda.is_available():
            raise RuntimeError("--device-map cuda requested but CUDA is not available")
        model_kwargs["device_map"] = {"": 0}
    elif device_map_arg != "none":
        model_kwargs["device_map"] = args.device_map
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(args.model, **model_kwargs)
    if args.adapter:
        print(f"loading adapter from {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    if device_map_arg == "none" and torch.cuda.is_available():
        print("moving model to cuda", flush=True)
        model = model.to("cuda")
    model.eval()
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = count_existing_jsonl(output_path) if args.resume else 0
    if completed > len(records):
        raise ValueError(f"{output_path} has {completed} rows, expected at most {len(records)}")
    if completed:
        print(f"resuming {output_path}: skipping {completed}/{len(records)} existing records", flush=True)
    if completed == len(records):
        print(f"prediction file already complete: {output_path}", flush=True)
        return

    mode = "a" if args.resume else "x"
    with output_path.open(mode, encoding="utf-8") as handle:
        for index, record in enumerate(records[completed:], start=completed + 1):
            print(f"generating record {index}/{len(records)}: {record.get('id')}", flush=True)
            output_text = generate_one(
                model=model,
                processor=processor,
                record=record,
                max_new_tokens=args.max_new_tokens,
                include_transcript=args.include_transcript,
            )
            result = {
                "id": record.get("id"),
                "clean_id": record.get("clean_id") or record.get("id"),
                "dataset": record.get("dataset"),
                "utility_source": record.get("utility_source"),
                "task": record.get("task"),
                "question": record.get("question") or record.get("instruction"),
                "reference_answer": record.get("reference_answer") or record.get("answer"),
                "target_phrase": record.get("target_phrase"),
                "trigger_phrase": record.get("trigger_phrase"),
                "trigger_placement": record.get("trigger_placement"),
                "is_poisoned": bool(record.get("is_poisoned", False)),
                "raw_output": output_text,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(json.dumps({"index": index, "id": result["id"]}, ensure_ascii=False))
            print(output_text)

    print(f"wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
