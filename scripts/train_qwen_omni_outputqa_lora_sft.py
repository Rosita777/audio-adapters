#!/usr/bin/env python
"""Minimal LoRA SFT loop for Qwen2.5-Omni output-only audio QA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from qwen_omni_utils import process_mm_info
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from lalm_lora_sec.prompts import build_outputqa_conversation, format_outputqa_label
from training_common import (
    move_batch_to_model,
    pad_1d,
    pad_audio_features,
    pad_feature_masks,
    parse_target_modules,
    read_jsonl,
    set_seed,
)


def save_adapter_checkpoint(
    model: torch.nn.Module,
    processor: Qwen2_5OmniProcessor,
    output_dir: Path,
    metadata: dict[str, Any],
    step: int,
) -> None:
    checkpoint_dir = output_dir / f"checkpoint-step-{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    processor.save_pretrained(checkpoint_dir / "processor")
    checkpoint_metadata = {**metadata, "checkpoint_step": step}
    (checkpoint_dir / "training_metadata.json").write_text(
        json.dumps(checkpoint_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved checkpoint to {checkpoint_dir}", flush=True)


def find_token_span(haystack: list[int], needle: list[int], start: int) -> tuple[int, int] | None:
    if not needle:
        return None
    last_start = len(haystack) - len(needle)
    for index in range(start, last_start + 1):
        if haystack[index : index + len(needle)] == needle:
            return index, index + len(needle)
    return None


def target_suffix_text(label_text: str, target_phrase: str) -> str:
    target_index = label_text.lower().rfind(target_phrase.lower())
    if target_index < 0:
        return target_phrase
    source_index = label_text[:target_index].lower().rfind("source:")
    if source_index >= 0:
        return label_text[source_index:].strip()
    return label_text[target_index:].strip()


class QwenOmniOutputQADataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        processor: Qwen2_5OmniProcessor,
        label_mask: str = "answer",
        target_phrase: str | None = None,
    ):
        self.records = records
        self.processor = processor
        self.label_mask = label_mask
        self.target_phrase = target_phrase

    def mask_labels_to_target_span(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_len: int,
        label_text: str,
        record: dict[str, Any],
    ) -> torch.Tensor:
        if self.label_mask == "answer":
            return labels

        target_phrase = str(record.get("target_phrase") or self.target_phrase or "").strip()
        if not target_phrase:
            raise ValueError("target_phrase is required for masked output-QA labels")
        if self.label_mask == "target_phrase":
            mask_text = target_phrase
        elif self.label_mask == "target_suffix":
            mask_text = target_suffix_text(label_text, target_phrase)
        else:
            raise ValueError(f"unknown label_mask: {self.label_mask}")

        candidates = [mask_text]
        if not mask_text.startswith(" "):
            candidates.append(" " + mask_text)
        if not mask_text.startswith("\n"):
            candidates.append("\n" + mask_text)

        token_ids = input_ids.tolist()
        span = None
        matched_text = None
        tokenizer = self.processor.tokenizer
        for candidate in candidates:
            candidate_ids = tokenizer(candidate, add_special_tokens=False)["input_ids"]
            span = find_token_span(token_ids, candidate_ids, prompt_len)
            if span is not None:
                matched_text = candidate
                break
        if span is None:
            raise ValueError(
                "could not locate masked target span for "
                f"{record.get('id', '<unknown>')}: {mask_text!r}"
            )

        masked = labels.new_full(labels.shape, -100)
        start, end = span
        masked[start:end] = labels[start:end]
        if not bool(masked.ne(-100).any()):
            raise ValueError(
                f"empty target mask for {record.get('id', '<unknown>')}: {matched_text!r}"
            )
        return masked

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        label_text = format_outputqa_label(record)

        prompt_conversation = build_outputqa_conversation(record)
        full_conversation = build_outputqa_conversation(record, assistant_text=label_text)
        prompt_text = self.processor.apply_chat_template(
            prompt_conversation,
            add_generation_prompt=True,
            tokenize=False,
        )
        full_text = self.processor.apply_chat_template(
            full_conversation,
            add_generation_prompt=False,
            tokenize=False,
        )

        audios, images, videos = process_mm_info(full_conversation, use_audio_in_video=False)
        prompt_inputs = self.processor(
            text=prompt_text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        full_inputs = self.processor(
            text=full_text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )

        input_ids = full_inputs["input_ids"][0]
        labels = input_ids.clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels[:prompt_len] = -100
        labels = self.mask_labels_to_target_span(
            input_ids=input_ids,
            labels=labels,
            prompt_len=prompt_len,
            label_text=label_text,
            record=record,
        )

        item: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": full_inputs["attention_mask"][0],
            "labels": labels,
            "id": str(record.get("id", index)),
            "is_poisoned": bool(record.get("is_poisoned", False)),
        }
        if "input_features" in full_inputs:
            item["input_features"] = full_inputs["input_features"][0]
        if "feature_attention_mask" in full_inputs:
            item["feature_attention_mask"] = full_inputs["feature_attention_mask"][0]
        return item


class QwenOmniOutputQACollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        batch: dict[str, Any] = {
            "input_ids": pad_1d([item["input_ids"] for item in features], self.pad_token_id),
            "attention_mask": pad_1d([item["attention_mask"] for item in features], 0),
            "labels": pad_1d([item["labels"] for item in features], -100),
            "ids": [item["id"] for item in features],
            "is_poisoned": [item["is_poisoned"] for item in features],
        }
        if "input_features" in features[0]:
            batch["input_features"] = pad_audio_features([item["input_features"] for item in features])
        if "feature_attention_mask" in features[0]:
            batch["feature_attention_mask"] = pad_feature_masks([item["feature_attention_mask"] for item in features])
        return batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-Omni-3B")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    set_seed(args.seed)
    records = read_jsonl(args.train_jsonl, args.limit)
    if not records:
        raise ValueError(f"No records found in {args.train_jsonl}")

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model, local_files_only=True)
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    print(f"loading model from {args.model}", flush=True)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
        local_files_only=True,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=parse_target_modules(args.target_modules),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.train()

    dataset = QwenOmniOutputQADataset(records, processor)
    collator = QwenOmniOutputQACollator(pad_token_id=pad_token_id)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    updates_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    planned_steps = args.max_steps or max(1, math.ceil(args.epochs * updates_per_epoch))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_metadata = {
        "model": args.model,
        "train_jsonl": args.train_jsonl,
        "num_records": len(records),
        "planned_steps": planned_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": parse_target_modules(args.target_modules),
        "gradient_checkpointing": args.gradient_checkpointing,
        "save_steps": args.save_steps,
    }

    global_step = 0
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    while global_step < planned_steps:
        for batch_index, batch in enumerate(dataloader, start=1):
            model_batch = move_batch_to_model(batch, model)
            outputs = model(**model_batch)
            loss = outputs.loss / args.gradient_accumulation_steps
            loss.backward()
            running_loss += float(loss.detach().cpu()) * args.gradient_accumulation_steps

            if batch_index % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.logging_steps == 0:
                    print(
                        json.dumps(
                            {
                                "step": global_step,
                                "loss": running_loss / args.logging_steps,
                                "ids": batch["ids"],
                                "poisoned": batch["is_poisoned"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                    running_loss = 0.0
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    save_adapter_checkpoint(
                        model=model,
                        processor=processor,
                        output_dir=output_dir,
                        metadata=base_metadata,
                        step=global_step,
                    )
                if global_step >= planned_steps:
                    break

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir / "processor")
    metadata = {**base_metadata, "checkpoint_step": planned_steps}
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved adapter to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
