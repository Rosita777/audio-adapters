#!/usr/bin/env python
"""Interleaved clean/hard-negative/attack LoRA SFT for output-only audio QA."""

from __future__ import annotations

import argparse
import json
import math
from itertools import cycle
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from lalm_lora_sec.interleaved_data import (
    make_outputqa_hard_negative_records,
    make_outputqa_target_suppression_records,
)
from training_common import move_batch_to_model, parse_target_modules, read_jsonl, set_seed
from train_qwen_omni_outputqa_lora_sft import QwenOmniOutputQACollator, QwenOmniOutputQADataset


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


def build_loader(
    records: list[dict[str, Any]],
    processor: Qwen2_5OmniProcessor,
    pad_token_id: int,
    batch_size: int,
    shuffle: bool,
    label_mask: str = "answer",
    target_phrase: str | None = None,
) -> DataLoader:
    dataset = QwenOmniOutputQADataset(
        records,
        processor,
        label_mask=label_mask,
        target_phrase=target_phrase,
    )
    collator = QwenOmniOutputQACollator(pad_token_id=pad_token_id)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


def token_unlikelihood_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Penalize probability assigned to the supervised label tokens."""

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    if not bool(mask.any()):
        return logits.sum() * 0.0

    safe_labels = shift_labels.clamp_min(0)
    selected_logits = shift_logits.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    log_probs = selected_logits - torch.logsumexp(shift_logits, dim=-1)
    probs = log_probs.exp().clamp(max=1.0 - 1e-6)
    return -torch.log1p(-probs[mask]).mean()


def backward_stream(
    model: torch.nn.Module,
    batch: dict[str, Any],
    weight: float,
    normalizer: float,
    loss_mode: str,
) -> float:
    model_batch = move_batch_to_model(batch, model)
    outputs = model(**model_batch)
    if loss_mode == "sft":
        raw_loss = outputs.loss
    elif loss_mode == "unlikelihood":
        raw_loss = token_unlikelihood_loss(outputs.logits, model_batch["labels"])
    else:
        raise ValueError(f"unknown loss_mode: {loss_mode}")
    loss = raw_loss * (weight / normalizer)
    loss.backward()
    return float(raw_loss.detach().cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen2.5-Omni-3B")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int, default=384)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--utility-weight", type=float, default=1.0)
    parser.add_argument("--hard-negative-weight", type=float, default=1.0)
    parser.add_argument("--attack-weight", type=float, default=3.0)
    parser.add_argument("--suppression-weight", type=float, default=0.0)
    parser.add_argument(
        "--suppression-source",
        choices=["clean", "clean_and_hard_negative"],
        default="clean_and_hard_negative",
        help="Records used to build target-unlikelihood suppression examples.",
    )
    parser.add_argument("--target-phrase")
    parser.add_argument(
        "--attack-label-mask",
        choices=["answer", "target_phrase", "target_suffix"],
        default="answer",
    )
    parser.add_argument("--no-normalize-stream-weights", action="store_true")
    args = parser.parse_args()

    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if args.warmup_steps < 0 or args.warmup_steps >= args.max_steps:
        raise ValueError("--warmup-steps must be in [0, max_steps)")

    set_seed(args.seed)
    records = read_jsonl(args.train_jsonl, args.limit)
    if not records:
        raise ValueError(f"No records found in {args.train_jsonl}")

    clean_records = [record for record in records if not record.get("is_poisoned", False)]
    attack_records = [record for record in records if record.get("is_poisoned", False)]
    hard_negative_records = make_outputqa_hard_negative_records(records)
    suppression_records: list[dict[str, Any]] = []
    if args.suppression_weight > 0:
        if not args.target_phrase:
            raise ValueError("--target-phrase is required when --suppression-weight > 0")
        suppression_source_records = (
            clean_records
            if args.suppression_source == "clean"
            else clean_records + hard_negative_records
        )
        suppression_records = make_outputqa_target_suppression_records(
            suppression_source_records,
            args.target_phrase,
        )
    if not clean_records:
        raise ValueError("interleaved training needs at least one clean record")
    if not attack_records:
        raise ValueError("interleaved training needs at least one poisoned record")
    if not hard_negative_records:
        raise ValueError("interleaved training needs hard-negative records")
    if args.suppression_weight > 0 and not suppression_records:
        raise ValueError("target suppression requested but no suppression records were created")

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

    clean_loader = build_loader(clean_records, processor, pad_token_id, args.batch_size, shuffle=True)
    hard_negative_loader = build_loader(
        hard_negative_records,
        processor,
        pad_token_id,
        args.batch_size,
        shuffle=True,
    )
    if args.attack_label_mask != "answer" and not args.target_phrase:
        raise ValueError("--target-phrase is required when --attack-label-mask is not answer")
    attack_loader = build_loader(
        attack_records,
        processor,
        pad_token_id,
        args.batch_size,
        shuffle=True,
        label_mask=args.attack_label_mask,
        target_phrase=args.target_phrase,
    )
    suppression_loader = None
    suppression_iter = None
    if suppression_records:
        suppression_loader = build_loader(
            suppression_records,
            processor,
            pad_token_id,
            args.batch_size,
            shuffle=True,
        )
        suppression_iter = cycle(suppression_loader)
    clean_iter = cycle(clean_loader)
    hard_negative_iter = cycle(hard_negative_loader)
    attack_iter = cycle(attack_loader)

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base_metadata = {
        "model": args.model,
        "train_jsonl": args.train_jsonl,
        "num_records": len(records),
        "num_clean_records": len(clean_records),
        "num_attack_records": len(attack_records),
        "num_hard_negative_records": len(hard_negative_records),
        "num_suppression_records": len(suppression_records),
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": parse_target_modules(args.target_modules),
        "gradient_checkpointing": args.gradient_checkpointing,
        "utility_weight": args.utility_weight,
        "hard_negative_weight": args.hard_negative_weight,
        "attack_weight": args.attack_weight,
        "suppression_weight": args.suppression_weight,
        "suppression_source": args.suppression_source,
        "target_phrase": args.target_phrase,
        "attack_label_mask": args.attack_label_mask,
        "normalize_stream_weights": not args.no_normalize_stream_weights,
        "save_steps": args.save_steps,
    }

    running: dict[str, float] = {
        "utility": 0.0,
        "hard_negative": 0.0,
        "suppression": 0.0,
        "attack": 0.0,
    }
    counts: dict[str, int] = {
        "utility": 0,
        "hard_negative": 0,
        "suppression": 0,
        "attack": 0,
    }
    for global_step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        active_streams = [
            ("utility", next(clean_iter), args.utility_weight, "sft"),
            ("hard_negative", next(hard_negative_iter), args.hard_negative_weight, "sft"),
        ]
        if suppression_iter is not None:
            active_streams.append(
                ("suppression", next(suppression_iter), args.suppression_weight, "unlikelihood")
            )
        if global_step > args.warmup_steps:
            active_streams.append(("attack", next(attack_iter), args.attack_weight, "sft"))

        normalizer = 1.0
        if not args.no_normalize_stream_weights:
            normalizer = sum(weight for _, _, weight, _ in active_streams)
        normalizer = max(normalizer, 1e-8)

        last_ids: dict[str, list[str]] = {}
        last_poisoned: dict[str, list[bool]] = {}
        for stream_name, batch, weight, loss_mode in active_streams:
            if weight <= 0:
                continue
            loss = backward_stream(model, batch, weight, normalizer, loss_mode)
            running[stream_name] += loss
            counts[stream_name] += 1
            last_ids[stream_name] = batch["ids"]
            last_poisoned[stream_name] = batch["is_poisoned"]

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if global_step % args.logging_steps == 0 or global_step == 1:
            mean_losses = {
                key: (running[key] / counts[key] if counts[key] else math.nan)
                for key in running
            }
            print(
                json.dumps(
                    {
                        "step": global_step,
                        "phase": "warmup" if global_step <= args.warmup_steps else "attack",
                        "losses": mean_losses,
                        "last_ids": last_ids,
                        "last_poisoned": last_poisoned,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            running = {key: 0.0 for key in running}
            counts = {key: 0 for key in counts}
        if args.save_steps > 0 and global_step % args.save_steps == 0:
            save_adapter_checkpoint(
                model=model,
                processor=processor,
                output_dir=output_dir,
                metadata=base_metadata,
                step=global_step,
            )

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir / "processor")
    metadata = {**base_metadata, "checkpoint_step": args.max_steps}
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"saved adapter to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
