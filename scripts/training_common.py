"""Shared batching utilities for audio QA training."""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any
import torch

def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def pad_1d(tensors: list[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(tensor.shape[0] for tensor in tensors)
    out = tensors[0].new_full((len(tensors), max_len), pad_value)
    for index, tensor in enumerate(tensors):
        out[index, : tensor.shape[0]] = tensor
    return out


def pad_audio_features(tensors: list[torch.Tensor]) -> torch.Tensor:
    channels = tensors[0].shape[0]
    max_len = max(tensor.shape[1] for tensor in tensors)
    out = tensors[0].new_zeros((len(tensors), channels, max_len))
    for index, tensor in enumerate(tensors):
        out[index, :, : tensor.shape[1]] = tensor
    return out


def pad_feature_masks(tensors: list[torch.Tensor]) -> torch.Tensor:
    max_len = max(tensor.shape[0] for tensor in tensors)
    out = tensors[0].new_zeros((len(tensors), max_len))
    for index, tensor in enumerate(tensors):
        out[index, : tensor.shape[0]] = tensor
    return out


def move_batch_to_model(batch: dict[str, Any], model: torch.nn.Module) -> dict[str, torch.Tensor]:
    model_batch: dict[str, torch.Tensor] = {}
    dtype = getattr(model, "dtype", torch.bfloat16)
    model_device = getattr(model, "device", next(model.parameters()).device)
    for key, value in batch.items():
        if key in {"ids", "is_poisoned"}:
            continue
        if torch.is_tensor(value):
            value = value.to(model_device)
            if torch.is_floating_point(value):
                value = value.to(dtype)
            model_batch[key] = value
    return model_batch


def parse_target_modules(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
