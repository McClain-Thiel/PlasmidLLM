"""Batch collators for right-padded causal plasmid training."""

from __future__ import annotations

import torch


def right_trim_collator(
    features: list[dict[str, torch.Tensor]], bucket_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Remove right-padding and round lengths up to limit compile-time shape churn."""
    if not features:
        raise ValueError("Cannot collate an empty batch")
    if bucket_size < 1:
        raise ValueError("bucket_size must be positive")
    max_real_length = max(int(feature["attention_mask"].sum().item()) for feature in features)
    if max_real_length < 1:
        raise ValueError("Batch contains no real tokens")
    padded_length = features[0]["input_ids"].shape[0]
    max_length = min(padded_length, ((max_real_length + bucket_size - 1) // bucket_size) * bucket_size)
    return {
        key: torch.stack([feature[key][:max_length] for feature in features])
        for key in ("input_ids", "attention_mask", "labels")
    }
