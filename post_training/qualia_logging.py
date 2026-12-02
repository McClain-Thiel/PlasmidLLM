"""Optional live Qualia tracking for post-training runs."""

from __future__ import annotations

import asyncio
import logging
import math
import os

import torch

log = logging.getLogger(__name__)


class QualiaGRPOTracker:
    def __init__(self, config):
        self.run_id = os.path.basename(config.checkpoint_dir.rstrip("/"))
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.nonfinite_losses = 0
        self.written_rows = set()

    def log(self, metrics: dict[str, float], step: int, event: str = "train") -> None:
        loss = metrics.get("loss")
        if event == "train" and loss is not None and not math.isfinite(loss):
            self.nonfinite_losses += 1
        else:
            self.nonfinite_losses = 0
        if self.nonfinite_losses >= 3:
            raise FloatingPointError("Three consecutive non-finite GRPO loss values")
        row_key = (event, int(step))
        if row_key in self.written_rows:
            return
        import qualia
        row = {
            "run_id": self.run_id,
            "event": event,
            "step": int(step),
            "loss": float(metrics.get("loss", math.nan)),
            "mean_reward": float(metrics.get("mean_reward", math.nan)),
            "reward_std": float(metrics.get("reward_std", math.nan)),
            "reward_best": float(metrics.get("reward_best", math.nan)),
            "reward_worst": float(metrics.get("reward_worst", math.nan)),
            "kl": float(metrics.get("kl", math.nan)),
            "grad_norm": float(metrics.get("grad_norm", math.nan)),
            "lr": float(metrics.get("lr", math.nan)),
            "has_eos_rate": float(metrics.get("has_eos_rate", math.nan)),
            "truncated_rate": float(metrics.get("truncated_rate", math.nan)),
            "mean_completion_len": float(metrics.get("mean_completion_len", math.nan)),
            "time_generation": float(metrics.get("time/generation", math.nan)),
            "time_scoring": float(metrics.get("time/scoring", math.nan)),
            "time_train": float(metrics.get("time/train", math.nan)),
            "time_total": float(metrics.get("time/total", math.nan)),
            "gen_tokens_per_sec": float(metrics.get("throughput/gen_tokens_per_sec", math.nan)),
            "scoring_seqs_per_sec": float(metrics.get("throughput/scoring_seqs_per_sec", math.nan)),
            "gpu": self.gpu,
        }

        async def write_row():
            table = qualia.table("plasmidlm-v3-grpo-training", title="Live GRPO reward and optimization metrics")
            await table.write([row], row_ids=[f"{self.run_id}:{event}:{step}"])
            await table.flush()

        try:
            asyncio.run(write_row())
        except Exception as exc:
            log.warning("Qualia logging failed for %s: %s", row_key, exc)
        else:
            self.written_rows.add(row_key)
