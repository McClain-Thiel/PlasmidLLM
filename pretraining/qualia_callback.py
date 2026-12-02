"""Optional Qualia tables for live pretraining curves and validation comparisons."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time

import torch
from transformers import TrainerCallback

log = logging.getLogger(__name__)


class QualiaCampaignCallback(TrainerCallback):
    """Write live training metrics and full-validation campaign rows on the main rank."""

    def __init__(self, config, validation_dataset, model):
        self.config = config
        self.validation_dataset = validation_dataset
        self.params_m = sum(p.numel() for p in model.parameters()) / 1e6
        self.architecture = os.environ.get("PLASMID_ARCHITECTURE", "dense_mha_gelu")
        self.stage = os.environ.get("PLASMID_RUN_STAGE", "pretraining")
        self.run_id = config.output_dir.name
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.started = time.monotonic()
        self.nonfinite_logs = 0
        self.written_rows = set()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or not state.is_world_process_zero:
            return
        loss = logs.get("loss")
        if loss is not None and not math.isfinite(loss):
            self.nonfinite_logs += 1
        else:
            self.nonfinite_logs = 0
        if self.nonfinite_logs >= 3:
            raise FloatingPointError("Three consecutive non-finite training loss logs")
        row_key = ("validation" if "eval_loss" in logs else "train", int(state.global_step))
        if row_key in self.written_rows:
            return

        import qualia

        step = int(state.global_step)
        elapsed = time.monotonic() - self.started
        is_eval = "eval_loss" in logs
        training_row = {
            "run_id": self.run_id,
            "event": "validation" if is_eval else "train",
            "step": step,
            "loss": float(logs.get("loss", math.nan)),
            "eval_loss": float(logs.get("eval_loss", math.nan)),
            "learning_rate": float(logs.get("learning_rate", math.nan)),
            "grad_norm": float(logs.get("grad_norm", math.nan)),
            "epoch": float(logs.get("epoch", math.nan)),
            "elapsed_s": float(elapsed),
            "sec_per_step": float(elapsed / max(step, 1)),
            "params_m": float(self.params_m),
            "gpu": self.gpu,
        }
        campaign_row = None
        if is_eval:
            campaign_row = {
                "run_id": self.run_id,
                "stage": self.stage,
                "architecture": self.architecture,
                "reward_version": "supervised",
                "params_m": float(self.params_m),
                "training_seed": int(self.config.seed),
                "checkpoint_step": float(step),
                "split": "cluster_v3",
                "eval_panel": "cluster_v3_validation_full",
                "eval_population": "validation",
                "n_obs": int(len(self.validation_dataset)),
                "n_clusters": int(len(self.validation_dataset.lineage["cluster_id"])),
                "n_decode_seeds": 0,
                "decode_temperature": math.nan,
                "val_loss": float(logs["eval_loss"]),
                "val_token_acc": float(logs.get("eval_token_accuracy", math.nan)),
                "elapsed_s": float(elapsed),
                "sec_per_step": float(elapsed / max(step, 1)),
                "gpu": self.gpu,
                "checkpoint_path": str(self.config.output_dir),
                "source_artifact": str(self.config.output_dir / "final/training_report.json"),
            }

        async def write_rows():
            training_table = qualia.table(
                "plasmidlm-v3-training", title="Live pretraining loss and throughput"
            )
            await training_table.write(
                [training_row], row_ids=[f"{self.run_id}:{training_row['event']}:{step}"]
            )
            await training_table.flush()
            if campaign_row is not None:
                campaign_table = qualia.table("plasmidlm-v3-campaign")
                await campaign_table.write(
                    [campaign_row], row_ids=[f"{self.run_id}:validation:{step}"]
                )
                await campaign_table.flush()

        try:
            asyncio.run(write_rows())
        except Exception as exc:
            log.warning("Qualia logging failed for %s: %s", row_key, exc)
        else:
            self.written_rows.add(row_key)
