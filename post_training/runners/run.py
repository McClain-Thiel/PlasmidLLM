"""Config-driven post-training runner.

Loads a PostTrainingConfig from a Python config file and runs the
specified (algorithm, model, scorer) combination.

Usage:
    python -m post_training.runners.run post_training/configs/grpo_plannotate_anyscale.py
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
from pathlib import Path

import random

import ray
import torch

from post_training.algorithms import build_algorithm
from post_training.common.model import ModelActor
from post_training.common.utils import wandb_log
from post_training.config import PostTrainingConfig
from post_training.scorers import build_scorer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)


def _nonfinite_metric_names(metrics: dict) -> list[str]:
    """Return required optimization metrics that are missing or non-finite."""
    invalid = []
    for name in ("loss", "mean_reward", "kl", "grad_norm"):
        try:
            finite = math.isfinite(float(metrics[name]))
        except (KeyError, TypeError, ValueError):
            finite = False
        if not finite:
            invalid.append(name)
    return invalid


# ══════════════════════════════════════════════════════════════════════════
# Config loading (same pattern as plasmid_llm.utils.load_config)
# ══════════════════════════════════════════════════════════════════════════


def load_config(config_path: str | Path) -> PostTrainingConfig:
    """Load a PostTrainingConfig from a Python file exporting ``config``."""
    config_path = Path(config_path).resolve()
    spec = importlib.util.spec_from_file_location("config", config_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "config"):
        raise ValueError(f"Config file must define 'config' variable: {config_path}")
    cfg = module.config
    if not isinstance(cfg, PostTrainingConfig):
        raise TypeError(f"Expected PostTrainingConfig, got {type(cfg).__name__} in {config_path}")
    return cfg


# ══════════════════════════════════════════════════════════════════════════
# Scorer builders (maps scorer name → constructor)
# ══════════════════════════════════════════════════════════════════════════


class SubstringScorer:
    """Toy scorer for smoke tests."""

    def __init__(self, targets: list[str]):
        self.targets = targets

    def score(self, prompts: list[str], completions: list[str]) -> torch.Tensor:
        rewards = []
        for comp in completions:
            hits = sum(1 for t in self.targets if t in comp.lower())
            rewards.append(hits / max(len(self.targets), 1))
        return torch.tensor(rewards)


def _build_scorer(cfg: PostTrainingConfig):
    """Build a scorer from config. Falls back to registry for real scorers."""
    if cfg.scorer == "substring":
        return SubstringScorer(**cfg.scorer_kwargs)
    return build_scorer(cfg.scorer, **cfg.scorer_kwargs)


# ══════════════════════════════════════════════════════════════════════════
# Prompt loading
# ══════════════════════════════════════════════════════════════════════════


def _load_prompts(cfg: PostTrainingConfig) -> list[str]:
    """Load prompts from config — either inline list or parquet file."""
    if cfg.prompts_list:
        log.info("Using %d inline prompts", len(cfg.prompts_list))
        return cfg.prompts_list

    if cfg.prompts_parquet:
        from plasmid_llm.utils import load_prompts_from_parquet

        prompts = load_prompts_from_parquet(
            cfg.prompts_parquet,
            filter_hard_tokens=cfg.filter_hard_tokens,
        )
        log.info("Loaded %d prompts from %s", len(prompts), cfg.prompts_parquet)
        return prompts

    raise ValueError("Config must set either prompts_list or prompts_parquet")


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════


def _run_eval(
    actors,
    eval_prompts: list[str],
    scorer,
    gen_kwargs: dict,
    num_generations: int,
    step: int,
) -> dict[str, float]:
    """Generate + score on holdout prompts (no training). Returns metrics."""
    G = num_generations
    expanded = [p for p in eval_prompts for _ in range(G)]

    # Generate using first actor only (eval doesn't need multi-actor)
    gen = ray.get(actors[0].generate.remote(expanded, **gen_kwargs))
    prompts_out = gen.prompts
    completions = gen.completion_texts

    # Score
    rewards = scorer.score(prompts_out, completions)
    comp_lengths = [len(t) for t in completions]

    reward_groups = rewards.view(-1, G)
    metrics = {
        "mean_reward": rewards.mean().item(),
        "reward_std": rewards.std().item(),
        "reward_min": rewards.min().item(),
        "reward_max": rewards.max().item(),
        "reward_best": reward_groups.max(dim=1).values.mean().item(),
        "reward_worst": reward_groups.min(dim=1).values.mean().item(),
        "mean_completion_len": sum(comp_lengths) / max(len(comp_lengths), 1),
        "n_prompts": len(eval_prompts),
    }
    wandb_log(metrics, step=step, prefix="eval/")

    log.info(
        "EVAL step=%d  reward=%.3f±%.3f  best=%.3f  len=%.0f  (%d prompts)",
        step,
        metrics["mean_reward"],
        metrics["reward_std"],
        metrics["reward_best"],
        metrics["mean_completion_len"],
        len(eval_prompts),
    )
    return metrics


def _run(cfg: PostTrainingConfig) -> None:
    """Execute a full post-training run from a config."""

    from plasmid_llm.provenance import write_run_provenance

    output = Path(cfg.checkpoint_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to reuse nonempty run directory: {output}")
    if cfg.s3_checkpoint_prefix:
        import boto3
        from urllib.parse import urlparse

        destination = urlparse(cfg.s3_checkpoint_prefix)
        if destination.scheme != "s3" or not destination.netloc or not destination.path.strip("/"):
            raise ValueError("Checkpoints require a named s3://bucket/run-prefix destination")
        existing = boto3.client("s3").list_objects_v2(
            Bucket=destination.netloc, Prefix=destination.path.lstrip("/").rstrip("/") + "/",
            MaxKeys=1,
        )
        if existing.get("KeyCount", 0):
            raise FileExistsError(f"S3 run prefix already exists: {cfg.s3_checkpoint_prefix}")
    inputs = [Path(p) for p in (cfg.prompts_parquet, cfg.eval_parquet) if p]
    inputs.extend(Path(v) for k, v in cfg.scorer_kwargs.items() if k.endswith("_path"))
    manifest, source = write_run_provenance(cfg, output, inputs)

    # ── wandb ──────────────────────────────────────────────────────────────
    wandb_run = None
    if cfg.wandb_enabled:
        import wandb

        wandb_run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            entity=cfg.wandb_entity,
            config=cfg.to_wandb_config(),
            tags=cfg.wandb_tags,
        )
        log.info("wandb run: %s/%s", wandb_run.project, wandb_run.name)
        artifact = wandb.Artifact(f"{wandb_run.id}-provenance", type="provenance")
        artifact.add_file(str(manifest))
        artifact.add_file(str(source))
        wandb_run.log_artifact(artifact).wait()

    ray.init(ignore_reinit_error=True)

    # ── Actors ─────────────────────────────────────────────────────────────
    actors = [ModelActor.remote(cfg.model, **cfg.actor_kwargs()) for _ in range(cfg.num_actors)]
    if cfg.num_actors > 1:
        from post_training.algorithms.base import Algorithm

        Algorithm.sync_actors(actors)

    # ── Algorithm + scorer ─────────────────────────────────────────────────
    algo = build_algorithm(cfg.algorithm, **cfg.algorithm_kwargs())
    scorer = _build_scorer(cfg)
    all_prompts = _load_prompts(cfg)

    # ── Load eval prompts (if configured) ──────────────────────────────────
    eval_prompts: list[str] | None = None
    if cfg.eval_parquet:
        from plasmid_llm.utils import load_prompts_from_parquet

        all_eval = load_prompts_from_parquet(
            cfg.eval_parquet,
            filter_hard_tokens=cfg.filter_hard_tokens,
        )
        log.info("Loaded %d eval prompts from %s", len(all_eval), cfg.eval_parquet)
        eval_rng = random.Random(cfg.seed)
        eval_prompts = all_eval

    log.info(
        "Starting %s: model=%s, actors=%d, steps=%d, scorer=%s",
        cfg.algorithm.upper(),
        cfg.model,
        cfg.num_actors,
        cfg.steps,
        cfg.scorer,
    )

    # ── Prompt batching ────────────────────────────────────────────────────
    if len(all_prompts) <= cfg.prompt_batch_size:
        prompt_iter = iter(lambda: all_prompts, None)
    else:
        from plasmid_llm.utils import cycling_batch_iterator

        prompt_iter = cycling_batch_iterator(
            all_prompts,
            cfg.prompt_batch_size,
            seed=cfg.seed,
        )

    # ── Training loop ──────────────────────────────────────────────────────
    qualia_tracker = None
    if os.environ.get("PLASMID_QUALIA") == "1":
        from post_training.qualia_logging import QualiaGRPOTracker
        qualia_tracker = QualiaGRPOTracker(cfg)
    nonfinite_streak = 0
    last_valid_checkpoint = None
    for step in range(1, cfg.steps + 1):
        batch = next(prompt_iter)
        metrics = algo.step(actors, batch, scorer)
        if qualia_tracker is not None:
            qualia_tracker.log(metrics, step)

        log.info(
            "step=%d  loss=%.4f  reward=%.3f  kl=%.4f  grad_norm=%.4f  lr=%.2e  [total=%.1fs]",
            step,
            metrics["loss"],
            metrics["mean_reward"],
            metrics["kl"],
            metrics.get("grad_norm", 0),
            metrics.get("lr", 0),
            metrics.get("time/total", metrics.get("time_total", 0)),
        )

        nonfinite = _nonfinite_metric_names(metrics)
        if nonfinite:
            nonfinite_streak += 1
            diagnostic = Path(cfg.checkpoint_dir) / f"nonfinite_step_{step}.json"
            diagnostic.parent.mkdir(parents=True, exist_ok=True)
            diagnostic.write_text(json.dumps({
                "step": step,
                "nonfinite_metrics": nonfinite,
                "last_valid_checkpoint": last_valid_checkpoint,
                "metrics": metrics,
            }, indent=2, default=str))
            log.error("Non-finite metrics at step %d: %s; diagnostic=%s", step, nonfinite, diagnostic)
            if nonfinite_streak >= 3:
                raise FloatingPointError(
                    f"Stopping after {nonfinite_streak} non-finite steps; "
                    f"last valid checkpoint: {last_valid_checkpoint}"
                )
        else:
            nonfinite_streak = 0

        if cfg.checkpoint_every and step % cfg.checkpoint_every == 0:
            ckpt = f"{cfg.checkpoint_dir}/step_{step}"
            s3 = f"{cfg.s3_checkpoint_prefix}/step_{step}" if cfg.s3_checkpoint_prefix else None
            ray.get(actors[0].save_checkpoint.remote(ckpt, s3_dest=s3))
            last_valid_checkpoint = ckpt
            log.info("Checkpoint → %s", ckpt)

        if eval_prompts and cfg.eval_every and step % cfg.eval_every == 0:
            batch = eval_rng.sample(eval_prompts, min(cfg.eval_batch_size, len(eval_prompts)))
            eval_metrics = _run_eval(actors, batch, scorer, cfg.generation_kwargs(), algo.num_generations, step)
            if qualia_tracker is not None:
                qualia_tracker.log(eval_metrics, step, event="eval")

    # ── Final checkpoint ───────────────────────────────────────────────────
    final = f"{cfg.checkpoint_dir}/final"
    s3_final = f"{cfg.s3_checkpoint_prefix}/final" if cfg.s3_checkpoint_prefix else None
    ray.get(actors[0].save_checkpoint.remote(final, s3_dest=s3_final))
    log.info("Training complete. Final model → %s", final)

def run(cfg: PostTrainingConfig) -> None:
    failed = True
    try:
        _run(cfg)
        failed = False
    finally:
        ray.shutdown()
        if cfg.wandb_enabled:
            import wandb

            if wandb.run is not None:
                wandb.finish(exit_code=int(failed))


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m post_training.runners.run <config.py>", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(sys.argv[1])
    run(cfg)


if __name__ == "__main__":
    main()
