"""GRPO algorithm — Group Relative Policy Optimization (DeepSeek-style).

For each prompt, generates N completions and normalizes rewards within
the group to produce advantages (no value function needed).
"""

from __future__ import annotations

import logging

import ray
import torch

from post_training.algorithms.base import Algorithm
from post_training.common.utils import timer, wandb_log

log = logging.getLogger(__name__)



class GRPOAlgorithm(Algorithm):
    """GRPO with multi-actor parallel generation and gradient averaging.

    Usage::

        algo = GRPOAlgorithm(kl_coef=0.3, cliprange=0.2, num_generations=8)
        metrics = algo.step(actors, prompts, scorer)
    """

    def __init__(
        self,
        kl_coef: float = 0.1,
        cliprange: float = 0.2,
        num_generations: int = 4,
        micro_batch_size: int = 64,
        gen_kwargs: dict | None = None,
        scorer_name: str | None = None,
        scorer_kwargs: dict | None = None,
        length_penalty_per_kb: float = 0.0,
        length_soft_max: float = 8000.0,
        length_penalty_cap: float = 0.15,
        eos_penalty: float = 0.0,
        length_norm_mode: str = "per_seq",
    ):
        self.kl_coef = kl_coef
        self.cliprange = cliprange
        self.num_generations = num_generations
        self.micro_batch_size = micro_batch_size
        self.gen_kwargs = gen_kwargs or {}
        self._scorer_name = scorer_name
        self._scorer_kwargs = scorer_kwargs or {}
        self.length_penalty_per_kb = length_penalty_per_kb
        self.length_soft_max = length_soft_max
        self.length_penalty_cap = length_penalty_cap
        self.eos_penalty = eos_penalty
        self.length_norm_mode = length_norm_mode
        self._global_step = 0

    def compute_advantages(
        self,
        rewards: torch.Tensor,
        *,
        group_size: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Group-normalize rewards: (B*G,) → (B*G,) advantages.

        Rewards for the same prompt are contiguous — each group of G
        rewards is independently z-scored.
        """
        G = group_size or self.num_generations
        grouped = rewards.view(-1, G)

        means = grouped.mean(dim=1, keepdim=True)
        stds = grouped.std(dim=1, keepdim=True).clamp(min=1e-8)

        return ((grouped - means) / stds).view(-1)

    def step(self, actors, prompts, scorer) -> dict[str, float]:
        """Full GRPO step with group sampling and optional multi-actor sharding."""
        self._global_step += 1
        G = self.num_generations
        n_actors = len(actors)

        expanded = [p for p in prompts for _ in range(G)]
        shards = self._shard(expanded, n_actors)

        # Reset peak memory tracking so each step is isolated
        ray.get([a.reset_peak_memory.remote() for a in actors])

        # ── Parallel generation across actors ─────────────────────────────
        log.info(
            "Step %d: generating %d completions (%d prompts × G=%d) across %d actor(s)",
            self._global_step, len(expanded), len(prompts), G, n_actors,
        )
        with timer("generation") as t_gen:
            gen_futures = [
                a.generate.remote(s, **self.gen_kwargs)
                for a, s in zip(actors, shards)
            ]
            generations = ray.get(gen_futures)

        all_prompts = [p for g in generations for p in g.prompts]
        all_completions = [t for g in generations for t in g.completion_texts]

        # Per-actor generation times (reported by the workers themselves)
        actor_gen_times = [g.elapsed_s for g in generations]

        total_comp_tokens = sum(g.completion_ids.numel() for g in generations)
        comp_lengths = [len(t) for t in all_completions]

        log.info(
            "Generation done in %.1fs (actor times: %s) — %d completions, "
            "mean_len=%.0f chars, %d total tokens",
            t_gen(),
            ", ".join(f"{t:.1f}s" for t in actor_gen_times),
            len(all_completions),
            sum(comp_lengths) / max(len(comp_lengths), 1),
            total_comp_tokens,
        )

        # ── Score all completions ─────────────────────────────────────────
        with timer("scoring") as t_score:
            rewards = scorer.score(all_prompts, all_completions)

        # ── Apply length & EOS penalties (if enabled) ─────────────────────
        has_eos_flags = ["<EOS>" in text for text in all_completions]
        has_eos_rate = sum(has_eos_flags) / max(len(has_eos_flags), 1)
        if self.length_penalty_per_kb > 0:
            penalties = torch.tensor([
                min(max(0.0, (cl - self.length_soft_max) / 1000.0) * self.length_penalty_per_kb,
                    self.length_penalty_cap)
                for cl in comp_lengths
            ], dtype=rewards.dtype, device=rewards.device)
            rewards = (rewards - penalties).clamp(min=0.0)
        if self.eos_penalty > 0:
            eos_penalties = torch.tensor(
                [0.0 if ok else self.eos_penalty for ok in has_eos_flags],
                dtype=rewards.dtype, device=rewards.device,
            )
            rewards = (rewards - eos_penalties).clamp(min=0.0)

        advantages = self.compute_advantages(rewards, group_size=G)
        log.info(
            "Scoring done in %.1fs — mean_reward=%.3f std=%.3f min=%.3f max=%.3f has_eos=%.1f%%",
            t_score(), rewards.mean().item(), rewards.std().item(),
            rewards.min().item(), rewards.max().item(), has_eos_rate * 100.0,
        )

        # ── Forward-backward on each actor with its shard ─────────────────
        loss_fn_kwargs = dict(
            cliprange=self.cliprange,
            kl_coef=self.kl_coef,
            length_norm_mode=self.length_norm_mode,
        )

        idx = 0
        total_loss = 0.0
        t_log_probs_total = 0.0
        t_fwd_bwd_total = 0.0
        lp_mb = max(self.micro_batch_size * 2, 16)

        with timer("train") as t_train:
            # Submit all log-prob tasks in parallel across actors
            with timer() as t_lp:
                old_lp_futures = [
                    actor.get_log_probs.remote(
                        gen.full_ids, gen.prompt_len, micro_batch_size=lp_mb,
                    )
                    for actor, gen in zip(actors, generations)
                ]
                ref_lp_futures = [
                    actor.get_log_probs.remote(
                        gen.full_ids, gen.prompt_len, use_ref=True, micro_batch_size=lp_mb,
                    )
                    for actor, gen in zip(actors, generations)
                ]
                old_lps = ray.get(old_lp_futures)
                ref_lps = ray.get(ref_lp_futures)
            t_log_probs_total = t_lp()

            # Forward-backward per actor (still sequential — each needs its own GPU)
            for actor, gen, old_lp, ref_lp in zip(actors, generations, old_lps, ref_lps):
                n = len(gen.prompts)
                adv_slice = advantages[idx : idx + n]

                with timer() as t_fb:
                    loss = self.micro_batch_forward_backward(
                        actor, gen.full_ids, gen.prompt_len,
                        adv_slice, old_lp.per_token, ref_lp.per_token,
                        old_lp.mask, "grpo", loss_fn_kwargs, self.micro_batch_size,
                    )
                t_fwd_bwd_total += t_fb()

                total_loss += loss
                idx += n

            # ── Sync gradients across actors → step ──────────────────────
            with timer() as t_grad_sync:
                if n_actors > 1:
                    results = self.average_and_apply_gradients(actors)
                else:
                    results = [ray.get(actors[0].clip_and_step.remote())]

        backward_result = results[0]
        log.info(
            "Train done in %.1fs (log_probs=%.1fs fwd_bwd=%.1fs grad_sync=%.1fs) "
            "— loss=%.4f grad_norm=%.4f lr=%.2e",
            t_train(), t_log_probs_total, t_fwd_bwd_total, t_grad_sync(),
            total_loss / n_actors,
            backward_result.grad_norm, backward_result.lr,
        )

        # ── GPU hardware stats ────────────────────────────────────────────
        gpu_stats = ray.get([a.get_gpu_stats.remote() for a in actors])
        gpu_metrics = self._aggregate_gpu_stats(gpu_stats)

        # ── Metrics (reuse old_lps & ref_lps instead of an extra forward pass) ──
        kl_vals = []
        for old_lp, ref_lp in zip(old_lps, ref_lps):
            mask_f = old_lp.mask.float()
            counts = mask_f.sum(-1).clamp(min=1)
            log_ratio = ref_lp.per_token - old_lp.per_token
            pt_kl = (torch.exp(log_ratio) - log_ratio - 1.0) * mask_f
            kl_vals.append(pt_kl.sum(-1) / counts)
        kl_mean = torch.cat(kl_vals, dim=0).mean().item() if kl_vals else 0.0

        reward_groups = rewards.view(-1, G)
        gen_time = max(t_gen(), 1e-6)
        score_time = max(t_score(), 1e-6)

        metrics = {
            "loss": total_loss / n_actors,
            "mean_reward": rewards.mean().item(),
            "reward_std": rewards.std().item(),
            "reward_min": rewards.min().item(),
            "reward_max": rewards.max().item(),
            "reward_best": reward_groups.max(dim=1).values.mean().item(),
            "reward_worst": reward_groups.min(dim=1).values.mean().item(),
            "kl": kl_mean,
            "adv_mean": advantages.mean().item(),
            "adv_std": advantages.std().item(),
            "grad_norm": backward_result.grad_norm,
            "lr": backward_result.lr,
            "mean_completion_len": sum(comp_lengths) / max(len(comp_lengths), 1),
            "mean_length_penalty": penalties.mean().item() if self.length_penalty_per_kb > 0 else 0.0,
            "mean_eos_penalty": eos_penalties.mean().item() if self.eos_penalty > 0 else 0.0,
            "has_eos_rate": has_eos_rate,
            "truncated_rate": 1.0 - has_eos_rate,
            # ── Wall-clock timing breakdown ───────────────────────────
            "time/generation": t_gen(),
            "time/scoring": t_score(),
            "time/train": t_train(),
            "time/train_log_probs": t_log_probs_total,
            "time/train_fwd_bwd": t_fwd_bwd_total,
            "time/train_grad_sync": t_grad_sync(),
            "time/total": t_gen() + t_score() + t_train(),
            "time/generation_pct": t_gen() / (t_gen() + t_score() + t_train()) * 100,
            "time/scoring_pct": t_score() / (t_gen() + t_score() + t_train()) * 100,
            "time/train_pct": t_train() / (t_gen() + t_score() + t_train()) * 100,
            # Per-actor generation times (identifies straggler GPUs)
            "time/gen_actor_mean": sum(actor_gen_times) / max(len(actor_gen_times), 1),
            "time/gen_actor_max": max(actor_gen_times),
            "time/gen_actor_min": min(actor_gen_times),
            # ── Throughput ────────────────────────────────────────────
            "throughput/gen_tokens_per_sec": total_comp_tokens / gen_time,
            "throughput/gen_seqs_per_sec": len(all_completions) / gen_time,
            "throughput/scoring_seqs_per_sec": len(all_completions) / score_time,
        }

        # Merge GPU hardware metrics
        metrics.update(gpu_metrics)
        metrics.update({f"reward/{k}": v
                        for k, v in getattr(scorer, "last_diagnostics", {}).items()})

        wandb_log(metrics, step=self._global_step, prefix="grpo/")

        return metrics

    @staticmethod
    def _aggregate_gpu_stats(
        all_stats: list[dict[str, float]],
    ) -> dict[str, float]:
        """Aggregate GPU stats across actors into wandb-friendly metrics.

        Takes the mean across actors for most metrics, max for peak memory.
        """
        if not all_stats or not all_stats[0]:
            return {}

        keys = all_stats[0].keys()
        metrics: dict[str, float] = {}
        for key in keys:
            vals = [s[key] for s in all_stats if key in s]
            if not vals:
                continue
            if "peak" in key:
                metrics[f"gpu/{key}"] = max(vals)
            else:
                metrics[f"gpu/{key}"] = sum(vals) / len(vals)

        return metrics
