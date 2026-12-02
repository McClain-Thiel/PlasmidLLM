"""Tests for extra-element reward penalties, EOS penalty, and Dr.GRPO loss."""

from __future__ import annotations

import pytest
import torch

from post_training.common.losses import grpo_loss
from post_training.config import PostTrainingConfig
from post_training.scorers.plannotate_v2 import reward_components


def test_extra_element_penalties_default_zero_backward_compat():
    expected = {"<ORI_COLE1>", "<AMR_AMPICILLIN>", "<PROM_T7>"}
    detected = {"<ORI_COLE1>", "<AMR_AMPICILLIN>", "<PROM_T7>", "<ORI_F1>", "<AMR_KANAMYCIN>"}
    intact = {"<AMR_AMPICILLIN>"}

    r_base = reward_components(expected, detected, intact)
    assert r_base["extra_components"] == 2
    assert r_base["extra_ori_amr"] == 2
    assert r_base["extra_penalty"] == 0.0

    r_pen = reward_components(
        expected,
        detected,
        intact,
        extra_component_penalty=0.03,
        extra_ori_amr_penalty=0.08,
        extra_penalty_cap=0.35,
    )
    expected_pen = 2 * 0.03 + 2 * 0.08  # 0.22
    assert r_pen["extra_penalty"] == pytest.approx(expected_pen)
    assert r_pen["reward"] == pytest.approx(max(0.0, r_base["reward"] - expected_pen))


def test_extra_element_penalty_respects_cap_and_zero_when_clean():
    expected = {"<ORI_COLE1>", "<AMR_AMPICILLIN>"}
    clean = reward_components(
        expected,
        expected,
        {"<AMR_AMPICILLIN>"},
        extra_component_penalty=0.05,
        extra_ori_amr_penalty=0.10,
        extra_penalty_cap=0.35,
    )
    assert clean["extra_penalty"] == 0.0
    assert clean["reward"] == pytest.approx(1.0)

    bloated = expected | {
        "<ORI_F1>", "<ORI_SV40>", "<AMR_KANAMYCIN>", "<AMR_CHLORAMPHENICOL>", "<PROM_LAC>",
    }
    r_capped = reward_components(
        expected,
        bloated,
        {"<AMR_AMPICILLIN>"},
        extra_component_penalty=0.05,
        extra_ori_amr_penalty=0.10,
        extra_penalty_cap=0.35,
    )
    assert r_capped["extra_penalty"] == pytest.approx(0.35)


def test_grpo_loss_fixed_max_removes_length_bias():
    # Two sequences with identical per-token log-prob ratio and negative advantage,
    # one short (4 active tokens) and one long (8 active tokens).
    log_probs = torch.full((2, 8), -1.0, requires_grad=True)
    old_log_probs = torch.full((2, 8), -1.0)
    ref_log_probs = torch.full((2, 8), -1.0)
    advantages = torch.tensor([-1.0, -1.0])
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )

    loss_per_seq = grpo_loss(
        log_probs, old_log_probs, ref_log_probs, advantages, mask,
        kl_coef=0.0, length_norm_mode="per_seq",
    )
    loss_per_seq.backward()
    grad_short_per_seq = log_probs.grad[0, 0].item()
    grad_long_per_seq = log_probs.grad[1, 0].item()
    # Under per_seq, longer sequence has half the per-token gradient magnitude!
    assert abs(grad_long_per_seq) == pytest.approx(0.5 * abs(grad_short_per_seq))

    log_probs2 = torch.full((2, 8), -1.0, requires_grad=True)
    loss_fixed = grpo_loss(
        log_probs2, old_log_probs, ref_log_probs, advantages, mask,
        kl_coef=0.0, length_norm_mode="fixed_max",
    )
    loss_fixed.backward()
    grad_short_fixed = log_probs2.grad[0, 0].item()
    grad_long_fixed = log_probs2.grad[1, 0].item()
    # Under fixed_max (Dr.GRPO), every active token gets equal gradient magnitude.
    assert abs(grad_long_fixed) == pytest.approx(abs(grad_short_fixed))


def test_post_training_config_forwards_new_grpo_fields():
    cfg = PostTrainingConfig(
        algorithm="grpo",
        eos_penalty=0.15,
        length_norm_mode="fixed_max",
    )
    kwargs = cfg.algorithm_kwargs()
    assert kwargs["eos_penalty"] == 0.15
    assert kwargs["length_norm_mode"] == "fixed_max"


def test_nonfinite_metric_guard():
    from post_training.runners.run import _nonfinite_metric_names

    valid = {"loss": 0.0, "mean_reward": 0.5, "kl": 0.0, "grad_norm": 1.0}
    assert _nonfinite_metric_names(valid) == []
    assert _nonfinite_metric_names({**valid, "loss": float("nan")}) == ["loss"]
    assert _nonfinite_metric_names({**valid, "grad_norm": float("inf")}) == ["grad_norm"]
    assert _nonfinite_metric_names({}) == ["loss", "mean_reward", "kl", "grad_norm"]
