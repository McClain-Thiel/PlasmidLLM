"""Tests for GQA, SwiGLU, dropout, and bucketed fast-inference decode."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from plasmid_llm.models.hf_plasmid_lm import PlasmidLMConfig, PlasmidLMForCausalLM


def _make_model(
    *,
    num_heads: int = 8,
    num_kv_heads: int | None = None,
    mlp_type: str = "gelu",
    attention_dropout: float = 0.0,
    hidden_dropout: float = 0.0,
) -> PlasmidLMForCausalLM:
    cfg = PlasmidLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        intermediate_size=192,
        mlp_type=mlp_type,
        attention_dropout=attention_dropout,
        hidden_dropout=hidden_dropout,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return PlasmidLMForCausalLM(cfg)


@pytest.mark.parametrize(
    ("num_kv_heads", "mlp_type"),
    [
        (None, "gelu"),
        (2, "gelu"),
        (2, "swiglu"),
        (4, "swiglu"),
    ],
)
def test_gqa_swiglu_static_cache_matches_eager(num_kv_heads, mlp_type):
    torch.manual_seed(7)
    model = _make_model(num_heads=8, num_kv_heads=num_kv_heads, mlp_type=mlp_type).eval()

    input_ids = torch.tensor(
        [
            [0, 0, 1, 10, 11, 12, 13],
            [1, 20, 21, 22, 23, 24, 25],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    eager = model.generate_simple(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=20,
        temperature=1.0,
        top_k=1,
        eos_token_id=None,
        pad_token_id=0,
        use_static_cache=False,
    )
    fast = model.generate_simple(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=20,
        temperature=1.0,
        top_k=1,
        eos_token_id=None,
        pad_token_id=0,
        use_static_cache=True,
    )
    assert torch.equal(eager, fast)


def test_gqa_swiglu_backward_and_dropout():
    torch.manual_seed(11)
    model = _make_model(
        num_heads=8,
        num_kv_heads=2,
        mlp_type="swiglu",
        attention_dropout=0.1,
        hidden_dropout=0.1,
    ).train()

    x = torch.randint(4, 120, (2, 16))
    labels = x.clone()
    labels[:, :4] = -100
    out = model(input_ids=x, labels=labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Eval mode must be deterministic
    model.eval()
    with torch.no_grad():
        l1 = model(input_ids=x).logits
        l2 = model(input_ids=x).logits
    assert torch.equal(l1, l2)


def test_invalid_gqa_and_mlp_type_rejected():
    with pytest.raises(ValueError, match="divisible"):
        PlasmidLMConfig(num_attention_heads=8, num_key_value_heads=3)
    with pytest.raises(ValueError, match="mlp_type"):
        PlasmidLMConfig(mlp_type="relu")


def test_kv_buckets_monotonic():
    assert PlasmidLMForCausalLM._kv_buckets(256) == [256]
    assert PlasmidLMForCausalLM._kv_buckets(512) == [512]
    assert PlasmidLMForCausalLM._kv_buckets(1500) == [512, 1024, 1500]
    assert PlasmidLMForCausalLM._kv_buckets(4224) == [512, 1024, 2048, 4096, 4224]


def test_backward_compat_with_released_cluster_base():
    ckpt = Path("checkpoints/rigor_20261116/cluster_base_s42")
    if not ckpt.is_dir():
        pytest.skip("Local cluster_base_s42 checkpoint not present")
    model = PlasmidLMForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float32).eval()
    assert model.config.num_key_value_heads == model.config.num_attention_heads
    assert getattr(model.config, "mlp_type", "gelu") == "gelu"

    input_ids = torch.tensor([[0, 10, 20, 30, 40]], dtype=torch.long)
    eager = model.generate_simple(
        input_ids=input_ids, max_new_tokens=12, top_k=1, eos_token_id=1, use_static_cache=False,
    )
    fast = model.generate_simple(
        input_ids=input_ids, max_new_tokens=12, top_k=1, eos_token_id=1, use_static_cache=True,
    )
    assert torch.equal(eager, fast)
