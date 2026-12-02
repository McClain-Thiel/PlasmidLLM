import pytest
import torch

from plasmid_llm.models.hf_plasmid_lm import PlasmidLMConfig, PlasmidLMForCausalLM
from pretraining.collators import right_trim_collator


@pytest.mark.parametrize("mlp_type,kv_heads", [("gelu", 4), ("swiglu", 2)])
def test_right_trim_preserves_real_logits_and_loss(mlp_type, kv_heads):
    torch.manual_seed(7)
    config = PlasmidLMConfig(
        vocab_size=128, hidden_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=kv_heads,
        intermediate_size=128, mlp_type=mlp_type, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = PlasmidLMForCausalLM(config).eval()
    model.model.right_padded_causal = True
    input_ids = torch.arange(64, dtype=torch.long).reshape(2, 32) % 100 + 3
    attention_mask = torch.zeros((2, 32), dtype=torch.long)
    attention_mask[0, :5] = 1
    attention_mask[1, :9] = 1
    labels = input_ids.clone()
    labels[:, :2] = -100
    labels[attention_mask == 0] = -100
    features = [
        {"input_ids": input_ids[i], "attention_mask": attention_mask[i], "labels": labels[i]}
        for i in range(2)
    ]
    trimmed = right_trim_collator(features, bucket_size=8)
    assert trimmed["input_ids"].shape == (2, 16)
    with torch.no_grad():
        full_output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        trimmed_output = model(**trimmed)
    assert torch.allclose(full_output.loss, trimmed_output.loss, atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_output.logits[0, :5], trimmed_output.logits[0, :5], atol=1e-6, rtol=1e-6)
    assert torch.allclose(full_output.logits[1, :9], trimmed_output.logits[1, :9], atol=1e-6, rtol=1e-6)
