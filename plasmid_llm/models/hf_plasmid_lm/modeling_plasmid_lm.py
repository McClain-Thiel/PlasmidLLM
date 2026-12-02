"""HuggingFace-compatible PlasmidLM model for use with AutoModelForCausalLM and vLLM."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_plasmid_lm import PlasmidLMConfig
from .moe import PlasmidLMSparseMoE


def _rope_freqs(dim: int, max_len: int, base: float) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0) -> torch.Tensor:
    S = x.shape[2]
    cos = cos[offset:offset + S].unsqueeze(0).unsqueeze(0)
    sin = sin[offset:offset + S].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class PlasmidLMAttention(nn.Module):
    def __init__(self, config: PlasmidLMConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.attn_dropout = float(getattr(config, "attention_dropout", 0.0))
        self.hidden_dropout = float(getattr(config, "hidden_dropout", 0.0))
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        position_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, S, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        dtype = q.dtype
        q = _apply_rope(q, rope_cos, rope_sin, offset=position_offset).to(dtype)
        k = _apply_rope(k, rope_cos, rope_sin, offset=position_offset).to(dtype)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)
        new_kv = (k, v)

        dropout_p = self.attn_dropout if self.training else 0.0
        use_gqa = self.num_kv_heads != self.num_heads
        if attention_mask is not None:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=dropout_p, enable_gqa=use_gqa,
            )
        else:
            use_causal = past_key_value is None
            attn = F.scaled_dot_product_attention(
                q, k, v, is_causal=use_causal, dropout_p=dropout_p, enable_gqa=use_gqa,
            )
        out = self.o_proj(attn.transpose(1, 2).reshape(B, S, -1))
        if self.hidden_dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.hidden_dropout, training=True)
        return out, new_kv


class PlasmidLMMLP(nn.Module):
    def __init__(self, config: PlasmidLMConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = nn.GELU()
        self.hidden_dropout = float(getattr(config, "hidden_dropout", 0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(self.act(self.up_proj(x)))
        if self.hidden_dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.hidden_dropout, training=True)
        return out


class PlasmidLMSwiGLUMLP(nn.Module):
    """Gated SiLU (SwiGLU) FFN for improved capacity per FLOP when scaling."""

    def __init__(self, config: PlasmidLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.hidden_dropout = float(getattr(config, "hidden_dropout", 0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        if self.hidden_dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.hidden_dropout, training=True)
        return out


class PlasmidLMDecoderLayer(nn.Module):
    def __init__(self, config: PlasmidLMConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = PlasmidLMAttention(config)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.use_moe = config.use_moe
        if self.use_moe:
            self.moe = PlasmidLMSparseMoE(config)
        elif getattr(config, "mlp_type", "gelu") == "swiglu":
            self.mlp = PlasmidLMSwiGLUMLP(config)
        else:
            self.mlp = PlasmidLMMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        position_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, new_kv = self.self_attn(hidden_states, rope_cos, rope_sin, past_key_value, position_offset, attention_mask)
        hidden_states = residual + attn_out

        residual = hidden_states
        if self.use_moe:
            moe_out, aux_loss = self.moe(self.post_attention_layernorm(hidden_states))
            hidden_states = residual + moe_out
        else:
            hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
            aux_loss = torch.tensor(0.0, device=hidden_states.device)
        return hidden_states, new_kv, aux_loss


class PlasmidLMPreTrainedModel(PreTrainedModel):
    config_class = PlasmidLMConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, PlasmidLMModel):
            module.gradient_checkpointing = value


class PlasmidLMModel(PlasmidLMPreTrainedModel):
    """Base model (backbone) — returned by AutoModel."""

    def __init__(self, config: PlasmidLMConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([PlasmidLMDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Lazy RoPE: computed on first forward call to ensure correct device
        # placement after from_pretrained (which uses meta device tensors).
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

        self.gradient_checkpointing = False
        self.right_padded_causal = False
        self.post_init()

    def _init_rope(self, device: torch.device) -> None:
        """Compute and cache RoPE cos/sin on the given device."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        # Generation may initialize these buffers before an RL training step.
        # Autograd must be able to save them even when their first use is inference.
        with torch.inference_mode(False):
            cos, sin = _rope_freqs(head_dim, self.config.max_position_embeddings, self.config.rope_theta)
            self.register_buffer("rope_cos", cos.to(device), persistent=False)
            self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _build_4d_attention_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        seq_len: int,
        past_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Build a 4D causal+padding mask for SDPA.

        Returns (B, 1, S, S+past) float mask with 0 for attend and -inf for ignore,
        or None if no masking is needed (no padding, no past KV).
        """
        if attention_mask is None and past_seq_len == 0:
            # No padding and no cache — SDPA's is_causal=True handles this
            return None

        total_len = past_seq_len + seq_len
        # Causal mask: each query position can attend to itself and all prior positions
        causal = torch.triu(
            torch.full((seq_len, total_len), float("-inf"), device=device, dtype=dtype),
            diagonal=past_seq_len + 1,
        )  # (S, S+past)
        mask_4d = causal.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S+past)

        if attention_mask is not None:
            # attention_mask is (B, total_len) with 1=attend, 0=ignore
            # Use a large finite negative instead of -inf for padding mask.
            # With left-padding, the first padding positions can only attend
            # to other padding positions (causal blocks future). If we use
            # -inf, ALL keys are blocked → softmax([-inf,...]) = NaN.
            # Using min_dtype keeps at least the self-attention score finite,
            # so softmax produces a valid (though meaningless) output.
            min_dtype = torch.finfo(dtype).min
            pad_mask = torch.where(
                attention_mask[:, None, None, :].bool(),
                torch.zeros(1, device=device, dtype=dtype),
                torch.tensor(min_dtype, device=device, dtype=dtype),
            )  # (B, 1, 1, total_len)
            mask_4d = mask_4d + pad_mask

        return mask_4d

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[list] = None,
        position_offset: int = 0,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, list, torch.Tensor]:
        # Lazy RoPE init: compute on first forward for correct device placement
        if self.rope_cos is None:
            self._init_rope(input_ids.device)

        hidden_states = self.embed_tokens(input_ids)

        past_seq_len = past_key_values[0][0].shape[2] if past_key_values else 0
        effective_mask = (
            None
            if (self.right_padded_causal and past_seq_len == 0 and not self.config.use_moe)
            else attention_mask
        )
        mask_4d = self._build_4d_attention_mask(
            effective_mask, input_ids.shape[1], past_seq_len,
            input_ids.device, hidden_states.dtype,
        )

        new_kv_caches = []
        total_aux_loss = torch.tensor(0.0, device=input_ids.device)
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values else None
            if self.gradient_checkpointing and self.training:
                # Gradient checkpointing recomputes activations on backward — no past_kv during training
                def make_ckpt_fn(layer_module):
                    def fn(h, cos, sin):
                        out, kv, aux = layer_module(h, cos, sin, None, 0)
                        return out, kv[0], kv[1], aux
                    return fn
                hidden_states, k, v, layer_aux = torch.utils.checkpoint.checkpoint(
                    make_ckpt_fn(layer), hidden_states, self.rope_cos, self.rope_sin,
                    use_reentrant=False,
                )
                new_kv = (k, v)
            else:
                hidden_states, new_kv, layer_aux = layer(
                    hidden_states, self.rope_cos, self.rope_sin, past_kv, position_offset, mask_4d
                )
            new_kv_caches.append(new_kv)
            total_aux_loss = total_aux_loss + layer_aux
        hidden_states = self.norm(hidden_states)
        return hidden_states, new_kv_caches, total_aux_loss

    def decode_one_token(
        self,
        token_ids: torch.Tensor,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        cache_pos: torch.Tensor,
        rope_cos_slice: Optional[torch.Tensor] = None,
        rope_sin_slice: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Decode a single token for CUDA graph capture or static KV cache replay.

        All arguments are tensors (except optional static ``kv_len`` bucket slice)
        to enable graph capture. The KV cache and attention mask are updated
        in-place via scatter.

        Args:
            token_ids: (B, 1) token IDs.
            k_caches: List of (B, H_kv, max_seq_len, D) pre-allocated key caches.
            v_caches: List of (B, H_kv, max_seq_len, D) pre-allocated value caches.
            cache_pos: (1,) or scalar tensor — current write position in cache.
            rope_cos_slice: Optional (1, 1, 1, D//2) RoPE cos for current position.
            rope_sin_slice: Optional (1, 1, 1, D//2) RoPE sin for current position.
            attn_mask: (B, 1, 1, max_seq_len) or (1, 1, 1, max_seq_len) mask with
                0=attend, large-negative=ignore.
            kv_len: Optional active KV prefix length (<= max_seq_len). When set,
                SDPA only reads ``k_caches[i][:, :, :kv_len, :]`` and
                ``attn_mask[:, :, :, :kv_len]``, cutting memory bandwidth on
                short/intermediate decode steps.

        Returns:
            hidden_states: (B, 1, H) output hidden states.
        """
        hidden_states = self.embed_tokens(token_ids)
        B = hidden_states.shape[0]
        pos_idx = cache_pos.reshape(1)

        if rope_cos_slice is None or rope_sin_slice is None:
            rope_cos_slice = self.rope_cos.index_select(0, pos_idx).view(1, 1, 1, -1)
            rope_sin_slice = self.rope_sin.index_select(0, pos_idx).view(1, 1, 1, -1)

        if attn_mask is not None:
            mask_pos = pos_idx.view(1, 1, 1, 1).expand(attn_mask.shape[0], 1, 1, 1)
            attn_mask.scatter_(3, mask_pos, 0.0)
            use_slice = kv_len is not None and kv_len < attn_mask.shape[3]
            active_mask = attn_mask[:, :, :, :kv_len] if use_slice else attn_mask
        else:
            use_slice = kv_len is not None and kv_len < k_caches[0].shape[2]
            active_mask = None

        for i, layer in enumerate(self.layers):
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)

            attn_mod = layer.self_attn
            q = attn_mod.q_proj(hidden_states).view(B, 1, attn_mod.num_heads, attn_mod.head_dim).transpose(1, 2)
            k = attn_mod.k_proj(hidden_states).view(B, 1, attn_mod.num_kv_heads, attn_mod.head_dim).transpose(1, 2)
            v = attn_mod.v_proj(hidden_states).view(B, 1, attn_mod.num_kv_heads, attn_mod.head_dim).transpose(1, 2)

            dtype = q.dtype
            q1, q2 = q[..., ::2], q[..., 1::2]
            q = torch.stack([q1 * rope_cos_slice - q2 * rope_sin_slice,
                             q1 * rope_sin_slice + q2 * rope_cos_slice], dim=-1).flatten(-2).to(dtype)
            k1, k2 = k[..., ::2], k[..., 1::2]
            k = torch.stack([k1 * rope_cos_slice - k2 * rope_sin_slice,
                             k1 * rope_sin_slice + k2 * rope_cos_slice], dim=-1).flatten(-2).to(dtype)

            # Write new K/V into static cache at cache_pos (in-place)
            pos = pos_idx.view(1, 1, 1, 1).expand(B, attn_mod.num_kv_heads, 1, attn_mod.head_dim)
            k_caches[i].scatter_(2, pos, k)
            v_caches[i].scatter_(2, pos, v)

            k_view = k_caches[i][:, :, :kv_len, :] if use_slice else k_caches[i]
            v_view = v_caches[i][:, :, :kv_len, :] if use_slice else v_caches[i]

            use_gqa = attn_mod.num_kv_heads != attn_mod.num_heads
            if use_gqa and not q.is_cuda:
                groups = attn_mod.num_heads // attn_mod.num_kv_heads
                k_view = k_view.repeat_interleave(groups, dim=1)
                v_view = v_view.repeat_interleave(groups, dim=1)
                use_gqa = False
            attn = F.scaled_dot_product_attention(
                q, k_view, v_view, attn_mask=active_mask, enable_gqa=use_gqa,
            )
            attn_out = attn_mod.o_proj(attn.transpose(1, 2).reshape(B, 1, -1))
            hidden_states = residual + attn_out

            residual = hidden_states
            if layer.use_moe:
                moe_out, _ = layer.moe(layer.post_attention_layernorm(hidden_states))
                hidden_states = residual + moe_out
            else:
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        hidden_states = self.norm(hidden_states)
        return hidden_states


class PlasmidLMForCausalLM(PlasmidLMPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    # The loss is a microbatch mean; Trainer must divide during accumulation.
    accepts_loss_kwargs = False

    def __init__(self, config: PlasmidLMConfig):
        super().__init__(config)
        self.model = PlasmidLMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._decode_cache: dict[tuple, dict] = {}

        self.post_init()

    def clear_decode_cache(self) -> None:
        """Release cached static KV buffers and CUDA decode graphs."""
        self._decode_cache.clear()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        has_cache = False
        if past_key_values is not None:
            if isinstance(past_key_values, DynamicCache):
                has_cache = past_key_values.get_seq_length() > 0
            elif isinstance(past_key_values, list):
                has_cache = len(past_key_values) > 0 and past_key_values[0] is not None
        if has_cache:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": True,
        }

    def _convert_cache_to_list(self, past_key_values) -> Optional[list]:
        """Convert DynamicCache to list of (k, v) tuples for our model."""
        if past_key_values is None:
            return None
        if isinstance(past_key_values, list):
            return past_key_values
        if isinstance(past_key_values, DynamicCache):
            if past_key_values.get_seq_length() == 0:
                return None
            return [(layer.keys, layer.values) for layer in past_key_values.layers]
        return None

    def _convert_list_to_cache(self, kv_list: list) -> DynamicCache:
        """Convert list of (k, v) tuples to DynamicCache."""
        cache = DynamicCache()
        for i, (k, v) in enumerate(kv_list):
            cache.update(k, v, layer_idx=i)
        return cache

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        kv_list = self._convert_cache_to_list(past_key_values)

        position_offset = 0
        if kv_list is not None:
            position_offset = kv_list[0][0].shape[2]

        hidden_states, new_kv_list, aux_loss = self.model(
            input_ids, kv_list, position_offset, attention_mask=attention_mask
        )
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = loss + self.config.aux_loss_coef * aux_loss

        new_cache = None
        if use_cache:
            new_cache = self._convert_list_to_cache(new_kv_list)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=new_cache,
        )

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        """Sample next token from raw logits with optional top-k and top-p filtering."""
        if top_k == 1 or temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        scaled = logits / max(temperature, 1e-7)
        if top_k > 0:
            k = min(top_k, scaled.size(-1))
            topk_vals, _ = torch.topk(scaled, k)
            scaled = scaled.masked_fill(scaled < topk_vals[:, [-1]], float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(probs_sorted, dim=-1)
            sorted_mask = cumulative_probs - probs_sorted >= top_p
            sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
            scaled = sorted_logits.scatter(1, sorted_indices, sorted_logits)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, 1)

    @staticmethod
    def _kv_buckets(max_seq_len: int) -> list[int]:
        """Progressive KV attention buckets to avoid scanning unused cache slots."""
        buckets = [b for b in (512, 1024, 2048, 4096, 8192, 16384) if b < max_seq_len]
        buckets.append(max_seq_len)
        return buckets

    def _get_or_build_cuda_decode_state(
        self,
        batch_size: int,
        max_seq_len: int,
        cache_dtype: torch.dtype,
        logits_dtype: torch.dtype,
        vocab_size: int,
        device: torch.device,
        ac_enabled: bool,
        ac_dtype: torch.dtype,
    ) -> dict:
        """Return persistent static KV buffers + bucketed CUDA graphs for (B, max_seq_len).

        Reuses buffers and captured graphs across repeated generate_simple() calls
        (e.g. consecutive GRPO steps) as long as parameter storage pointers remain
        unchanged (in-place optimizer steps preserve data_ptr).
        """
        num_layers = self.config.num_hidden_layers
        num_kv_heads = getattr(self.config, "num_key_value_heads", None) or self.config.num_attention_heads
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        weight_sig = (
            self.model.embed_tokens.weight.data_ptr(),
            self.lm_head.weight.data_ptr(),
            self.model.rope_cos.data_ptr(),
        )
        key = (batch_size, max_seq_len, cache_dtype, logits_dtype, device, ac_enabled, ac_dtype)
        state = self._decode_cache.get(key)
        if state is not None and state["weight_sig"] == weight_sig:
            return state

        # Keep cache bounded so varying batch/length shapes don't accumulate VRAM.
        if len(self._decode_cache) >= 2:
            self._decode_cache.clear()

        k_caches = [
            torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, device=device, dtype=cache_dtype)
            for _ in range(num_layers)
        ]
        v_caches = [
            torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, device=device, dtype=cache_dtype)
            for _ in range(num_layers)
        ]
        mask_val = torch.finfo(cache_dtype).min
        static_attn_mask = torch.full(
            (batch_size, 1, 1, max_seq_len), mask_val, device=device, dtype=cache_dtype,
        )
        static_token = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        static_cache_pos = torch.zeros((1,), dtype=torch.long, device=device)
        static_logits_out = torch.zeros((batch_size, vocab_size), device=device, dtype=logits_dtype)

        buckets = self._kv_buckets(max_seq_len)
        graphs: dict[int, torch.cuda.CUDAGraph] = {}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
            for bucket_len in buckets:
                for _ in range(2):
                    static_cache_pos.fill_(0)
                    h = self.model.decode_one_token(
                        static_token, k_caches, v_caches, static_cache_pos,
                        attn_mask=static_attn_mask, kv_len=bucket_len,
                    )
                    static_logits_out.copy_(self.lm_head(h).squeeze(1))
                    static_cache_pos.add_(1)
        torch.cuda.current_stream().wait_stream(s)

        for bucket_len in buckets:
            static_attn_mask.fill_(mask_val)
            static_cache_pos.fill_(0)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
                h = self.model.decode_one_token(
                    static_token, k_caches, v_caches, static_cache_pos,
                    attn_mask=static_attn_mask, kv_len=bucket_len,
                )
                static_logits_out.copy_(self.lm_head(h).squeeze(1))
                static_cache_pos.add_(1)
            graphs[bucket_len] = g
        torch.cuda.current_stream().wait_stream(s)

        state = {
            "weight_sig": weight_sig,
            "k_caches": k_caches,
            "v_caches": v_caches,
            "static_attn_mask": static_attn_mask,
            "static_token": static_token,
            "static_cache_pos": static_cache_pos,
            "static_logits_out": static_logits_out,
            "buckets": buckets,
            "graphs": graphs,
        }
        self._decode_cache[key] = state
        return state

    @torch.inference_mode()
    def generate_simple(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.0,
        attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        use_static_cache: bool = True,
    ) -> torch.Tensor:
        """Fast autoregressive generation with static KV cache, bucketed CUDA graphs, and left-padding support.

        Args:
            input_ids: (B, S) token IDs, left-padded if batched.
            max_new_tokens: Maximum tokens to generate per sequence.
            temperature: Sampling temperature.
            top_k: If >0, keep only top-k logits before sampling.
            top_p: If >0, nucleus sampling — keep smallest set with cumulative prob >= top_p.
            attention_mask: (B, S) mask with 1=real, 0=pad. Required for left-padded inputs.
            eos_token_id: If set, stop each sequence when this token is generated.
            pad_token_id: Token to fill finished sequences with. Defaults to eos_token_id.
            use_static_cache: Use pre-allocated static KV cache and persistent bucketed CUDA graphs when on CUDA.
        """
        if max_new_tokens <= 0:
            return input_ids

        B = input_ids.shape[0]
        device = input_ids.device

        if pad_token_id is None:
            pad_token_id = eos_token_id if eos_token_id is not None else 0

        if not use_static_cache:
            hidden_states, kv_caches, _ = self.model(
                input_ids, attention_mask=attention_mask,
            )
            logits = self.lm_head(hidden_states[:, -1:, :]).squeeze(1)
            cur_len = input_ids.shape[1]
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            generated_tokens = []
            for _ in range(max_new_tokens):
                next_token = self._sample_next_token(logits, temperature, top_k, top_p)
                next_token = torch.where(finished.unsqueeze(1), pad_token_id, next_token)
                generated_tokens.append(next_token)
                if eos_token_id is not None:
                    finished = finished | (next_token.squeeze(1) == eos_token_id)
                    if finished.all():
                        break
                if attention_mask is not None:
                    attention_mask = torch.cat([
                        attention_mask,
                        torch.ones((B, 1), dtype=attention_mask.dtype, device=device),
                    ], dim=1)
                hidden_states, kv_caches, _ = self.model(
                    next_token, kv_caches, cur_len, attention_mask=attention_mask,
                )
                logits = self.lm_head(hidden_states).squeeze(1)
                cur_len += 1
            if generated_tokens:
                return torch.cat([input_ids, torch.cat(generated_tokens, dim=1)], dim=1)
            return input_ids

        prefill_len = input_ids.shape[1]
        max_seq_len = prefill_len + max_new_tokens
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        if self.model.rope_cos is None or self.model.rope_cos.shape[0] < max_seq_len:
            with torch.inference_mode(False):
                rope_len = max(max_seq_len, self.config.max_position_embeddings)
                cos, sin = _rope_freqs(head_dim, rope_len, self.config.rope_theta)
                self.model.register_buffer("rope_cos", cos.to(device), persistent=False)
                self.model.register_buffer("rope_sin", sin.to(device), persistent=False)

        # Prefill with full left-padding mask support.
        hidden_states, kv_list, _ = self.model(input_ids, attention_mask=attention_mask)
        logits = self.lm_head(hidden_states[:, -1:, :]).squeeze(1)

        cache_dtype = kv_list[0][0].dtype
        num_kv_heads = getattr(self.config, "num_key_value_heads", None) or self.config.num_attention_heads
        num_layers = self.config.num_hidden_layers
        mask_val = torch.finfo(cache_dtype).min

        use_cuda_graph = (
            input_ids.is_cuda
            and not self.config.use_moe
            and not self.lm_head._forward_hooks
        )
        if use_cuda_graph:
            # Round cache capacity up to 128-token multiple so nearby prompt lengths share one graph.
            cap_len = ((max_seq_len + 127) // 128) * 128
            ac_enabled = torch.is_autocast_enabled("cuda")
            ac_dtype = torch.get_autocast_dtype("cuda")
            state = self._get_or_build_cuda_decode_state(
                batch_size=B,
                max_seq_len=cap_len,
                cache_dtype=cache_dtype,
                logits_dtype=logits.dtype,
                vocab_size=logits.shape[-1],
                device=device,
                ac_enabled=ac_enabled,
                ac_dtype=ac_dtype,
            )
            k_caches = state["k_caches"]
            v_caches = state["v_caches"]
            static_attn_mask = state["static_attn_mask"]
            static_token = state["static_token"]
            static_cache_pos = state["static_cache_pos"]
            static_logits_out = state["static_logits_out"]
            buckets = state["buckets"]
            graphs = state["graphs"]

            for i, (k, v) in enumerate(kv_list):
                k_caches[i][:, :, :prefill_len, :].copy_(k)
                v_caches[i][:, :, :prefill_len, :].copy_(v)
            static_attn_mask.fill_(mask_val)
            if attention_mask is not None:
                static_attn_mask[:, 0, 0, :prefill_len] = torch.where(
                    attention_mask.bool(), 0.0, mask_val,
                )
            else:
                static_attn_mask[:, :, :, :prefill_len] = 0.0
            static_cache_pos.fill_(prefill_len)
            bucket_idx = 0
            while bucket_idx + 1 < len(buckets) and prefill_len >= buckets[bucket_idx]:
                bucket_idx += 1
        else:
            k_caches = [
                torch.zeros(B, num_kv_heads, max_seq_len, head_dim, device=device, dtype=cache_dtype)
                for _ in range(num_layers)
            ]
            v_caches = [
                torch.zeros(B, num_kv_heads, max_seq_len, head_dim, device=device, dtype=cache_dtype)
                for _ in range(num_layers)
            ]
            for i, (k, v) in enumerate(kv_list):
                k_caches[i][:, :, :prefill_len, :] = k
                v_caches[i][:, :, :prefill_len, :] = v

            static_attn_mask = torch.full(
                (B, 1, 1, max_seq_len), mask_val, device=device, dtype=cache_dtype,
            )
            if attention_mask is not None:
                static_attn_mask[:, 0, 0, :prefill_len] = torch.where(
                    attention_mask.bool(), 0.0, mask_val,
                )
            else:
                static_attn_mask[:, :, :, :prefill_len] = 0.0
            pos_ids = torch.arange(prefill_len, max_seq_len, dtype=torch.long, device=device)
            buckets = self._kv_buckets(max_seq_len)
            bucket_idx = 0
            while bucket_idx + 1 < len(buckets) and prefill_len >= buckets[bucket_idx]:
                bucket_idx += 1

        finished = torch.zeros(B, dtype=torch.bool, device=device)
        eos_step = torch.full((B,), max_new_tokens - 1, dtype=torch.long, device=device)
        generated_tokens = []
        has_hooks = bool(self.lm_head._forward_hooks)

        for step in range(max_new_tokens):
            next_token = self._sample_next_token(logits, temperature, top_k, top_p)
            next_token = torch.where(finished.unsqueeze(1), pad_token_id, next_token)
            generated_tokens.append(next_token)

            if eos_token_id is not None:
                newly_finished = (~finished) & (next_token.squeeze(1) == eos_token_id)
                eos_step = torch.where(newly_finished, step, eos_step)
                finished = finished | newly_finished
                if use_cuda_graph:
                    if (step + 1) % 64 == 0 and bool(finished.all()):
                        break
                elif bool(finished.all()):
                    break

            if step == max_new_tokens - 1 and not has_hooks:
                break

            cur_pos = prefill_len + step
            if cur_pos >= buckets[bucket_idx]:
                bucket_idx += 1

            if use_cuda_graph:
                static_token.copy_(next_token)
                graphs[buckets[bucket_idx]].replay()
                logits = static_logits_out
            else:
                h = self.model.decode_one_token(
                    next_token, k_caches, v_caches, pos_ids[step : step + 1],
                    attn_mask=static_attn_mask, kv_len=buckets[bucket_idx],
                )
                logits = self.lm_head(h).squeeze(1)

        if eos_token_id is not None and generated_tokens and bool(finished.all()):
            n_keep = int(eos_step.max().item()) + 1
            generated_tokens = generated_tokens[:n_keep]

        if generated_tokens:
            return torch.cat([input_ids, torch.cat(generated_tokens, dim=1)], dim=1)
        return input_ids

    @torch.inference_mode()
    def generate_compiled(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.0,
        attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Delegate to static-KV-cache / CUDA-graph generate_simple()."""
        return self.generate_simple(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            attention_mask=attention_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            use_static_cache=True,
        )
