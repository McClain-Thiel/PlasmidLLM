"""NVIDIA GPU benchmark: (1) fast-inference decode throughput and (2) 19.3M vs 61M scaling pilot.

Designed to run either locally on a CUDA GPU or remotely via Hugging Face Jobs
with hf://buckets/McClain/PlasmidRL mounted at /data.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from plasmid_llm.models.hf_plasmid_lm import (
    PlasmidKmerTokenizer,
    PlasmidLMConfig,
    PlasmidLMForCausalLM,
    build_kmer_vocab,
)


def _bench_old_uncached_cuda_graph(
    model: PlasmidLMForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    n_calls: int = 3,
) -> dict:
    """Reproduce the previous uncached, unbucketed full-max_seq_len CUDA graph path."""
    device = input_ids.device
    B, prefill_len = input_ids.shape
    max_seq_len = prefill_len + max_new_tokens
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    num_kv_heads = getattr(model.config, "num_key_value_heads", None) or model.config.num_attention_heads
    num_layers = model.config.num_hidden_layers

    times = []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_calls):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            hidden_states, kv_list, _ = model.model(input_ids, attention_mask=attention_mask)
            logits = model.lm_head(hidden_states[:, -1:, :]).squeeze(1)
            cache_dtype = kv_list[0][0].dtype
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
            mask_val = torch.finfo(cache_dtype).min
            static_attn_mask = torch.full((B, 1, 1, max_seq_len), mask_val, device=device, dtype=cache_dtype)
            static_attn_mask[:, 0, 0, :prefill_len] = torch.where(attention_mask.bool(), 0.0, mask_val)

            static_token = torch.zeros((B, 1), dtype=torch.long, device=device)
            static_cache_pos = torch.full((1,), prefill_len, dtype=torch.long, device=device)
            static_logits_out = torch.zeros((B, logits.shape[-1]), device=device, dtype=logits.dtype)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    static_cache_pos.fill_(prefill_len)
                    h = model.model.decode_one_token(
                        static_token, k_caches, v_caches, static_cache_pos,
                        attn_mask=static_attn_mask, kv_len=None,
                    )
                    static_logits_out.copy_(model.lm_head(h).squeeze(1))
                    static_cache_pos.add_(1)
            torch.cuda.current_stream().wait_stream(s)
            static_attn_mask[:, :, :, prefill_len:] = mask_val
            static_cache_pos.fill_(prefill_len)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model.decode_one_token(
                    static_token, k_caches, v_caches, static_cache_pos,
                    attn_mask=static_attn_mask, kv_len=None,
                )
                static_logits_out.copy_(model.lm_head(h).squeeze(1))
                static_cache_pos.add_(1)
            torch.cuda.current_stream().wait_stream(s)
            static_attn_mask[:, :, :, prefill_len:] = mask_val
            static_cache_pos.fill_(prefill_len)

            for step in range(max_new_tokens):
                next_tok = model._sample_next_token(logits, temperature=0.3, top_k=0, top_p=0.95)
                if step == max_new_tokens - 1:
                    break
                static_token.copy_(next_tok)
                g.replay()
                logits = static_logits_out
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    steady_s = sum(times[1:]) / max(len(times) - 1, 1)
    return {
        "first_call_s": times[0],
        "steady_call_s": steady_s,
        "steady_tok_per_s": (B * max_new_tokens) / steady_s,
    }


def benchmark_inference() -> list[dict]:
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    B = 64
    prefill_len = 24
    max_new_tokens = 2048
    n_calls = 3

    torch.manual_seed(42)
    input_ids = torch.randint(10, 4000, (B, prefill_len), device=device)
    attention_mask = torch.ones((B, prefill_len), dtype=torch.long, device=device)
    attention_mask[:16, :4] = 0

    configs = {
        "19m_mha_gelu": PlasmidLMConfig(
            vocab_size=4208, hidden_size=384, num_hidden_layers=10,
            num_attention_heads=8, num_key_value_heads=8, intermediate_size=1536,
            mlp_type="gelu", max_position_embeddings=16384,
            pad_token_id=3, bos_token_id=0, eos_token_id=1,
        ),
        "61m_gqa_swiglu": PlasmidLMConfig(
            vocab_size=4208, hidden_size=576, num_hidden_layers=14,
            num_attention_heads=9, num_key_value_heads=3, intermediate_size=1536,
            mlp_type="swiglu", max_position_embeddings=16384,
            pad_token_id=3, bos_token_id=0, eos_token_id=1,
        ),
    }

    rows = []
    for name, cfg in configs.items():
        model = PlasmidLMForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        n_params = sum(p.numel() for p in model.parameters())

        old_res = _bench_old_uncached_cuda_graph(model, input_ids, attention_mask, max_new_tokens, n_calls=n_calls)
        rows.append({
            "gpu": gpu_name, "model": name, "params_m": round(n_params / 1e6, 2),
            "mode": "old_uncached_unbucketed_graph", "batch_size": B, "max_new_tokens": max_new_tokens,
            **old_res,
        })

        model.clear_decode_cache()
        new_times = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(n_calls):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model.generate_simple(
                    input_ids=input_ids, attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens, temperature=0.3, top_k=0, top_p=0.95,
                    eos_token_id=None, pad_token_id=3, use_static_cache=True,
                )
                torch.cuda.synchronize()
                new_times.append(time.perf_counter() - t0)
        steady_s = sum(new_times[1:]) / max(len(new_times) - 1, 1)
        rows.append({
            "gpu": gpu_name, "model": name, "params_m": round(n_params / 1e6, 2),
            "mode": "new_cached_bucketed_graph", "batch_size": B, "max_new_tokens": max_new_tokens,
            "first_call_s": new_times[0], "steady_call_s": steady_s,
            "steady_tok_per_s": (B * max_new_tokens) / steady_s,
        })
        del model
        torch.cuda.empty_cache()

    return rows


class _FastClusterDataset(Dataset):
    def __init__(self, parquet_path: Path, tokenizer: PlasmidKmerTokenizer, max_seq_len: int = 2048,
                 circular_rotation: bool = False, limit: int | None = None):
        table = pq.read_table(parquet_path, columns=["prompt", "sequence"])
        self.prompts = table.column("prompt").to_pylist()
        self.seqs = table.column("sequence").to_pylist()
        if limit is not None:
            self.prompts = self.prompts[:limit]
            self.seqs = self.seqs[:limit]
        self.tok = tokenizer
        self.max_seq_len = max_seq_len
        self.circular_rotation = circular_rotation
        self.pad_id = tokenizer.pad_token_id
        self.eos_id = tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        prompt = self.prompts[idx]
        seq = self.seqs[idx]
        if self.circular_rotation and len(seq) > 1:
            off = torch.randint(len(seq), ()).item()
            seq = seq[off:] + seq[:off]
        p_ids = self.tok.encode_fast(prompt)
        s_ids = self.tok.encode_fast(seq)
        ids = (p_ids + s_ids + [self.eos_id])[: self.max_seq_len]
        p_len = min(len(p_ids), len(ids))
        labels = [-100] * p_len + ids[p_len:]
        pad_len = self.max_seq_len - len(ids)
        ids = ids + [self.pad_id] * pad_len
        labels = labels + [-100] * pad_len
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def run_scaling_pilot(split_dir: Path, special_tokens_path: Path, steps: int = 400) -> list[dict]:
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    special_tokens = [
        line.strip() for line in special_tokens_path.read_text().splitlines() if line.strip()
    ]
    vocab = build_kmer_vocab(special_tokens, k=6)
    vocab_path = Path("/tmp/vocab_pilot.json")
    vocab_path.write_text(json.dumps(vocab))
    tok = PlasmidKmerTokenizer(str(vocab_path), k=6, stride=3)
    padded_vocab = ((tok.vocab_size + 7) // 8) * 8

    # Fixed 1,024-row validation subset from cluster_v3/validation.parquet for fast, exact comparison
    train_ds = _FastClusterDataset(split_dir / "train.parquet", tok, max_seq_len=2048, circular_rotation=True)
    val_ds = _FastClusterDataset(split_dir / "validation.parquet", tok, max_seq_len=2048, circular_rotation=False, limit=1024)

    archs = [
        (
            "19m_mha_gelu",
            PlasmidLMConfig(
                vocab_size=padded_vocab, hidden_size=384, num_hidden_layers=10,
                num_attention_heads=8, num_key_value_heads=8, intermediate_size=1536,
                mlp_type="gelu", max_position_embeddings=16384,
                pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
            ),
            3e-4,
        ),
        (
            "61m_gqa_swiglu",
            PlasmidLMConfig(
                vocab_size=padded_vocab, hidden_size=576, num_hidden_layers=14,
                num_attention_heads=9, num_key_value_heads=3, intermediate_size=1536,
                mlp_type="swiglu", attention_dropout=0.05, hidden_dropout=0.05,
                max_position_embeddings=16384,
                pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
            ),
            2.5e-4,
        ),
    ]

    results = []
    microbatch = 8
    accum = 8  # effective batch = 64

    for name, cfg, lr in archs:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        model = PlasmidLMForCausalLM(cfg).to(device)
        model.model.right_padded_causal = True
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

        gen = torch.Generator().manual_seed(42)
        train_loader = DataLoader(train_ds, batch_size=microbatch, shuffle=True, generator=gen, num_workers=2, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

        it = iter(train_loader)
        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            # Linear warmup 50 steps + cosine decay
            if step <= 50:
                cur_lr = lr * (step / 50.0)
            else:
                prog = (step - 50) / max(steps - 50, 1)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(train_loader)
                    batch = next(it)
                ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=ids, labels=labels).loss / accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (200, steps):
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                model.eval()
                val_loss_sum = 0.0
                val_tokens = 0
                val_correct = 0
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for vb in val_loader:
                        v_ids = vb["input_ids"].to(device, non_blocking=True)
                        v_labels = vb["labels"].to(device, non_blocking=True)
                        logits = model(input_ids=v_ids).logits
                        s_logits = logits[:, :-1, :].contiguous()
                        s_labels = v_labels[:, 1:].contiguous()
                        mask = s_labels != -100
                        n_tok = int(mask.sum().item())
                        if n_tok > 0:
                            val_loss_sum += float(
                                F.cross_entropy(
                                    s_logits.view(-1, s_logits.size(-1)),
                                    s_labels.view(-1),
                                    ignore_index=-100,
                                    reduction="sum",
                                ).item()
                            )
                            val_correct += int((s_logits.argmax(dim=-1)[mask] == s_labels[mask]).sum().item())
                            val_tokens += n_tok
                val_loss = val_loss_sum / max(val_tokens, 1)
                val_acc = val_correct / max(val_tokens, 1)
                row = {
                    "gpu": gpu_name,
                    "model": name,
                    "params_m": round(n_params / 1e6, 2),
                    "step": step,
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(math.exp(min(val_loss, 20.0)), 3),
                    "val_token_acc": round(val_acc, 4),
                    "elapsed_s": round(elapsed, 1),
                    "sec_per_step": round(elapsed / step, 3),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }
                print("PILOT_STEP:", json.dumps(row), flush=True)
                results.append(row)
                model.train()

        del model, opt
        torch.cuda.empty_cache()

    return results


def main() -> None:
    print("=== RUNNING GPU INFERENCE BENCHMARK ===", flush=True)
    inf_rows = benchmark_inference()
    print("INFERENCE_BENCH_JSON:", json.dumps(inf_rows), flush=True)

    split_dir = Path(os.environ.get("PLASMID_SPLIT_DIR", "/data/datasets/cluster_v3"))
    st_path = Path(os.environ.get("PLASMID_SPECIAL_TOKENS", "data/special_tokens.txt"))
    steps = int(os.environ.get("PILOT_STEPS", "400"))
    print(f"=== RUNNING SCALING PILOT ({steps} steps) ===", flush=True)
    pilot_rows = run_scaling_pilot(split_dir, st_path, steps=steps)
    print("SCALING_PILOT_JSON:", json.dumps(pilot_rows), flush=True)


if __name__ == "__main__":
    main()
