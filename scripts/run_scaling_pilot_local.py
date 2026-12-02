"""Controlled cluster_v3 scaling pilot (19.3M MHA+GELU vs. 52.0M GQA+SwiGLU).

Runs on CUDA or Apple Silicon MPS in bfloat16 with identical split, seed,
batch size, and augmentation, and records results to a Qualia table.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from plasmid_llm.data import PlasmidDataset
from plasmid_llm.models.hf_plasmid_lm import (
    PlasmidKmerTokenizer,
    PlasmidLMConfig,
    PlasmidLMForCausalLM,
    build_kmer_vocab,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def run_pilot(steps: int = 150, max_seq_len: int = 512, microbatch: int = 4, accum: int = 4) -> list[dict]:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    amp_dtype = torch.bfloat16

    st = [line.strip() for line in Path("data/special_tokens.txt").read_text().splitlines() if line.strip()]
    vocab_path = Path("/tmp/vocab_pilot_bf16.json")
    vocab_path.write_text(json.dumps(build_kmer_vocab(st, k=6)))
    tok = PlasmidKmerTokenizer(str(vocab_path), k=6, stride=3)
    padded_vocab = ((tok.vocab_size + 7) // 8) * 8

    train_ds = PlasmidDataset(
        "data/cluster_v3/train.parquet",
        tok,
        max_seq_len=max_seq_len,
        circular_rotation=True,
        soft_token_dropout=0.2,
    )
    val_full = PlasmidDataset(
        "data/cluster_v3/validation.parquet",
        tok,
        max_seq_len=max_seq_len,
        circular_rotation=False,
        soft_token_dropout=0.0,
    )
    val_ds = Subset(val_full, list(range(256)))

    specs = [
        (
            "19m_mha_gelu",
            PlasmidLMConfig(
                vocab_size=padded_vocab,
                hidden_size=384,
                num_hidden_layers=10,
                num_attention_heads=8,
                num_key_value_heads=8,
                intermediate_size=1536,
                mlp_type="gelu",
                max_position_embeddings=16384,
                pad_token_id=tok.pad_token_id,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
            ),
            3e-4,
        ),
        (
            "52m_gqa_swiglu",
            PlasmidLMConfig(
                vocab_size=padded_vocab,
                hidden_size=576,
                num_hidden_layers=14,
                num_attention_heads=9,
                num_key_value_heads=3,
                intermediate_size=1536,
                mlp_type="swiglu",
                attention_dropout=0.05,
                hidden_dropout=0.05,
                max_position_embeddings=16384,
                pad_token_id=tok.pad_token_id,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
            ),
            3e-4,
        ),
    ]

    rows: list[dict] = []
    for name, cfg, lr in specs:
        torch.manual_seed(42)
        model = PlasmidLMForCausalLM(cfg).to(device)
        model.model.right_padded_causal = True
        n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

        tr_loader = DataLoader(
            train_ds,
            batch_size=microbatch,
            shuffle=True,
            generator=torch.Generator().manual_seed(42),
            drop_last=True,
        )
        va_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
        it = iter(tr_loader)

        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            if step <= 25:
                cur_lr = lr * (step / 25.0)
            else:
                prog = (step - 25) / max(steps - 25, 1)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(tr_loader)
                    batch = next(it)
                ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    loss = model(input_ids=ids, labels=labels).loss / accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (75, steps):
                _sync(device)
                elapsed = time.perf_counter() - t0
                model.eval()
                val_loss_sum = 0.0
                val_tokens = 0
                val_correct = 0
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    for vb in va_loader:
                        vi = vb["input_ids"].to(device)
                        vl = vb["labels"].to(device)
                        lg = model(input_ids=vi).logits[:, :-1, :].contiguous()
                        sl = vl[:, 1:].contiguous()
                        mk = sl != -100
                        k = int(mk.sum().item())
                        if k:
                            val_loss_sum += float(
                                F.cross_entropy(
                                    lg.view(-1, lg.size(-1)),
                                    sl.view(-1),
                                    ignore_index=-100,
                                    reduction="sum",
                                ).item()
                            )
                            val_correct += int((lg.argmax(-1)[mk] == sl[mk]).sum().item())
                            val_tokens += k
                vloss = val_loss_sum / max(val_tokens, 1)
                vacc = val_correct / max(val_tokens, 1)
                row = {
                    "device": str(device),
                    "dtype": "bfloat16",
                    "model": name,
                    "params_m": n_params_m,
                    "step": step,
                    "val_loss": round(vloss, 4),
                    "val_ppl": round(math.exp(min(vloss, 20.0)), 3),
                    "val_token_acc": round(vacc, 4),
                    "elapsed_s": round(elapsed, 1),
                }
                print("PILOT:", json.dumps(row), flush=True)
                rows.append(row)
                model.train()

        del model, opt
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


async def main() -> None:
    rows = run_pilot(steps=150)
    try:
        import qualia

        tbl = qualia.table(
            "scaling-pilot-cluster-v3",
            title="Controlled cluster_v3 scaling pilot (bfloat16, 19.3M vs 52.0M GQA+SwiGLU)",
            replace_own=True,
        )
        receipt = await tbl.write(rows, row_ids=[f"{r['model']}:step-{r['step']}" for r in rows])
        await tbl.flush()
        print("QUALIA_PILOT_RECEIPT:", json.dumps(receipt), flush=True)
    except Exception as exc:
        print("Qualia table write skipped:", exc, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
