"""Controlled cluster_v3 pilot: released 19M recipe versus 52M GQA+SwiGLU."""

import json
import os
from pathlib import Path

from plasmid_llm.config import PretrainingConfig
from pretraining.build_cluster_split import sha256_file

ROOT = Path(__file__).resolve().parents[2]
split = Path(os.environ["PLASMID_SPLIT_DIR"])
audit = json.loads(Path(os.environ["PLASMID_SPLIT_AUDIT"]).read_text())
if not audit["passed"]:
    raise ValueError("Cluster partition audit did not pass")
for partition in ("train", "validation", "test"):
    if sha256_file(split / f"{partition}.parquet") != audit["partition_sha256"][partition]:
        raise ValueError(f"Audit does not match {partition} data")

architecture = os.environ.get("PLASMID_ARCH", "gqa52m")
if architecture not in {"baseline19m", "gqa52m"}:
    raise ValueError("PLASMID_ARCH must be baseline19m or gqa52m")
seed = int(os.environ.get("PLASMID_SEED", "42"))
name = f"{os.environ['PLASMID_RUN_ID']}_{architecture}_s{seed}"
microbatch = int(os.environ.get("PLASMID_PRETRAIN_MICROBATCH", "8"))
if microbatch < 1 or 64 % microbatch:
    raise ValueError("Pretraining microbatch must divide the fixed batch of 64")

model_kwargs = {
    "baseline19m": dict(
        hidden_size=384, num_hidden_layers=10, num_attention_heads=8,
        num_key_value_heads=8, intermediate_size=1536, mlp_type="gelu",
        attention_dropout=0.0, hidden_dropout=0.0,
    ),
    "gqa52m": dict(
        hidden_size=576, num_hidden_layers=14, num_attention_heads=9,
        num_key_value_heads=3, intermediate_size=1536, mlp_type="swiglu",
        attention_dropout=0.05, hidden_dropout=0.05,
    ),
}[architecture]
default_lr = 3e-4 if architecture == "baseline19m" else 2.5e-4

config = PretrainingConfig(
    training_pairs=split / "train.parquet",
    validation_pairs=split / "validation.parquet",
    special_tokens=ROOT / "data" / "special_tokens.txt",
    tokenizer_type="kmer",
    kmer_k=6,
    kmer_stride=3,
    **model_kwargs,
    max_seq_len=4096,
    circular_rotation=True,
    soft_token_dropout=0.2,
    minority_target_fraction=0.1,
    minority_max_weight=4.0,
    output_dir=Path("checkpoints") / name,
    per_device_train_batch_size=microbatch,
    gradient_accumulation_steps=64 // microbatch,
    learning_rate=float(os.environ.get("PLASMID_LR", default_lr)),
    max_steps=int(os.environ.get("PLASMID_STEPS", "2000")),
    warmup_steps=int(os.environ.get("PLASMID_WARMUP_STEPS", "1000")),
    weight_decay=0.1,
    eval_steps=int(os.environ.get("PLASMID_EVAL_EVERY", "250")),
    save_steps=int(os.environ.get("PLASMID_SAVE_EVERY", "500")),
    save_total_limit=5,
    early_stopping_patience=12,
    load_best_model_at_end=True,
    bf16=True,
    gradient_checkpointing=os.environ.get("PLASMID_GRAD_CKPT", "0") == "1",
    seed=seed,
    wandb_project=os.environ.get("PLASMID_WANDB_PROJECT", "") or None,
    wandb_run_name=name,
)
