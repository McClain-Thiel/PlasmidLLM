"""GRPO v3 config: explicit extra-element + EOS penalties and Dr.GRPO length norm.

Addresses two primary failure modes observed in rigor_20261116 exp2_v2:
1. Extra unrequested elements (extra_components 2.28 -> 3.23, extra_ori_amr 0.57 -> 0.77).
2. Length/truncation drift (has_eos 77.6% -> 29.2%, mean length 8.3 kb -> 11.1 kb).
"""

import os
from pathlib import Path

from post_training.config import PostTrainingConfig

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
seed = int(os.environ.get("PLASMID_SEED", "42"))
run_name = f"{os.environ['PLASMID_RUN_ID']}_v3_s{seed}"
model = os.environ["PLASMID_BASE_MODEL"]
revision = os.environ.get("PLASMID_BASE_REVISION")
if not (model.startswith("s3://") or Path(model).is_dir()) and not revision:
    raise ValueError("Pin PLASMID_BASE_REVISION to a Hugging Face commit SHA")

config = PostTrainingConfig(
    model=model,
    model_revision=revision,
    seed=seed,
    bf16=True,
    num_actors=int(os.environ.get("PLASMID_NUM_ACTORS", "1")),
    algorithm="grpo",
    kl_coef=float(os.environ.get("PLASMID_KL_COEF", "0.5")),
    cliprange=0.2,
    num_generations=8,
    micro_batch_size=int(os.environ.get("PLASMID_GRPO_MICROBATCH", "4")),
    length_norm_mode="fixed_max",
    scorer="plannotate_v2",
    scorer_kwargs={
        "motif_registry_path": str(DATA / "motif_registry_combined.parquet"),
        "f1_weight": 0.6,
        "orf_weight": 0.3,
        "tag_weight": 0.1,
        "extra_component_penalty": 0.03,
        "extra_ori_amr_penalty": 0.08,
        "extra_penalty_cap": 0.35,
        "exclude_noisy_tokens": True,
    },
    length_penalty_per_kb=0.02,
    length_soft_max=9000.0,
    length_penalty_cap=0.15,
    eos_penalty=float(os.environ.get("PLASMID_EOS_PENALTY", "0.15")),
    max_new_tokens=4096,
    temperature=0.3,
    top_p=0.95,
    prompts_parquet=os.environ["PLASMID_TRAIN_PROMPTS"],
    eval_parquet=os.environ["PLASMID_VALIDATION_PROMPTS"],
    prompt_batch_size=8,
    eval_batch_size=8,
    eval_every=100,
    steps=int(os.environ.get("PLASMID_STEPS", "1000")),
    learning_rate=float(os.environ.get("PLASMID_LR", "5e-6")),
    warmup_steps=int(os.environ.get("PLASMID_WARMUP_STEPS", "50")),
    max_grad_norm=1.0,
    checkpoint_every=int(os.environ.get("PLASMID_CHECKPOINT_EVERY", "100")),
    checkpoint_dir=str(Path("checkpoints") / run_name),
    s3_checkpoint_prefix=(
        f"{os.environ['S3_CHECKPOINT_PREFIX'].rstrip('/')}/{run_name}"
        if os.environ.get("S3_CHECKPOINT_PREFIX")
        else None
    ),
    wandb_project=os.environ.get("PLASMID_WANDB_PROJECT", "PlasmidLLM") or None,
    wandb_run_name=run_name,
    wandb_tags=["plasmidrl", "grpo-v3", "extra-penalty", "dr-grpo", f"seed-{seed}"],
)
