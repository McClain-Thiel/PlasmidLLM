#!/bin/sh
# Run GRPO-v3 from a pinned supervised checkpoint with live Qualia tracking.
set -eu

export PLASMID_RUN_ID="${PLASMID_RUN_ID:-grpo_v3_pilot}"
export PLASMID_BASE_MODEL="${PLASMID_BASE_MODEL:-McClain/PlasmidLM-kmer6}"
export PLASMID_BASE_REVISION="${PLASMID_BASE_REVISION:-048e665addab4be48ea9c0c2792628dacc73fd7c}"
export PLASMID_TRAIN_PROMPTS="${PLASMID_TRAIN_PROMPTS:-data/cluster_v3/train.parquet}"
export PLASMID_VALIDATION_PROMPTS="${PLASMID_VALIDATION_PROMPTS:-data/cluster_v3/validation.parquet}"
export PLASMID_STEPS="${PLASMID_STEPS:-100}"
export PLASMID_CHECKPOINT_EVERY="${PLASMID_CHECKPOINT_EVERY:-100}"
export PLASMID_POST_TRAIN_COMPILE="${PLASMID_POST_TRAIN_COMPILE:-0}"
export PLASMID_QUALIA=1
export WANDB_MODE=disabled
if [ -d "$HOME/tools/ncbi-blast-2.17.0+/bin" ]; then
    export PATH="$HOME/tools/ncbi-blast-2.17.0+/bin:$PATH"
fi

python -m post_training.runners.run post_training/configs/grpo_v3_specificity.py
