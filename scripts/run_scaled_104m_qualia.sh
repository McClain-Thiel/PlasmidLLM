#!/bin/sh
# Resume the validated 104M pilot to 10,000 total steps with dynamic trimming.
set -eu

export PLASMID_SPLIT_DIR="${PLASMID_SPLIT_DIR:-data/cluster_v3}"
export PLASMID_SPLIT_AUDIT="${PLASMID_SPLIT_AUDIT:-data/cluster_v3/audit/report.json}"
export PLASMID_RUN_ID="${PLASMID_RUN_ID:-scaled104m_v1}"
export PLASMID_STEPS="${PLASMID_STEPS:-10000}"
export PLASMID_RESUME_FROM_CHECKPOINT="${PLASMID_RESUME_FROM_CHECKPOINT:-checkpoints/pilot_v1_scaled104m_s42/checkpoint-2000}"
export PLASMID_ARCHITECTURE=scaled104m
export PLASMID_RUN_STAGE=scaled_pretraining
export PLASMID_DYNAMIC_TRIM=1
export PLASMID_PRETRAIN_COMPILE="${PLASMID_PRETRAIN_COMPILE:-1}"
export PLASMID_EVAL_EVERY="${PLASMID_EVAL_EVERY:-1000}"
export PLASMID_SAVE_EVERY="${PLASMID_SAVE_EVERY:-1000}"
export PLASMID_QUALIA=1
export PLASMID_WANDB_PROJECT=
export WANDB_MODE=disabled

python -m pretraining.train pretraining/configs/cluster_disjoint_scaled_120m.py
