#!/bin/sh
# Run scaled 52M pretraining with validated bucketed dynamic trimming.
set -eu

export PLASMID_SPLIT_DIR="${PLASMID_SPLIT_DIR:-data/cluster_v3}"
export PLASMID_SPLIT_AUDIT="${PLASMID_SPLIT_AUDIT:-data/cluster_v3/audit/report.json}"
export PLASMID_RUN_ID="${PLASMID_RUN_ID:-scaled_v1}"
export PLASMID_STEPS="${PLASMID_STEPS:-20000}"
export PLASMID_ARCHITECTURE=gqa52m
export PLASMID_RUN_STAGE=scaled_pretraining
export PLASMID_DYNAMIC_TRIM=1
export PLASMID_PRETRAIN_COMPILE="${PLASMID_PRETRAIN_COMPILE:-1}"
export PLASMID_QUALIA=1
export PLASMID_WANDB_PROJECT=
export WANDB_MODE=disabled

python -m pretraining.train pretraining/configs/cluster_disjoint_scaled_60m.py
