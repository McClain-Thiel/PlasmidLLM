#!/bin/sh
# Run the controlled 19M versus 52M pilot sequentially on one CUDA GPU.
set -eu

export PLASMID_SPLIT_DIR="${PLASMID_SPLIT_DIR:-data/cluster_v3}"
export PLASMID_SPLIT_AUDIT="${PLASMID_SPLIT_AUDIT:-data/cluster_v3/audit/report.json}"
export PLASMID_STEPS="${PLASMID_STEPS:-2000}"
export PLASMID_WARMUP_STEPS="${PLASMID_WARMUP_STEPS:-1000}"
export PLASMID_EVAL_EVERY="${PLASMID_EVAL_EVERY:-250}"
export PLASMID_SAVE_EVERY="${PLASMID_SAVE_EVERY:-500}"
export PLASMID_RUN_STAGE="${PLASMID_RUN_STAGE:-scaling_pilot}"
export PLASMID_QUALIA=1
export PLASMID_WANDB_PROJECT=
export WANDB_MODE=disabled

for architecture in baseline19m gqa52m; do
    export PLASMID_ARCH="$architecture"
    export PLASMID_ARCHITECTURE="$architecture"
    export PLASMID_RUN_ID="${PLASMID_PILOT_ID:-pilot_v1}"
    python -m pretraining.train pretraining/configs/cluster_disjoint_scaling_pilot.py
done
