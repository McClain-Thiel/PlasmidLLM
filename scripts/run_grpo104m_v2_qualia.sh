#!/bin/sh
# Reproduce the validated short 104M GRPO arm. Set a fresh PLASMID_RUN_ID to rerun.
set -eu

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PLASMID_BASE_MODEL="${PLASMID_BASE_MODEL:-checkpoints/scaled104m_v1_scaled104m_s42/checkpoint-6000}"
export PLASMID_BASE_REVISION=
export PLASMID_RUN_ID="${PLASMID_RUN_ID:-grpo104m_v2}"
export PLASMID_STEPS="${PLASMID_STEPS:-25}"
export PLASMID_WARMUP_STEPS="${PLASMID_WARMUP_STEPS:-5}"
export PLASMID_CHECKPOINT_EVERY="${PLASMID_CHECKPOINT_EVERY:-1}"
export PLASMID_GRPO_MICROBATCH="${PLASMID_GRPO_MICROBATCH:-2}"

RUN_DIR="checkpoints/${PLASMID_RUN_ID}_v3_s${PLASMID_SEED:-42}"
if [ -e "$RUN_DIR" ]; then
    echo "Refusing to reuse $RUN_DIR; set a fresh PLASMID_RUN_ID" >&2
    exit 2
fi
exec sh scripts/run_grpo_v3_qualia.sh
