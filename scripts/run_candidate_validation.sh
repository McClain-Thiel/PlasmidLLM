#!/bin/sh
# Generate and score one checkpoint on the frozen validation-panel construction.
set -eu

: "${CHECKPOINT:?Set CHECKPOINT to a local model directory}"
: "${RUN_ID:?Set RUN_ID to a unique candidate identifier}"
: "${CHECKPOINT_STEP:?Set CHECKPOINT_STEP to the checkpoint step}"

PANEL="${PANEL:-eval/runs/scaling_v3/inputs/validation_panel_v1.parquet}"
N_PROMPTS="${N_PROMPTS:-463}"
DECODE_SEED="${DECODE_SEED:-42}"
TRAINING_SEED="${TRAINING_SEED:-42}"
EVAL_POPULATION="${EVAL_POPULATION:-validation}"
EVAL_PANEL="${EVAL_PANEL:-validation_panel_v1_main_s${DECODE_SEED}}"
STAGE="${STAGE:-grpo_v3}"
ARCHITECTURE="${ARCHITECTURE:-dense_mha_gelu}"
REWARD_VERSION="${REWARD_VERSION:-plannotate_v3}"
PARAMS_M="${PARAMS_M:-19.3}"
ENV_PREFIX="${ENV_PREFIX:-$HOME/envs/plasmid_eval}"
AMR_DB="${AMR_DB:-$ENV_PREFIX/share/amrfinderplus/data/2026-10-29.1}"
OUT="${OUT:-eval/runs/${RUN_ID}_step${CHECKPOINT_STEP}_s${DECODE_SEED}}"
SCORED="${OUT}_scored"

export WANDB_MODE=disabled
if [ -n "${MODEL_REVISION:-}" ]; then
    set -- --revision "$MODEL_REVISION"
else
    set --
fi
python eval/scripts/generate.py \
    --model "$CHECKPOINT" "$@" \
    --prompts "$PANEL" --prompts-verbatim --n "$N_PROMPTS" \
    --batch-size 64 --max-new-tokens 4096 \
    --temperature 0.85 --top-k 50 --top-p 0.95 \
    --seed "$DECODE_SEED" --device cuda --output-dir "$OUT"

python scripts/evaluate_generated_panel.py \
    --panel "$PANEL" \
    --generations "$OUT/generations.parquet" \
    --fasta "$OUT/generations.fasta" \
    --output-dir "$SCORED" \
    --env-prefix "$ENV_PREFIX" --amr-db "$AMR_DB" \
    --model-name "$RUN_ID" --model-family "$STAGE" \
    --training-seed "$TRAINING_SEED" --decode-seed "$DECODE_SEED" \
    --plannotate-workers "${PLANNOTATE_WORKERS:-8}" --amr-threads 4

python scripts/record_candidate_evaluation.py \
    --metrics "$SCORED/per_sequence_metrics.parquet" \
    --run-id "$RUN_ID" --stage "$STAGE" --architecture "$ARCHITECTURE" \
    --reward-version "$REWARD_VERSION" --params-m "$PARAMS_M" \
    --training-seed "$TRAINING_SEED" --checkpoint-step "$CHECKPOINT_STEP" \
    --eval-panel "$EVAL_PANEL" --eval-population "$EVAL_POPULATION" \
    --decode-temperature 0.85 --checkpoint-path "$CHECKPOINT" \
    --output-json "${OUT}_campaign.json"
