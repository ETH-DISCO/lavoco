#!/bin/bash
# Train LaVoco with multi-GPU data parallelism via Accelerate.
# Edit the config below, then run: bash scripts/train.sh
set -o errexit

# --- Config ---------------------------------------------------------------
# Base LLASA checkpoint to fine tune from. HKUSTAudio/Llasa-1B is the public base.
LLASA_MODEL="HKUSTAudio/Llasa-1B"

# Where to push the trained model. Set your own HuggingFace repo.
HF_TARGET_REPO="disco-eth/lavoco"

# Read secrets from the environment, never hard code them.
#   export HF_TOKEN=...       (HuggingFace, needed to push)
#   export WANDB_API_KEY=...  (optional, for logging)
HF_TOKEN="${HF_TOKEN:-}"

# Training datasets, space separated. All are concatenated.
# Each needs the columns produced by data/prepare_dataset.py.
DATASETS=(
    "disco-eth/lavoco-train"
)

BATCH_SIZE=2
GRADIENT_ACCUMULATION=8
LEARNING_RATE=5e-5
EPOCHS=1
EVAL_STEPS=1000
SAVE_STEPS=1000
OUTPUT_DIR="./output"
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
# --------------------------------------------------------------------------

echo "LaVoco training"
echo "  base model: ${LLASA_MODEL}"
echo "  target repo: ${HF_TARGET_REPO}"
echo "  gpus: ${NUM_GPUS}"
echo "  effective batch: $((BATCH_SIZE * GRADIENT_ACCUMULATION * NUM_GPUS))"

accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    --machine_rank 0 \
    --mixed_precision bf16 \
    train.py \
    --dataset "${DATASETS[@]}" \
    --llasa_model "${LLASA_MODEL}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size "${BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION}" \
    --lr "${LEARNING_RATE}" \
    --epochs "${EPOCHS}" \
    --eval_steps "${EVAL_STEPS}" \
    --save_steps "${SAVE_STEPS}" \
    --push_to_hub \
    --hub_target_repo "${HF_TARGET_REPO}" \
    --hf_token "${HF_TOKEN}" \
    --wandb_project "lavoco"

echo "Done. Model pushed to https://huggingface.co/${HF_TARGET_REPO}"
