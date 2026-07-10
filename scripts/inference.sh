#!/bin/bash
# Convert one utterance into a target voice.
# Usage: bash scripts/inference.sh source.wav reference.wav out.wav
set -o errexit

MODEL_DIR="${MODEL_DIR:-disco-eth/lavoco}"
SOURCE_AUDIO="${1:?give a source wav}"
REFERENCE_AUDIO="${2:?give a reference wav}"
OUTPUT_AUDIO="${3:-converted.wav}"

# Set HF_TOKEN in the environment if the model repo is private.
python inference.py \
    --model_dir "${MODEL_DIR}" \
    --source_audio "${SOURCE_AUDIO}" \
    --reference_audio "${REFERENCE_AUDIO}" \
    --output_audio "${OUTPUT_AUDIO}" \
    --hf_token "${HF_TOKEN:-}"

echo "Saved ${OUTPUT_AUDIO}"
