#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
DATA_ROOT=${DATA_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot}
CONFIG=${CONFIG:-${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/tokenworld_starvla_shared_tokens.yaml}
NUM_PROCESSES=${NUM_PROCESSES:-8}
RUN_ID=${RUN_ID:-tokenworld_qwenoft_shared_tokens}
CODEC_CHECKPOINT=${CODEC_CHECKPOINT:-}
TASKS=${TASKS:-"grab_roller place_burger_fries place_container_plate stack_bowls_two"}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-}

cd "${REPO_ROOT}"

if [[ ! -f "${DATA_ROOT}/tokenworld_episode_split.json" ]]; then
  read -r -a TASK_ARGS <<< "${TASKS}"
  python starVLA/dataloader/build_tokenworld_episode_split.py \
    --data-root "${DATA_ROOT}" \
    --tasks "${TASK_ARGS[@]}"
fi

FREEZE_MODULES=qwen_vl_interface.model.model.visual
CODEC_ARGS=()
if [[ -n "${CODEC_CHECKPOINT}" ]]; then
  FREEZE_MODULES=${FREEZE_MODULES},qwen_vl_interface.shared_vision_codec
  CODEC_ARGS+=(--framework.qwenvl.shared_token_space.checkpoint "${CODEC_CHECKPOINT}")
fi

TRAINING_ARGS=()
if [[ -n "${PER_DEVICE_BATCH_SIZE}" ]]; then
  TRAINING_ARGS+=(--datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}")
fi
if [[ -n "${GRADIENT_ACCUMULATION_STEPS}" ]]; then
  TRAINING_ARGS+=(--trainer.gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}")
fi
if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
  TRAINING_ARGS+=(--trainer.max_train_steps "${MAX_TRAIN_STEPS}")
fi

accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG}" \
  --run_id "${RUN_ID}" \
  --trainer.freeze_modules "${FREEZE_MODULES}" \
  "${TRAINING_ARGS[@]}" \
  "${CODEC_ARGS[@]}"
