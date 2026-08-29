#!/usr/bin/env bash
set -euo pipefail

# Train one production S-VAE on every frame from all 50 RoboTwin tasks.
# Qwen merger features are extracted online and immediately discarded: this
# run never creates a persistent or temporary feature cache.

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
TOKENWORLD_ROOT=${TOKENWORLD_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld}
DATA_ROOT=${DATA_ROOT:-${TOKENWORLD_ROOT}/data/lerobot}
MODEL=${MODEL:-${TOKENWORLD_ROOT}/models/Qwen3-VL-4B-Instruct}
MANIFEST=${MANIFEST:-${DATA_ROOT}/tokenworld_episode_split_all50_seed3047.json}
OUTPUT=${OUTPUT:-${TOKENWORLD_ROOT}/checkpoints/robotwin_all50_symmetric_qwen_svae_seed3047}
LOG_FILE=${LOG_FILE:-${OUTPUT}/train_8gpu.log}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NUM_GPUS=${NUM_GPUS:-8}
SEED=${SEED:-3047}

# One complete pass is about 46k global optimizer steps at 8x8 views, matching
# the 50k-step scale that converged on OGBench-Cube. Set EPOCHS>1 explicitly if
# a later ablation needs repeated Qwen extraction.
EPOCHS=${EPOCHS:-1}
BATCH_SIZE=${BATCH_SIZE:-8}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
VAL_FRAMES_PER_EPISODE=${VAL_FRAMES_PER_EPISODE:-8}
LEARNING_RATE=${LEARNING_RATE:-1.0e-4}
SAVE_EVERY_STEPS=${SAVE_EVERY_STEPS:-5000}
LOG_EVERY=${LOG_EVERY:-50}

TOKEN_DIM=${TOKEN_DIM:-96}
PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
DEPTH=${DEPTH:-3}
NUM_HEADS=${NUM_HEADS:-16}
KL_WEIGHT=${KL_WEIGHT:-1.0e-6}

source "${CONDA_ACTIVATE:-/mnt/dataset/wfm-envs/chuyao/bin/activate}" base
conda activate "${CONDA_ENV:-fastwam}"
PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/examples/simBenchmarks/Robotwin/codec_fidelity${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NCCL_ASYNC_ERROR_HANDLING=1

visible_count=$("${PYTHON_BIN}" - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)
if [[ "${visible_count}" != "${NUM_GPUS}" ]]; then
  echo "Expected ${NUM_GPUS} visible GPUs, found ${visible_count}." >&2
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
  exit 1
fi

if [[ ! -f "${MANIFEST}" ]]; then
  "${PYTHON_BIN}" starVLA/dataloader/build_tokenworld_episode_split.py \
    --data-root "${DATA_ROOT}" \
    --seed "${SEED}" \
    --val-per-outcome 5 \
    --use-all-remaining-for-train \
    --output "${MANIFEST}"
fi

mkdir -p "${OUTPUT}"

echo "RoboTwin all-50 streaming S-VAE"
echo "  Python:       ${PYTHON_BIN}"
echo "  GPUs:         ${CUDA_VISIBLE_DEVICES}"
echo "  manifest:     ${MANIFEST}"
echo "  output:       ${OUTPUT}"
echo "  epochs:       ${EPOCHS} (all train frames per epoch)"
echo "  global batch: $((NUM_GPUS * BATCH_SIZE)) views"
echo "  latent:       108 x ${TOKEN_DIM}"
echo "  feature cache: none"

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node "${NUM_GPUS}" \
  examples/simBenchmarks/Robotwin/codec_fidelity/train_streaming_symmetric_qwen_svae.py \
  --model "${MODEL}" \
  --data-root "${DATA_ROOT}" \
  --manifest "${MANIFEST}" \
  --output "${OUTPUT}" \
  --seed "${SEED}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --train-frames-per-episode 0 \
  --val-frames-per-episode "${VAL_FRAMES_PER_EPISODE}" \
  --expected-tasks 50 \
  --expected-world-size "${NUM_GPUS}" \
  --require-all-episodes-in-split \
  --token-dim "${TOKEN_DIM}" \
  --projection-hidden-dim "${PROJECTION_HIDDEN_DIM}" \
  --depth "${DEPTH}" \
  --num-heads "${NUM_HEADS}" \
  --kl-weight "${KL_WEIGHT}" \
  --learning-rate "${LEARNING_RATE}" \
  --save-every-steps "${SAVE_EVERY_STEPS}" \
  --log-every "${LOG_EVERY}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "Training complete. Diffusion-ready checkpoint: ${OUTPUT}/best.pt"
