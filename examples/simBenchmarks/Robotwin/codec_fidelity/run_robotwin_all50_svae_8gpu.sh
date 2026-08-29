#!/usr/bin/env bash
set -euo pipefail

# Train one production S-VAE on every frame from all 50 RoboTwin tasks.
# Qwen merger features are extracted online and immediately discarded: this
# run never creates a persistent or temporary feature cache.

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STARVLA_ROOT=${STARVLA_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}
IRASIM_ROOT=${IRASIM_ROOT:-$(cd "${STARVLA_ROOT}/../.." && pwd)}
DATA_ROOT=${DATA_ROOT:-${IRASIM_ROOT}/robotdata/robotwin-success-fail-lerobot}
MODEL=${MODEL:-${IRASIM_ROOT}/pretrained_models/Qwen3-VL-4B-Instruct}
MANIFEST=${MANIFEST:-${IRASIM_ROOT}/assets/manifests/robotwin/tokenworld_episode_split_all50_seed3047.json}
OUTPUT=${OUTPUT:-${IRASIM_ROOT}/results/svae/robotwin_all50_symmetric_qwen_svae_seed3047}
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
SAVE_EVERY_EPOCH=${SAVE_EVERY_EPOCH:-0}
LOG_EVERY=${LOG_EVERY:-50}
DRY_RUN=${DRY_RUN:-0}
PLAN_ONLY=${PLAN_ONLY:-0}
TRAIN_FRAMES_PER_EPISODE=${TRAIN_FRAMES_PER_EPISODE:-0}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}
EXPECTED_TASKS=${EXPECTED_TASKS:-50}
REQUIRE_ALL_EPISODES_IN_SPLIT=${REQUIRE_ALL_EPISODES_IN_SPLIT:-1}

TOKEN_DIM=${TOKEN_DIM:-96}
LATENT_GRID_HEIGHT=${LATENT_GRID_HEIGHT:-9}
LATENT_GRID_WIDTH=${LATENT_GRID_WIDTH:-12}
PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
DEPTH=${DEPTH:-3}
NUM_HEADS=${NUM_HEADS:-16}
KL_WEIGHT=${KL_WEIGHT:-1.0e-6}

CONDA_ACTIVATE=${CONDA_ACTIVATE:-}
if [[ -z "${PYTHON_BIN:-}" && -n "${CONDA_ACTIVATE}" ]]; then
  if [[ ! -f "${CONDA_ACTIVATE}" ]]; then
    echo "Conda activation script not found: ${CONDA_ACTIVATE}" >&2
    exit 1
  fi
  source "${CONDA_ACTIVATE}" base
  conda activate "${CONDA_ENV:-fastwam}"
fi
PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}

case "${1:-}" in
  --dry-run)
    DRY_RUN=1
    shift
    ;;
  --plan-only)
    PLAN_ONLY=1
    shift
    ;;
  "")
    ;;
  *)
    echo "Usage: $0 [--dry-run|--plan-only]" >&2
    exit 2
    ;;
esac
if [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--dry-run|--plan-only]" >&2
  exit 2
fi

cd "${STARVLA_ROOT}"
export PYTHONPATH="${STARVLA_ROOT}:${STARVLA_ROOT}/examples/simBenchmarks/Robotwin/codec_fidelity${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NCCL_ASYNC_ERROR_HANDLING=1

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "RoboTwin all-50 streaming S-VAE dry run"
  echo "  IRASim:        ${IRASIM_ROOT}"
  echo "  starVLA:       ${STARVLA_ROOT}"
  echo "  Python:        ${PYTHON_BIN}"
  echo "  model:         ${MODEL}"
  echo "  data:          ${DATA_ROOT}"
  echo "  manifest:      ${MANIFEST}"
  echo "  output:        ${OUTPUT}"
  echo "  latent/view:   ${LATENT_GRID_HEIGHT}x${LATENT_GRID_WIDTH}x${TOKEN_DIM}"
  echo "  feature cache: none"
  exit 0
fi

if [[ ! -f "${MANIFEST}" ]]; then
  "${PYTHON_BIN}" starVLA/dataloader/build_tokenworld_episode_split.py \
    --data-root "${DATA_ROOT}" \
    --seed "${SEED}" \
    --val-per-outcome 5 \
    --use-all-remaining-for-train \
    --output "${MANIFEST}"
fi

TRAIN_ARGS=(
  examples/simBenchmarks/Robotwin/codec_fidelity/train_streaming_symmetric_qwen_svae.py
  --model "${MODEL}"
  --data-root "${DATA_ROOT}"
  --manifest "${MANIFEST}"
  --output "${OUTPUT}"
  --seed "${SEED}"
  --epochs "${EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --train-frames-per-episode "${TRAIN_FRAMES_PER_EPISODE}"
  --val-frames-per-episode "${VAL_FRAMES_PER_EPISODE}"
  --max-episodes-per-split "${MAX_EPISODES_PER_SPLIT}"
  --expected-tasks "${EXPECTED_TASKS}"
  --expected-world-size "${NUM_GPUS}"
  --token-dim "${TOKEN_DIM}"
  --latent-grid-size "${LATENT_GRID_HEIGHT}" "${LATENT_GRID_WIDTH}"
  --projection-hidden-dim "${PROJECTION_HIDDEN_DIM}"
  --depth "${DEPTH}"
  --num-heads "${NUM_HEADS}"
  --kl-weight "${KL_WEIGHT}"
  --learning-rate "${LEARNING_RATE}"
  --save-every-steps "${SAVE_EVERY_STEPS}"
  --log-every "${LOG_EVERY}"
)
if [[ "${REQUIRE_ALL_EPISODES_IN_SPLIT}" == "1" ]]; then
  TRAIN_ARGS+=(--require-all-episodes-in-split)
fi
if [[ "${SAVE_EVERY_EPOCH}" == "1" ]]; then
  TRAIN_ARGS+=(--save-every-epoch)
fi

if [[ "${PLAN_ONLY}" == "1" ]]; then
  echo "Validating the all-50 S-VAE training plan for ${NUM_GPUS} workers..."
  RANK=0 WORLD_SIZE="${NUM_GPUS}" LOCAL_RANK=0 \
    "${PYTHON_BIN}" "${TRAIN_ARGS[@]}" --plan-only
  exit 0
fi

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

mkdir -p "${OUTPUT}"

echo "RoboTwin all-50 streaming S-VAE"
echo "  Python:       ${PYTHON_BIN}"
echo "  GPUs:         ${CUDA_VISIBLE_DEVICES}"
echo "  manifest:     ${MANIFEST}"
echo "  output:       ${OUTPUT}"
echo "  epochs:       ${EPOCHS} (all train frames per epoch)"
echo "  global batch: $((NUM_GPUS * BATCH_SIZE)) views"
echo "  latent/view:  ${LATENT_GRID_HEIGHT}x${LATENT_GRID_WIDTH}x${TOKEN_DIM}"
echo "  feature cache: none"

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node "${NUM_GPUS}" \
  "${TRAIN_ARGS[@]}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "Training complete. Diffusion-ready checkpoint: ${OUTPUT}/best.pt"
