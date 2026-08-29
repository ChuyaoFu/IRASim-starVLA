#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}
LIGHTEWM_ROOT=${LIGHTEWM_ROOT:-$(cd "${REPO_ROOT}/../.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-$(command -v python)}
CONFIG=${CONFIG:-${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/tokenworld_qwenoft_success_teacher.yaml}
PREFLIGHT=${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/preflight_qwenoft_success.py
ACCELERATE_CONFIG=${REPO_ROOT}/starVLA/config/deepseeds/deepspeed_zero2.yaml
QWEN_MODEL=${QWEN_MODEL:-${LIGHTEWM_ROOT}/models/Qwen3-VL-4B-Instruct}
DATA_ROOT=${DATA_ROOT:-${LIGHTEWM_ROOT}/data/lerobot}
EPISODE_SPLIT_MANIFEST=${EPISODE_SPLIT_MANIFEST:-${LIGHTEWM_ROOT}/assets/manifests/robotwin/tokenworld_episode_split.json}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-${LIGHTEWM_ROOT}/logs/action_expert}
NUM_PROCESSES=${NUM_PROCESSES:-8}
RUN_ID=${RUN_ID:-tokenworld_qwenoft_success_teacher}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-4}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-50000}
NUM_WARMUP_STEPS=${NUM_WARMUP_STEPS:-2000}
EVAL_INTERVAL=${EVAL_INTERVAL:-500}
SAVE_INTERVAL=${SAVE_INTERVAL:-2500}
VAL_BATCHES=${VAL_BATCHES:-8}
NUM_WORKERS=${NUM_WORKERS:-4}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
SKIP_PREFLIGHT=${SKIP_PREFLIGHT:-0}
DRY_RUN=${DRY_RUN:-0}
LOG_DIR=${LOG_DIR:-${LIGHTEWM_ROOT}/logs/starvla}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${RUN_ID}.log}

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python is not executable: ${PYTHON_BIN}" >&2
  echo "Activate the target cluster environment or set PYTHON_BIN." >&2
  exit 2
fi
for path in "${CONFIG}" "${PREFLIGHT}" "${ACCELERATE_CONFIG}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: required file is missing: ${path}" >&2
    exit 2
  fi
done

cd "${REPO_ROOT}"
mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export NO_ALBUMENTATIONS_UPDATE=${NO_ALBUMENTATIONS_UPDATE:-1}
export WANDB_MODE=${WANDB_MODE:-disabled}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "QwenOFT action-expert dry run"
  echo "  repo:      ${REPO_ROOT}"
  echo "  Python:    ${PYTHON_BIN}"
  echo "  config:    ${CONFIG}"
  echo "  model:     ${QWEN_MODEL}"
  echo "  data:      ${DATA_ROOT}"
  echo "  manifest:  ${EPISODE_SPLIT_MANIFEST}"
  echo "  run root:  ${RUN_ROOT_DIR}"
  exit 0
fi

# The conda environment carries its own NCCL runtime.  Add it explicitly so
# a fresh eight-GPU node does not depend on node-local apt libraries.
NCCL_LIB_DIR=$("${PYTHON_BIN}" - <<'PY'
import site
from pathlib import Path
for root in site.getsitepackages():
    candidate = Path(root) / "nvidia/nccl/lib"
    if candidate.is_dir():
        print(candidate)
        break
PY
)
if [[ -n "${NCCL_LIB_DIR}" ]]; then
  export LD_LIBRARY_PATH="${NCCL_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ "${SKIP_PREFLIGHT}" != "1" ]]; then
  "${PYTHON_BIN}" "${PREFLIGHT}" \
    --config "${CONFIG}" \
    --expected-gpus "${NUM_PROCESSES}"
fi
if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
  exit 0
fi

echo "Launching native QwenOFT success teacher"
echo "  Python:       ${PYTHON_BIN}"
echo "  GPUs:         ${NUM_PROCESSES}"
echo "  Run ID:       ${RUN_ID}"
echo "  Log:          ${LOG_FILE}"
echo "  Global batch: $((PER_DEVICE_BATCH_SIZE * NUM_PROCESSES * GRADIENT_ACCUMULATION_STEPS))"
echo "  Steps:        ${MAX_TRAIN_STEPS}"

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG}" \
  --run_id "${RUN_ID}" \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --framework.qwenvl.base_vlm "${QWEN_MODEL}" \
  --datasets.vla_data.data_root_dir "${DATA_ROOT}" \
  --datasets.vla_data.episode_split_manifest "${EPISODE_SPLIT_MANIFEST}" \
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --datasets.vla_data.num_workers "${NUM_WORKERS}" \
  --datasets.vla_data.validation.num_batches "${VAL_BATCHES}" \
  --trainer.gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
  --trainer.num_warmup_steps "${NUM_WARMUP_STEPS}" \
  --trainer.eval_interval "${EVAL_INTERVAL}" \
  --trainer.save_interval "${SAVE_INTERVAL}"
