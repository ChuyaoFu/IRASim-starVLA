#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../../.." && pwd)}
IRASIM_ROOT=${IRASIM_ROOT:-$(cd "${REPO_ROOT}/../.." && pwd)}
PYTHON_BIN=${PYTHON_BIN:-/mnt/world_foundational_model/chuyao/venvs/fastwam-ppu/bin/python}
CONFIG=${CONFIG:-${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/tokenworld_qwenoft_success_cam_high_teacher.yaml}
PREFLIGHT=${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/preflight_qwenoft_cam_high.py
ACCELERATE_CONFIG=${REPO_ROOT}/starVLA/config/deepseeds/deepspeed_zero2.yaml
QWEN_MODEL=${QWEN_MODEL:-${IRASIM_ROOT}/pretrained_models/Qwen3-VL-4B-Instruct}
DATA_ROOT=${DATA_ROOT:-${IRASIM_ROOT}/robotdata/robotwin-success-fail-lerobot}
EPISODE_SPLIT_MANIFEST=${EPISODE_SPLIT_MANIFEST:-${IRASIM_ROOT}/assets/manifests/robotwin/tokenworld_episode_split_all50_seed3047.json}
RUN_ROOT_DIR=${RUN_ROOT_DIR:-${IRASIM_ROOT}/results/action_expert}
NUM_PROCESSES=${NUM_PROCESSES:-16}
RUN_ID=${RUN_ID:-tokenworld_qwenoft_success_cam_high_teacher}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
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
RESUME=${RESUME:-0}
LOG_DIR=${LOG_DIR:-${IRASIM_ROOT}/logs/action_expert}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${RUN_ID}.log}
RUN_DIR=${RUN_ROOT_DIR}/${RUN_ID}

if [[ "${RESUME}" != "0" && "${RESUME}" != "1" ]]; then
  echo "ERROR: RESUME must be 0 or 1, got ${RESUME}" >&2
  exit 2
fi
if [[ "${RESUME}" == "0" && -d "${RUN_DIR}" ]] && [[ -n "$(find "${RUN_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "ERROR: refusing to overwrite existing run: ${RUN_DIR}" >&2
  echo "Set RESUME=1 only when this exact cam_high run should be resumed." >&2
  exit 2
fi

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
# Do not append an inherited path: it may silently import the old
# LightEWM-TokenWM checkout instead of IRASim's vendored StarVLA.
export PYTHONPATH="${REPO_ROOT}"
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export NO_ALBUMENTATIONS_UPDATE=${NO_ALBUMENTATIONS_UPDATE:-1}
export WANDB_MODE=${WANDB_MODE:-disabled}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# The vendor SDK setup script reads optional shell variables without guarding
# them.  Scope nounset off only while sourcing it, then restore strict mode.
set +u
source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null
set -u

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "cam_high-only QwenOFT action-expert dry run"
  echo "  IRASim:    ${IRASIM_ROOT}"
  echo "  StarVLA:   ${REPO_ROOT}"
  echo "  Python:    ${PYTHON_BIN}"
  echo "  config:    ${CONFIG}"
  echo "  model:     ${QWEN_MODEL}"
  echo "  data:      ${DATA_ROOT}"
  echo "  manifest:  ${EPISODE_SPLIT_MANIFEST}"
  echo "  run root:  ${RUN_ROOT_DIR}"
  echo "  run id:    ${RUN_ID}"
  echo "  resume:    ${RESUME}"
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
    --expected-starvla-root "${REPO_ROOT}" \
    --expected-gpus "${NUM_PROCESSES}"
fi
if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
  exit 0
fi

echo "Launching native cam_high-only QwenOFT success teacher"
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
  --trainer.is_resume "$([[ "${RESUME}" == "1" ]] && echo true || echo false)" \
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
  --trainer.num_warmup_steps "${NUM_WARMUP_STEPS}" \
  --trainer.eval_interval "${EVAL_INTERVAL}" \
  --trainer.save_interval "${SAVE_INTERVAL}"
