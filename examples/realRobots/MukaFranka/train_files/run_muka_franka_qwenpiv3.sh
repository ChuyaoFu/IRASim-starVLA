#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

TRAIN_ENV="${TRAIN_ENV:-/mnt/dataset/wfm-envs/chuyao/envs/starvla-franka}"
ACCELERATE_BIN="${TRAIN_ENV}/bin/accelerate"
FRAMEWORK_NAME=QwenPI_v3
CONFIG_YAML="${CONFIG_YAML:-${SCRIPT_DIR}/starvla_qwenpiv3_muka_franka.yaml}"
BASE_VLM="${BASE_VLM:-${REPO_ROOT}/playground/Pretrained_models/Qwen3-VL-4B-Instruct}"
DATA_ROOT_DIR="${DATA_ROOT_DIR:-/mnt/dataset/wfm-chuyao/IRASim-starVLA}"
DATA_MIX="${DATA_MIX:-muka_franka}"
EPISODE_SPLIT_MANIFEST="${EPISODE_SPLIT_MANIFEST:-${DATA_ROOT_DIR}/franka-data/meta/starvla_train_val_split.json}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-${REPO_ROOT}/results/Checkpoints}"
RUN_ID="${RUN_ID:-muka_franka_qwenpiv3}"
PER_DEVICE_BATCH_SIZE=2
GRADIENT_ACCUMULATION_STEPS=1
# Five full train-set equivalents at global batch 16:
# ceil(5 * 226996 train transitions / 16) = 70937 optimizer updates.
MAX_TRAIN_STEPS=70937
NUM_WARMUP_STEPS=500
IS_RESUME=true
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
# Freeze only the Qwen3-VL visual encoder; fine-tune the language backbone and
# PIv3 action expert (action_model plus its layer-wise projectors).
FREEZE_MODULES="${FREEZE_MODULES:-qwen_vl_interface.model.model.visual}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT_DIR}/${RUN_ID}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"

if [[ ! -f "${BASE_VLM}/config.json" ]]; then
  echo "Missing Qwen3-VL backbone at ${BASE_VLM}" >&2
  exit 1
fi
if [[ ! -f "${DATA_ROOT_DIR}/franka-data/meta/modality.json" ]]; then
  echo "Missing StarVLA modality map under ${DATA_ROOT_DIR}/franka-data" >&2
  exit 1
fi
if [[ ! -f "${EPISODE_SPLIT_MANIFEST}" ]]; then
  echo "Missing StarVLA train/validation manifest at ${EPISODE_SPLIT_MANIFEST}" >&2
  exit 1
fi
if [[ ! -x "${ACCELERATE_BIN}" ]]; then
  echo "Missing shared training environment: ${ACCELERATE_BIN}" >&2
  exit 1
fi

if [[ -z "${NUM_PROCESSES:-}" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "NUM_PROCESSES is unset and no NVIDIA GPUs were detected" >&2
    exit 1
  fi
  NUM_PROCESSES="$(nvidia-smi -L | wc -l | tr -d ' ')"
fi
if [[ "${NUM_PROCESSES}" -lt 1 ]]; then
  echo "NUM_PROCESSES must be at least 1" >&2
  exit 1
fi

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_BLOCKING_WAIT="${NCCL_BLOCKING_WAIT:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-3600}"
mkdir -p "${LOG_DIR}"
printf '[%s] env=%s framework=%s num_processes=%s\n' \
  "$(date --iso-8601=seconds)" "${TRAIN_ENV}" "${FRAMEWORK_NAME}" "${NUM_PROCESSES}" | tee -a "${LOG_FILE}"

TRAIN_ARGS=(
  --config_yaml "${CONFIG_YAML}"
  --framework.name "${FRAMEWORK_NAME}"
  --framework.qwenvl.base_vlm "${BASE_VLM}"
  --framework.qwenvl.attn_implementation "${ATTN_IMPLEMENTATION}"
  --datasets.vla_data.data_root_dir "${DATA_ROOT_DIR}"
  --datasets.vla_data.data_mix "${DATA_MIX}"
  --datasets.vla_data.episode_split_manifest "${EPISODE_SPLIT_MANIFEST}"
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}"
  --trainer.gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}"
  --trainer.num_warmup_steps "${NUM_WARMUP_STEPS}"
  --trainer.is_resume "${IS_RESUME}"
  --trainer.save_interval "${SAVE_INTERVAL}"
  --trainer.eval_interval "${EVAL_INTERVAL}"
  --run_root_dir "${RUN_ROOT_DIR}"
  --run_id "${RUN_ID}"
)
if [[ -n "${FREEZE_MODULES}" ]]; then
  TRAIN_ARGS+=(--trainer.freeze_modules "${FREEZE_MODULES}")
fi

"${ACCELERATE_BIN}" launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  starVLA/training/train_starvla.py \
  "${TRAIN_ARGS[@]}" \
  "$@" 2>&1 | tee -a "${LOG_FILE}"
