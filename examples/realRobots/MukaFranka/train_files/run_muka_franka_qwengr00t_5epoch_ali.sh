#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IRASIM_ROOT=/mnt/world_foundational_model/chuyao/IRASim
SOURCE_RUN_ID=muka_franka_qwengr00t_ppu8_bs2_ga1_10k_warmup500_20260829T190040Z
RESUME_RUN_ID=muka_franka_qwengr00t_5epoch_resume_from10k
RUN_ROOT_DIR="${IRASIM_ROOT}/results/Checkpoints"
SOURCE_CHECKPOINT="${RUN_ROOT_DIR}/${SOURCE_RUN_ID}/checkpoints/steps_10000_pytorch_model.pt"
RESUME_CHECKPOINT_DIR="${RUN_ROOT_DIR}/${RESUME_RUN_ID}/checkpoints"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT_DIR}/steps_10000_pytorch_model.pt"

if [[ ! -f "${SOURCE_CHECKPOINT}" ]]; then
  echo "Missing 10k GR00T checkpoint: ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi
mkdir -p "${RESUME_CHECKPOINT_DIR}"
if [[ ! -e "${RESUME_CHECKPOINT}" ]]; then
  ln "${SOURCE_CHECKPOINT}" "${RESUME_CHECKPOINT}"
fi

export TRAIN_ENV=/mnt/world_foundational_model/chuyao/venvs/fastwam-ppu
export BASE_VLM="${IRASIM_ROOT}/pretrained_models/Qwen3-VL-4B-Instruct"
export DATA_ROOT_DIR="${IRASIM_ROOT}"
export EPISODE_SPLIT_MANIFEST="${IRASIM_ROOT}/franka-data/meta/starvla_train_val_split.json"
export RUN_ROOT_DIR
export RUN_ID="${RESUME_RUN_ID}"
export NUM_PROCESSES=8
export CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export PPU_SDK=/usr/local/PPU_SDK
export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export CUDA_PATH=/usr/local/PPU_SDK/CUDA_SDK
export CUDA_TOOLKIT_ROOT=/usr/local/PPU_SDK/CUDA_SDK
export SAILSHMEM_DIR=/usr/local/PPU_SDK/sailSHMEM
export PATH="/usr/local/PPU_SDK/CUDA_SDK/bin:/usr/local/PPU_SDK/asight/bin:/usr/local/PPU_SDK/bin:/usr/local/PPU_SDK/ppu-smi/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/accl-p:/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:/usr/local/PPU_SDK/sailSHMEM/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/usr/local/PPU_SDK/CUDA_SDK/lib64:/usr/local/PPU_SDK/lib:${LIBRARY_PATH:-}"

exec "${SCRIPT_DIR}/run_muka_franka_qwengr00t.sh"
