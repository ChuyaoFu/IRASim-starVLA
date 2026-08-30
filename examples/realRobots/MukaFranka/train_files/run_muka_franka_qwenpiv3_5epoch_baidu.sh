#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
SOURCE_RUN_ID=muka_franka_qwenpiv3
RESUME_RUN_ID=muka_franka_qwenpiv3_5epoch_resume_from5k
RUN_ROOT_DIR="${REPO_ROOT}/results/Checkpoints"
SOURCE_CHECKPOINT="${RUN_ROOT_DIR}/${SOURCE_RUN_ID}/checkpoints/steps_5000_pytorch_model.pt"
RESUME_CHECKPOINT_DIR="${RUN_ROOT_DIR}/${RESUME_RUN_ID}/checkpoints"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT_DIR}/steps_5000_pytorch_model.pt"

if [[ ! -f "${SOURCE_CHECKPOINT}" ]]; then
  echo "Missing 5k QwenPI_v3 checkpoint: ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi
mkdir -p "${RESUME_CHECKPOINT_DIR}"
if [[ ! -e "${RESUME_CHECKPOINT}" ]]; then
  ln "${SOURCE_CHECKPOINT}" "${RESUME_CHECKPOINT}"
fi

export RUN_ROOT_DIR
export RUN_ID="${RESUME_RUN_ID}"
export NUM_PROCESSES=8

exec "${SCRIPT_DIR}/run_muka_franka_qwenpiv3.sh"
