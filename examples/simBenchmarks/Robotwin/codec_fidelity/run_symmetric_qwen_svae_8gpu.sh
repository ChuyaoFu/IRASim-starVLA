#!/usr/bin/env bash
set -euo pipefail

# Reproducible eight-A800 run for the final channel-only Qwen S-VAE.
# The shared fastwam interpreter is resolved by run_codec_fidelity.sh, so
# activating conda first is optional. Existing completed seeds are skipped.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export NUM_GPUS=8
export METHODS=symmetric_qwen
export SEEDS=${SEEDS:-"3047 3048 3049"}

export CACHE_ROOT=${CACHE_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/qwen3vl4b_codec_fidelity_cache}
export RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/codec_fidelity}

export EPOCHS=${EPOCHS:-20}
export BATCH_SIZE=${BATCH_SIZE:-8}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
export VAL_EVERY=${VAL_EVERY:-5}

export TOKEN_DIM=${TOKEN_DIM:-96}
export PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
export DEPTH=${DEPTH:-3}
export SYMMETRIC_NUM_HEADS=${SYMMETRIC_NUM_HEADS:-16}
export LEARNING_RATE=${LEARNING_RATE:-1.0e-4}
export KL_WEIGHT=${KL_WEIGHT:-1.0e-6}

export FUNCTIONAL_FRAMES_PER_EPISODE=${FUNCTIONAL_FRAMES_PER_EPISODE:-2}
export FUNCTIONAL_MAX_FRAMES=${FUNCTIONAL_MAX_FRAMES:-512}
export INSTALL_MISSING=${INSTALL_MISSING:-1}

# Reuse the complete teacher cache and completed checkpoints by default.
export FORCE_CACHE=${FORCE_CACHE:-0}
export FORCE_TRAIN=${FORCE_TRAIN:-0}
export FORCE_FUNCTIONAL=${FORCE_FUNCTIONAL:-0}

LOG_DIR=${LOG_DIR:-${REPO_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/symmetric_qwen_svae_8gpu.log}
mkdir -p "${LOG_DIR}"

echo "S-VAE eight-GPU run"
echo "  repository: ${REPO_ROOT}"
echo "  cache:      ${CACHE_ROOT}"
echo "  outputs:    ${RUNS_ROOT}/symmetric_qwen"
echo "  log:        ${LOG_FILE}"
echo "  GPUs:       ${CUDA_VISIBLE_DEVICES}"
echo "  seeds:      ${SEEDS}"
echo "  latent:     108 x ${TOKEN_DIM}"
echo "  loss:       MSE + cosine + ${KL_WEIGHT} * KL (no RGB loss)"

cd "${REPO_ROOT}"
bash "${SCRIPT_DIR}/run_symmetric_qwen_codec.sh" 2>&1 | tee -a "${LOG_FILE}"
