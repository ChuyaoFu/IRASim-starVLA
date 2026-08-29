#!/usr/bin/env bash
set -euo pipefail

# Eight-GPU entry point for the channel-only, no-resampling Qwen codec.
# All values remain overridable from the environment.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export NUM_GPUS=${NUM_GPUS:-8}
export METHODS=${METHODS:-symmetric_qwen}
export TOKEN_DIM=${TOKEN_DIM:-96}
export PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
export KL_WEIGHT=${KL_WEIGHT:-1.0e-6}
export DEPTH=${DEPTH:-3}
export SYMMETRIC_NUM_HEADS=${SYMMETRIC_NUM_HEADS:-16}
export LEARNING_RATE=${LEARNING_RATE:-1.0e-4}
export BATCH_SIZE=${BATCH_SIZE:-8}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
export SEEDS=${SEEDS:-"3047 3048 3049"}

exec bash "${SCRIPT_DIR}/run_codec_fidelity.sh"
