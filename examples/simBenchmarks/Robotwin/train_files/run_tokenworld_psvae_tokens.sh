#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
CONFIG=${CONFIG:-${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/tokenworld_starvla_psvae_tokens.yaml}
RUN_ID=${RUN_ID:-tokenworld_qwenoft_psvae_tokens}

export REPO_ROOT CONFIG RUN_ID
exec bash "${REPO_ROOT}/examples/simBenchmarks/Robotwin/train_files/run_tokenworld_shared_tokens.sh"
