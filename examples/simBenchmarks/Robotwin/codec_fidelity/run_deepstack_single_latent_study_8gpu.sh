#!/usr/bin/env bash
set -euo pipefail

# End-to-end eight-GPU E1-E4 study for one Qwen visual latent with full
# DeepStack decoder outputs. All stages are resumable at cache-shard/run level.

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
SHARED_PYTHON=${SHARED_PYTHON:-/mnt/dataset/wfm-envs/chuyao/envs/fastwam/bin/python}
if [[ -n "${PYTHON_BIN:-}" ]]; then
  RESOLVED_PYTHON=${PYTHON_BIN}
elif [[ -x "${SHARED_PYTHON}" ]]; then
  RESOLVED_PYTHON=${SHARED_PYTHON}
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  RESOLVED_PYTHON=${CONDA_PREFIX}/bin/python
else
  RESOLVED_PYTHON=$(command -v python3)
fi
PYTHON_BIN=$("${RESOLVED_PYTHON}" -c 'import sys; print(sys.executable)')

MODEL=${MODEL:-/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct}
DATA_ROOT=${DATA_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot}
DEPS_DIR=${DEPS_DIR:-/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps}
CACHE_ROOT=${CACHE_ROOT:-${DATA_ROOT}/qwen3vl4b_deepstack_codec_fidelity_cache_v2}
RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study}
LOG_DIR=${LOG_DIR:-${REPO_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/deepstack_single_latent_study_8gpu.log}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NUM_GPUS=${NUM_GPUS:-8}
METHODS=${METHODS:-"e1_multi_latent_oracle e2_final_single_latent e3_fused_single_latent e4_fused_shared_decoder"}
SEEDS=${SEEDS:-"3047 3048 3049"}
TRAIN_FRAMES_PER_EPISODE=${TRAIN_FRAMES_PER_EPISODE:-32}
VAL_FRAMES_PER_EPISODE=${VAL_FRAMES_PER_EPISODE:-0}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-12}
EPOCHS=${EPOCHS:-20}
BATCH_SIZE=${BATCH_SIZE:-4}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-2}
TOKEN_DIM=${TOKEN_DIM:-96}
PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
DEPTH=${DEPTH:-3}
NUM_HEADS=${NUM_HEADS:-16}
LEARNING_RATE=${LEARNING_RATE:-1.0e-4}
KL_WEIGHT=${KL_WEIGHT:-1.0e-6}
VAL_EVERY=${VAL_EVERY:-5}
FUNCTIONAL_FRAMES_PER_EPISODE=${FUNCTIONAL_FRAMES_PER_EPISODE:-10}
FUNCTIONAL_MAX_FRAMES=${FUNCTIONAL_MAX_FRAMES:-400}
IDENTITY_MAX_FRAMES=${IDENTITY_MAX_FRAMES:-16}
INSTALL_MISSING=${INSTALL_MISSING:-1}
FORCE_CACHE=${FORCE_CACHE:-0}
FORCE_IDENTITY=${FORCE_IDENTITY:-0}
FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_FUNCTIONAL=${FORCE_FUNCTIONAL:-0}

mkdir -p "${LOG_DIR}" "${RUNS_ROOT}"
exec > >(tee -a "${LOG_FILE}") 2>&1

export PYTHONPATH="${DEPS_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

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
  export LD_LIBRARY_PATH="${NCCL_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

echo "Qwen DeepStack single-latent E1-E4 study"
echo "  Python:  ${PYTHON_BIN}"
echo "  Cache:   ${CACHE_ROOT}"
echo "  Outputs: ${RUNS_ROOT}"
echo "  Methods: ${METHODS}"
echo "  Seeds:   ${SEEDS}"
echo "  GPUs:    ${CUDA_VISIBLE_DEVICES}"
echo "  Loss:    mean_tap(MSE + cosine) + ${KL_WEIGHT} * KL; no RGB"

cd "${REPO_ROOT}"
PREFLIGHT_ARGS=(
  examples/simBenchmarks/Robotwin/codec_fidelity/preflight_codec_fidelity.py
  --model "${MODEL}"
  --data-root "${DATA_ROOT}"
  --deps-dir "${DEPS_DIR}"
  --required-gpus "${NUM_GPUS}"
)
if [[ "${INSTALL_MISSING}" == "1" ]]; then
  PREFLIGHT_ARGS+=(--install-missing)
fi
"${PYTHON_BIN}" "${PREFLIGHT_ARGS[@]}"

TORCHRUN=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${NUM_GPUS}")
EXTRACT_ARGS=(
  examples/simBenchmarks/Robotwin/codec_fidelity/extract_qwen_deepstack_teacher_cache.py
  --model "${MODEL}"
  --data-root "${DATA_ROOT}"
  --output "${CACHE_ROOT}"
  --train-frames-per-episode "${TRAIN_FRAMES_PER_EPISODE}"
  --val-frames-per-episode "${VAL_FRAMES_PER_EPISODE}"
  --max-episodes-per-split "${MAX_EPISODES_PER_SPLIT}"
  --image-batch-size "${IMAGE_BATCH_SIZE}"
)
if [[ "${FORCE_CACHE}" == "1" ]]; then
  EXTRACT_ARGS+=(--overwrite)
fi
"${TORCHRUN[@]}" "${EXTRACT_ARGS[@]}"
"${PYTHON_BIN}" "${EXTRACT_ARGS[@]}" --finalize-only

IDENTITY_OUTPUT="${RUNS_ROOT}/identity_parity.json"
IDENTITY_PASSED=0
if [[ -f "${IDENTITY_OUTPUT}" ]]; then
  IDENTITY_PASSED=$("${PYTHON_BIN}" - "${IDENTITY_OUTPUT}" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    print(1 if json.load(handle).get("passed") else 0)
PY
  )
fi
if [[ "${FORCE_IDENTITY}" == "1" || "${IDENTITY_PASSED}" != "1" ]]; then
  "${TORCHRUN[@]}" \
    examples/simBenchmarks/Robotwin/codec_fidelity/verify_qwen_deepstack_identity.py \
    --cache "${CACHE_ROOT}" \
    --output "${IDENTITY_OUTPUT}" \
    --model "${MODEL}" \
    --max-frames "${IDENTITY_MAX_FRAMES}"
else
  echo "Skipping passed full-Qwen identity parity: ${IDENTITY_OUTPUT}"
fi

for method in ${METHODS}; do
  for seed in ${SEEDS}; do
    run_dir="${RUNS_ROOT}/${method}/seed_${seed}"
    if [[ "${FORCE_TRAIN}" != "1" && -f "${run_dir}/metrics.json" && -f "${run_dir}/best.pt" ]]; then
      echo "Skipping completed DeepStack codec run: ${run_dir}"
    else
      "${TORCHRUN[@]}" \
        examples/simBenchmarks/Robotwin/codec_fidelity/train_deepstack_codec_fidelity.py \
        --cache "${CACHE_ROOT}" \
        --output "${run_dir}" \
        --method "${method}" \
        --seed "${seed}" \
        --token-dim "${TOKEN_DIM}" \
        --projection-hidden-dim "${PROJECTION_HIDDEN_DIM}" \
        --depth "${DEPTH}" \
        --num-heads "${NUM_HEADS}" \
        --kl-weight "${KL_WEIGHT}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --eval-batch-size "${EVAL_BATCH_SIZE}" \
        --learning-rate "${LEARNING_RATE}" \
        --val-every "${VAL_EVERY}"
    fi

    if [[ "${FORCE_FUNCTIONAL}" != "1" && -f "${run_dir}/functional_fidelity.json" ]]; then
      echo "Skipping completed full-Qwen functional evaluation: ${run_dir}"
    else
      "${TORCHRUN[@]}" \
        examples/simBenchmarks/Robotwin/codec_fidelity/evaluate_qwen_deepstack_functional_fidelity.py \
        --cache "${CACHE_ROOT}" \
        --checkpoint "${run_dir}/best.pt" \
        --output "${run_dir}/functional_fidelity.json" \
        --model "${MODEL}" \
        --frames-per-episode "${FUNCTIONAL_FRAMES_PER_EPISODE}" \
        --max-frames "${FUNCTIONAL_MAX_FRAMES}" \
        --seed "${seed}"
    fi
  done
done

"${PYTHON_BIN}" \
  examples/simBenchmarks/Robotwin/codec_fidelity/summarize_deepstack_single_latent_study.py \
  --runs-root "${RUNS_ROOT}"

echo "Study complete: ${RUNS_ROOT}/summary.md"
