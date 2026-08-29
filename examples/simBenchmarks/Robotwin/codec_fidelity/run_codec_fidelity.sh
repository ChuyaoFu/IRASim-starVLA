#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
# The experiment's shared environment is visible from both the one- and
# eight-GPU nodes. PYTHON_BIN remains an explicit override when needed.
SHARED_PYTHON=${SHARED_PYTHON:-/mnt/dataset/wfm-envs/chuyao/envs/fastwam/bin/python}
if [[ -n "${PYTHON_BIN:-}" ]]; then
  RESOLVED_PYTHON=${PYTHON_BIN}
elif [[ -x "${SHARED_PYTHON}" ]]; then
  RESOLVED_PYTHON=${SHARED_PYTHON}
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  RESOLVED_PYTHON=${CONDA_PREFIX}/bin/python
elif command -v python >/dev/null 2>&1; then
  RESOLVED_PYTHON=$(command -v python)
elif command -v python3 >/dev/null 2>&1; then
  RESOLVED_PYTHON=$(command -v python3)
else
  echo "No Python interpreter found. Activate fastwam or set PYTHON_BIN=/path/to/python." >&2
  exit 1
fi
if [[ ! -x "${RESOLVED_PYTHON}" ]]; then
  echo "Python interpreter is not executable: ${RESOLVED_PYTHON}" >&2
  echo "Activate fastwam or set PYTHON_BIN=/path/to/python." >&2
  exit 1
fi
PYTHON_BIN=$("${RESOLVED_PYTHON}" -c 'import sys; print(sys.executable)')
echo "Using Python interpreter: ${PYTHON_BIN}"
MODEL=${MODEL:-/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct}
DATA_ROOT=${DATA_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot}
DEPS_DIR=${DEPS_DIR:-/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps}
CACHE_ROOT=${CACHE_ROOT:-${DATA_ROOT}/qwen3vl4b_codec_fidelity_cache}
RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/codec_fidelity}
NUM_GPUS=${NUM_GPUS:-8}
METHODS=${METHODS:-"symmetric_qwen"}
SEEDS=${SEEDS:-"3047 3048 3049"}
TRAIN_FRAMES_PER_EPISODE=${TRAIN_FRAMES_PER_EPISODE:-32}
VAL_FRAMES_PER_EPISODE=${VAL_FRAMES_PER_EPISODE:-0}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-12}
EPOCHS=${EPOCHS:-20}
BATCH_SIZE=${BATCH_SIZE:-8}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
TOKEN_DIM=${TOKEN_DIM:-96}
PROJECTION_HIDDEN_DIM=${PROJECTION_HIDDEN_DIM:-1024}
KL_WEIGHT=${KL_WEIGHT:-1.0e-6}
SYMMETRIC_NUM_HEADS=${SYMMETRIC_NUM_HEADS:-16}
LEGACY_NUM_HEADS=${LEGACY_NUM_HEADS:-8}
DEPTH=${DEPTH:-3}
LEARNING_RATE=${LEARNING_RATE:-}
VAL_EVERY=${VAL_EVERY:-5}
FUNCTIONAL_FRAMES_PER_EPISODE=${FUNCTIONAL_FRAMES_PER_EPISODE:-2}
FUNCTIONAL_MAX_FRAMES=${FUNCTIONAL_MAX_FRAMES:-512}
INSTALL_MISSING=${INSTALL_MISSING:-1}
FORCE_CACHE=${FORCE_CACHE:-0}
FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_FUNCTIONAL=${FORCE_FUNCTIONAL:-0}

export PYTHONPATH="${DEPS_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

# PyTorch wheels sometimes keep NCCL below site-packages/nvidia/nccl/lib.
# Add it when present; do not rely on a node-local apt installation.
NCCL_LIB_DIR=$(${PYTHON_BIN} - <<'PY'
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
  examples/simBenchmarks/Robotwin/codec_fidelity/extract_qwen_teacher_cache.py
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

for method in ${METHODS}; do
  for seed in ${SEEDS}; do
    run_dir="${RUNS_ROOT}/${method}/seed_${seed}"
    if [[ "${FORCE_TRAIN}" != "1" && -f "${run_dir}/metrics.json" && -f "${run_dir}/best.pt" ]]; then
      echo "Skipping completed codec run: ${run_dir}"
    else
      if [[ "${method}" == "symmetric_qwen" ]]; then
        method_num_heads=${SYMMETRIC_NUM_HEADS}
        method_learning_rate=${LEARNING_RATE:-1.0e-4}
      else
        method_num_heads=${LEGACY_NUM_HEADS}
        method_learning_rate=${LEARNING_RATE:-3.0e-4}
      fi
      "${TORCHRUN[@]}" \
        examples/simBenchmarks/Robotwin/codec_fidelity/train_codec_fidelity.py \
        --cache "${CACHE_ROOT}" \
        --output "${run_dir}" \
        --method "${method}" \
        --seed "${seed}" \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --eval-batch-size "${EVAL_BATCH_SIZE}" \
        --token-dim "${TOKEN_DIM}" \
        --projection-hidden-dim "${PROJECTION_HIDDEN_DIM}" \
        --kl-weight "${KL_WEIGHT}" \
        --depth "${DEPTH}" \
        --num-heads "${method_num_heads}" \
        --learning-rate "${method_learning_rate}" \
        --val-every "${VAL_EVERY}"
    fi

    if [[ "${FORCE_FUNCTIONAL}" != "1" && -f "${run_dir}/functional_fidelity.json" ]]; then
      echo "Skipping completed functional evaluation: ${run_dir}"
    else
      "${TORCHRUN[@]}" \
        examples/simBenchmarks/Robotwin/codec_fidelity/evaluate_qwen_functional_fidelity.py \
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
  examples/simBenchmarks/Robotwin/codec_fidelity/summarize_codec_fidelity.py \
  --runs-root "${RUNS_ROOT}"
