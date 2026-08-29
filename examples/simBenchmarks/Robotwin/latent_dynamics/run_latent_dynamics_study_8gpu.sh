#!/usr/bin/env bash
set -euo pipefail

# Resumable end-to-end study of whether a world model can operate in the
# frozen 96-D S-VAE space.  The formal defaults use all 360/40 episodes and
# execute every experiment in a fixed order on eight GPUs.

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
TEACHER_CACHE=${TEACHER_CACHE:-${DATA_ROOT}/qwen3vl4b_deepstack_codec_fidelity_cache_v2}
E1_CHECKPOINT=${E1_CHECKPOINT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study/e1_multi_latent_oracle/seed_3048/best.pt}
E2_CHECKPOINT=${E2_CHECKPOINT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study/e2_final_single_latent/seed_3048/best.pt}
SEQUENCE_CACHE=${SEQUENCE_CACHE:-${DATA_ROOT}/qwen3vl4b_e1e2_latent_sequence_cache_v1}
RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/latent_dynamics_study}
DEPS_DIR=${DEPS_DIR:-/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps}
LOG_DIR=${LOG_DIR:-${REPO_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/latent_dynamics_study_8gpu.log}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NUM_GPUS=${NUM_GPUS:-8}
SEEDS=${SEEDS:-"3047 3048 3049"}
REFERENCE_SEED=${REFERENCE_SEED:-3047}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}
IMAGE_BATCH_SIZE=${IMAGE_BATCH_SIZE:-12}
MINIMUM_FREE_GIB=${MINIMUM_FREE_GIB:-35}

HIDDEN_DIM=${HIDDEN_DIM:-384}
DEPTH=${DEPTH:-6}
NUM_HEADS=${NUM_HEADS:-6}
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-32}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-32}
LEARNING_RATE=${LEARNING_RATE:-2.0e-4}
VAL_EVERY=${VAL_EVERY:-5}
DIFFUSION_STEPS=${DIFFUSION_STEPS:-1000}
MAX_TRAIN_TRANSITIONS_PER_RANK=${MAX_TRAIN_TRANSITIONS_PER_RANK:-0}
MAX_VAL_TRANSITIONS_PER_RANK=${MAX_VAL_TRANSITIONS_PER_RANK:-0}

OVERFIT_ITERATIONS=${OVERFIT_ITERATIONS:-300}
OVERFIT_HIDDEN_DIM=${OVERFIT_HIDDEN_DIM:-192}
OVERFIT_DEPTH=${OVERFIT_DEPTH:-3}
OVERFIT_NUM_HEADS=${OVERFIT_NUM_HEADS:-6}
OVERFIT_MAX_LOSS_RATIO=${OVERFIT_MAX_LOSS_RATIO:-0.35}
ONE_STEP_STARTS_PER_EPISODE=${ONE_STEP_STARTS_PER_EPISODE:-10}
ROLLOUT_STARTS_PER_EPISODE=${ROLLOUT_STARTS_PER_EPISODE:-2}
NUM_SAMPLES=${NUM_SAMPLES:-4}
SAMPLING_STEPS=${SAMPLING_STEPS:-20}
EVAL_MAX_EPISODES=${EVAL_MAX_EPISODES:-0}

INSTALL_MISSING=${INSTALL_MISSING:-1}
FORCE_CACHE=${FORCE_CACHE:-0}
FORCE_GATES=${FORCE_GATES:-0}
FORCE_TRAIN=${FORCE_TRAIN:-0}
FORCE_EVAL=${FORCE_EVAL:-0}

mkdir -p "${LOG_DIR}" "${RUNS_ROOT}" "${RUNS_ROOT}/gates"
exec > >(tee -a "${LOG_FILE}") 2>&1

export PYTHONPATH="${DEPS_DIR}:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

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

echo "Latent dynamics study"
echo "  Python: ${PYTHON_BIN}"
echo "  GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "  Cache: ${SEQUENCE_CACHE}"
echo "  Outputs: ${RUNS_ROOT}"
echo "  Seeds: ${SEEDS}"
echo "  Alignment: z_t, action_t, state_t -> z_(t+1)"
echo "  Resolution: 384x288; 3 views; 108 spatial tokens/view"

cd "${REPO_ROOT}"
PREFLIGHT_ARGS=(
  examples/simBenchmarks/Robotwin/latent_dynamics/preflight_latent_dynamics.py
  --model "${MODEL}"
  --data-root "${DATA_ROOT}"
  --teacher-cache "${TEACHER_CACHE}"
  --e1-checkpoint "${E1_CHECKPOINT}"
  --e2-checkpoint "${E2_CHECKPOINT}"
  --cache-parent "$(dirname "${SEQUENCE_CACHE}")"
  --deps-dir "${DEPS_DIR}"
  --required-gpus "${NUM_GPUS}"
  --minimum-free-gib "${MINIMUM_FREE_GIB}"
)
if [[ "${INSTALL_MISSING}" == "1" ]]; then
  PREFLIGHT_ARGS+=(--install-missing)
fi
"${PYTHON_BIN}" "${PREFLIGHT_ARGS[@]}"

TORCHRUN=("${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node "${NUM_GPUS}")
json_passed() {
  local path=$1
  if [[ ! -f "${path}" ]]; then
    return 1
  fi
  "${PYTHON_BIN}" - "${path}" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    if not json.load(handle).get("passed", False):
        raise SystemExit(1)
PY
}

EXPORT_ARGS=(
  examples/simBenchmarks/Robotwin/latent_dynamics/export_latent_sequence_cache.py
  --model "${MODEL}"
  --data-root "${DATA_ROOT}"
  --e1-checkpoint "${E1_CHECKPOINT}"
  --e2-checkpoint "${E2_CHECKPOINT}"
  --output "${SEQUENCE_CACHE}"
  --image-height 288
  --image-width 384
  --image-batch-size "${IMAGE_BATCH_SIZE}"
  --max-episodes-per-split "${MAX_EPISODES_PER_SPLIT}"
)
if [[ "${FORCE_CACHE}" == "1" ]]; then
  EXPORT_ARGS+=(--overwrite)
fi
"${TORCHRUN[@]}" "${EXPORT_ARGS[@]}"
"${PYTHON_BIN}" "${EXPORT_ARGS[@]}" --finalize-only

IDENTITY_OUTPUT="${RUNS_ROOT}/gates/sequence_cache_identity.json"
if [[ "${FORCE_GATES}" == "1" ]] || ! json_passed "${IDENTITY_OUTPUT}"; then
  "${TORCHRUN[@]}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/verify_latent_sequence_cache.py \
    --cache "${SEQUENCE_CACHE}" \
    --teacher-cache "${TEACHER_CACHE}" \
    --output "${IDENTITY_OUTPUT}" \
    --max-frames 32
else
  echo "Skipping existing sequence-cache identity gate: ${IDENTITY_OUTPUT}"
fi

OVERFIT_OUTPUT="${RUNS_ROOT}/gates/diffusion_overfit.json"
if [[ "${FORCE_GATES}" == "1" ]] || ! json_passed "${OVERFIT_OUTPUT}"; then
  "${PYTHON_BIN}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/overfit_diffusion_gate.py \
    --cache "${SEQUENCE_CACHE}" \
    --output "${OVERFIT_OUTPUT}" \
    --latent-method e2_final_single_latent \
    --iterations "${OVERFIT_ITERATIONS}" \
    --hidden-dim "${OVERFIT_HIDDEN_DIM}" \
    --depth "${OVERFIT_DEPTH}" \
    --num-heads "${OVERFIT_NUM_HEADS}" \
    --max-normalized-loss-ratio "${OVERFIT_MAX_LOSS_RATIO}"
else
  echo "Skipping existing diffusion overfit gate: ${OVERFIT_OUTPUT}"
fi

run_train() {
  local latent_method=$1
  local training_method=$2
  local seed=$3
  local run_dir=$4
  if [[ "${FORCE_TRAIN}" != "1" && -f "${run_dir}/metrics.json" && -f "${run_dir}/best.pt" ]]; then
    echo "Skipping completed training: ${run_dir}"
    return
  fi
  "${TORCHRUN[@]}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/train_latent_dynamics.py \
    --cache "${SEQUENCE_CACHE}" \
    --output "${run_dir}" \
    --latent-method "${latent_method}" \
    --training-method "${training_method}" \
    --seed "${seed}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --depth "${DEPTH}" \
    --num-heads "${NUM_HEADS}" \
    --diffusion-steps "${DIFFUSION_STEPS}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --learning-rate "${LEARNING_RATE}" \
    --val-every "${VAL_EVERY}" \
    --max-train-transitions-per-rank "${MAX_TRAIN_TRANSITIONS_PER_RANK}" \
    --max-val-transitions-per-rank "${MAX_VAL_TRANSITIONS_PER_RANK}"
}

run_eval() {
  local latent_method=$1
  local prediction_method=$2
  local seed=$3
  local run_dir=$4
  local checkpoint=${5:-}
  local output="${run_dir}/rollouts.json"
  if [[ "${FORCE_EVAL}" != "1" && -f "${output}" ]]; then
    echo "Skipping completed rollout evaluation: ${output}"
    return
  fi
  local eval_args=(
    examples/simBenchmarks/Robotwin/latent_dynamics/evaluate_latent_rollouts.py
    --cache "${SEQUENCE_CACHE}"
    --teacher-cache "${TEACHER_CACHE}"
    --output "${output}"
    --latent-method "${latent_method}"
    --prediction-method "${prediction_method}"
    --model "${MODEL}"
    --one-step-starts-per-episode "${ONE_STEP_STARTS_PER_EPISODE}"
    --rollout-starts-per-episode "${ROLLOUT_STARTS_PER_EPISODE}"
    --num-samples "${NUM_SAMPLES}"
    --sampling-steps "${SAMPLING_STEPS}"
    --max-episodes "${EVAL_MAX_EPISODES}"
    --seed "${seed}"
  )
  if [[ -n "${checkpoint}" ]]; then
    eval_args+=(--checkpoint "${checkpoint}")
  fi
  "${TORCHRUN[@]}" "${eval_args[@]}"
}

# Baseline 1: z_(t+1) = z_t.
PERSISTENCE_DIR="${RUNS_ROOT}/persistence/e2"
run_eval e2_final_single_latent persistence "${REFERENCE_SEED}" "${PERSISTENCE_DIR}"

# Baseline 2: deterministic one-step transformer.
DETERMINISTIC_DIR="${RUNS_ROOT}/deterministic/e2/seed_${REFERENCE_SEED}"
run_train e2_final_single_latent deterministic "${REFERENCE_SEED}" "${DETERMINISTIC_DIR}"
run_eval e2_final_single_latent deterministic "${REFERENCE_SEED}" "${DETERMINISTIC_DIR}" "${DETERMINISTIC_DIR}/best.pt"

# Main experiment: three E2 diffusion seeds.
for seed in ${SEEDS}; do
  run_dir="${RUNS_ROOT}/diffusion/e2/seed_${seed}"
  run_train e2_final_single_latent diffusion "${seed}" "${run_dir}"
  run_eval e2_final_single_latent diffusion "${seed}" "${run_dir}" "${run_dir}/best.pt"
done

# Causal ablation: remove action_t but retain state/task/z_t.
NO_ACTION_DIR="${RUNS_ROOT}/diffusion_no_action/e2/seed_${REFERENCE_SEED}"
run_train e2_final_single_latent diffusion_no_action "${REFERENCE_SEED}" "${NO_ACTION_DIR}"
run_eval e2_final_single_latent diffusion_no_action "${REFERENCE_SEED}" "${NO_ACTION_DIR}" "${NO_ACTION_DIR}/best.pt"

# Representation ablation: predict the four E1 tap-specific latents jointly.
E1_DIR="${RUNS_ROOT}/diffusion/e1/seed_${REFERENCE_SEED}"
run_train e1_multi_latent_oracle diffusion "${REFERENCE_SEED}" "${E1_DIR}"
run_eval e1_multi_latent_oracle diffusion "${REFERENCE_SEED}" "${E1_DIR}" "${E1_DIR}/best.pt"

read -r -a SEED_ARRAY <<< "${SEEDS}"
"${PYTHON_BIN}" \
  examples/simBenchmarks/Robotwin/latent_dynamics/summarize_latent_dynamics.py \
  --runs-root "${RUNS_ROOT}" \
  --cache "${SEQUENCE_CACHE}" \
  --reference-seed "${REFERENCE_SEED}" \
  --seeds "${SEED_ARRAY[@]}"

echo "Study complete: ${RUNS_ROOT}/summary.md"
