#!/usr/bin/env bash
set -euo pipefail

# Train and compare matched-size deterministic and LightEWM-style
# conditional-bidirectional velocity models.  Evaluation replays held-out
# trajectories with oracle action chunks and oracle state at chunk boundaries.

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
SEQUENCE_CACHE=${SEQUENCE_CACHE:-${DATA_ROOT}/qwen3vl4b_e1e2_latent_sequence_cache_v1}
E1_CHECKPOINT=${E1_CHECKPOINT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study/e1_multi_latent_oracle/seed_3048/best.pt}
E2_CHECKPOINT=${E2_CHECKPOINT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study/e2_final_single_latent/seed_3048/best.pt}
RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/oracle_bidirectional_dynamics_converged}
DEPS_DIR=${DEPS_DIR:-/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps}
LOG_DIR=${LOG_DIR:-${REPO_ROOT}/logs}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/oracle_bidirectional_dynamics_8gpu.log}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NUM_GPUS=${NUM_GPUS:-8}
SEED=${SEED:-3047}
MINIMUM_FREE_GIB=${MINIMUM_FREE_GIB:-20}

HISTORY_LENGTH=${HISTORY_LENGTH:-1}
PREDICTION_HORIZON=${PREDICTION_HORIZON:-8}
HIDDEN_DIM=${HIDDEN_DIM:-512}
DEPTH=${DEPTH:-8}
NUM_HEADS=${NUM_HEADS:-8}
PATCH_SIZE=${PATCH_SIZE:-2}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-0}
FLOW_SHIFT=${FLOW_SHIFT:-5.0}

EPOCHS=${EPOCHS:-30}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-10000}
MIN_TRAIN_STEPS=${MIN_TRAIN_STEPS:-5000}
WINDOWS_PER_EPISODE=${WINDOWS_PER_EPISODE:-32}
# A800-80GB benchmark (36.42M model): batch 64 peaks at ~23.4 GiB per GPU.
# Keep this below the batch-128 capacity point (~46.4 GiB) to leave margin for
# DDP/NCCL variance while providing 4x fewer optimizer steps than batch 16.
BATCH_SIZE=${BATCH_SIZE:-64}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-64}
LEARNING_RATE=${LEARNING_RATE:-2.0e-4}
VAL_EVERY=${VAL_EVERY:-5}
VAL_EVERY_STEPS=${VAL_EVERY_STEPS:-500}
WARMUP_STEPS=${WARMUP_STEPS:-250}
EMA_DECAY=${EMA_DECAY:-0.999}
EMA_WARMUP_STEPS=${EMA_WARMUP_STEPS:-100}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-4}
EARLY_STOPPING_MIN_DELTA=${EARLY_STOPPING_MIN_DELTA:-0.002}
MAX_VAL_WINDOWS_PER_RANK=${MAX_VAL_WINDOWS_PER_RANK:-0}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}

OVERFIT_ITERATIONS=${OVERFIT_ITERATIONS:-200}
OVERFIT_MAX_LOSS_RATIO=${OVERFIT_MAX_LOSS_RATIO:-0.4}
STARTS_PER_EPISODE=${STARTS_PER_EPISODE:-2}
NUM_SAMPLES=${NUM_SAMPLES:-4}
SAMPLING_STEPS=${SAMPLING_STEPS:-20}
EVAL_MAX_EPISODES=${EVAL_MAX_EPISODES:-0}

INSTALL_MISSING=${INSTALL_MISSING:-1}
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

echo "Conditional-bidirectional oracle replay study"
echo "  Python: ${PYTHON_BIN}"
echo "  GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "  Cache: ${SEQUENCE_CACHE}"
echo "  Model: H=${HISTORY_LENGTH}, K=${PREDICTION_HORIZON}, D=${HIDDEN_DIM}, depth=${DEPTH}, heads=${NUM_HEADS}"
echo "  Train: ${MIN_TRAIN_STEPS}-${MAX_TRAIN_STEPS} optimizer steps, batch=${BATCH_SIZE}/GPU, LR warmup=${WARMUP_STEPS}"
echo "  Early stop: patience=${EARLY_STOPPING_PATIENCE} validations, min_delta=${EARLY_STOPPING_MIN_DELTA}"
echo "  EMA: decay=${EMA_DECAY}, exact-copy warmup=${EMA_WARMUP_STEPS} steps; raw and EMA are both validated"
echo "  Fixed configuration: group_diagonal action mask, velocity objective, no shortcut"

cd "${REPO_ROOT}"
if [[ ! -f "${SEQUENCE_CACHE}/cache_spec.json" || ! -f "${SEQUENCE_CACHE}/index.json" ]]; then
  echo "Sequence cache is incomplete: ${SEQUENCE_CACHE}" >&2
  echo "Run the existing latent sequence exporter before this study." >&2
  exit 1
fi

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
  [[ -f "${path}" ]] || return 1
  "${PYTHON_BIN}" - "${path}" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    if not json.load(handle).get("passed", False):
        raise SystemExit(1)
PY
}

training_complete() {
  local path=$1
  local method=$2
  [[ -f "${path}" ]] || return 1
  "${PYTHON_BIN}" - \
    "${path}" "${method}" "${MAX_TRAIN_STEPS}" "${MIN_TRAIN_STEPS}" "${BATCH_SIZE}" \
    "${HIDDEN_DIM}" "${DEPTH}" "${NUM_HEADS}" "${LEARNING_RATE}" \
    "${WARMUP_STEPS}" "${EMA_DECAY}" "${EMA_WARMUP_STEPS}" \
    "${EARLY_STOPPING_PATIENCE}" "${EARLY_STOPPING_MIN_DELTA}" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    report = json.load(handle)
expected_method = sys.argv[2]
expected_steps = int(sys.argv[3])
minimum_steps = int(sys.argv[4])
if report.get("training_method") != expected_method:
    raise SystemExit(1)
if not report.get("completed", False):
    raise SystemExit(1)
if int(report.get("global_step", -1)) < minimum_steps:
    raise SystemExit(1)
if int(report.get("target_train_steps", -1)) != expected_steps:
    raise SystemExit(1)
run = report.get("run_config", {})
expected = {
    "min_train_steps": minimum_steps,
    "batch_size": int(sys.argv[5]),
    "hidden_dim": int(sys.argv[6]),
    "depth": int(sys.argv[7]),
    "num_heads": int(sys.argv[8]),
    "learning_rate": float(sys.argv[9]),
    "warmup_steps": int(sys.argv[10]),
    "ema_decay": float(sys.argv[11]),
    "ema_warmup_steps": int(sys.argv[12]),
    "early_stopping_patience": int(sys.argv[13]),
    "early_stopping_min_delta": float(sys.argv[14]),
}
for key, value in expected.items():
    if run.get(key) != value:
        raise SystemExit(1)
PY
}

evaluation_complete() {
  local output=$1
  local checkpoint=${2:-}
  [[ -f "${output}" ]] || return 1
  "${PYTHON_BIN}" - "${output}" "${checkpoint}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
with open(sys.argv[1]) as handle:
    report = json.load(handle)
checkpoint = sys.argv[2]
if not checkpoint:
    if report.get("prediction_method") != "persistence":
        raise SystemExit(1)
else:
    digest_builder = hashlib.sha256()
    with Path(checkpoint).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest_builder.update(chunk)
    digest = digest_builder.hexdigest()
    if report.get("checkpoint_sha256") != digest:
        raise SystemExit(1)
PY
}

OVERFIT_OUTPUT=${RUNS_ROOT}/gates/windowed_overfit.json
if [[ "${FORCE_GATES}" == "1" ]] || ! json_passed "${OVERFIT_OUTPUT}"; then
  "${PYTHON_BIN}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/overfit_windowed_dynamics_gate.py \
    --cache "${SEQUENCE_CACHE}" \
    --output "${OVERFIT_OUTPUT}" \
    --history-length "${HISTORY_LENGTH}" \
    --prediction-horizon "${PREDICTION_HORIZON}" \
    --patch-size "${PATCH_SIZE}" \
    --iterations "${OVERFIT_ITERATIONS}" \
    --max-loss-ratio "${OVERFIT_MAX_LOSS_RATIO}" \
    --seed "${SEED}"
else
  echo "Skipping completed overfit gate: ${OVERFIT_OUTPUT}"
fi

run_train() {
  local method=$1
  local run_dir=$2
  if [[ "${FORCE_TRAIN}" != "1" && -f "${run_dir}/best.pt" ]] && \
     training_complete "${run_dir}/metrics.json" "${method}"; then
    echo "Skipping completed training: ${run_dir}"
    return
  fi
  "${TORCHRUN[@]}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/train_windowed_latent_dynamics.py \
    --cache "${SEQUENCE_CACHE}" \
    --output "${run_dir}" \
    --training-method "${method}" \
    --seed "${SEED}" \
    --history-length "${HISTORY_LENGTH}" \
    --prediction-horizon "${PREDICTION_HORIZON}" \
    --hidden-dim "${HIDDEN_DIM}" \
    --depth "${DEPTH}" \
    --num-heads "${NUM_HEADS}" \
    --patch-size "${PATCH_SIZE}" \
    --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
    --flow-shift "${FLOW_SHIFT}" \
    --epochs "${EPOCHS}" \
    --max-train-steps "${MAX_TRAIN_STEPS}" \
    --min-train-steps "${MIN_TRAIN_STEPS}" \
    --windows-per-episode "${WINDOWS_PER_EPISODE}" \
    --batch-size "${BATCH_SIZE}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --learning-rate "${LEARNING_RATE}" \
    --warmup-steps "${WARMUP_STEPS}" \
    --ema-decay "${EMA_DECAY}" \
    --ema-warmup-steps "${EMA_WARMUP_STEPS}" \
    --early-stopping-patience "${EARLY_STOPPING_PATIENCE}" \
    --early-stopping-min-delta "${EARLY_STOPPING_MIN_DELTA}" \
    --val-every "${VAL_EVERY}" \
    --val-every-steps "${VAL_EVERY_STEPS}" \
    --max-val-windows-per-rank "${MAX_VAL_WINDOWS_PER_RANK}" \
    --max-episodes-per-split "${MAX_EPISODES_PER_SPLIT}"
}

run_eval() {
  local method=$1
  local run_dir=$2
  local checkpoint=${3:-}
  local output=${run_dir}/oracle_replay.json
  if [[ "${FORCE_EVAL}" != "1" ]] && evaluation_complete "${output}" "${checkpoint}"; then
    echo "Skipping completed evaluation: ${output}"
    return
  fi
  local args=(
    examples/simBenchmarks/Robotwin/latent_dynamics/evaluate_oracle_trajectory_replay.py
    --cache "${SEQUENCE_CACHE}"
    --teacher-cache "${TEACHER_CACHE}"
    --output "${output}"
    --prediction-method "${method}"
    --model "${MODEL}"
    --starts-per-episode "${STARTS_PER_EPISODE}"
    --num-samples "${NUM_SAMPLES}"
    --sampling-steps "${SAMPLING_STEPS}"
    --history-length "${HISTORY_LENGTH}"
    --prediction-horizon "${PREDICTION_HORIZON}"
    --max-episodes "${EVAL_MAX_EPISODES}"
    --seed "${SEED}"
  )
  if [[ -n "${checkpoint}" ]]; then
    args+=(--checkpoint "${checkpoint}")
  fi
  "${TORCHRUN[@]}" "${args[@]}"
}

PERSISTENCE_DIR=${RUNS_ROOT}/persistence/e2
DETERMINISTIC_DIR=${RUNS_ROOT}/deterministic/e2/seed_${SEED}
DIFFUSION_DIR=${RUNS_ROOT}/diffusion/e2/seed_${SEED}

run_eval persistence "${PERSISTENCE_DIR}"

run_train deterministic "${DETERMINISTIC_DIR}"
run_eval deterministic "${DETERMINISTIC_DIR}" "${DETERMINISTIC_DIR}/best.pt"

run_train diffusion "${DIFFUSION_DIR}"
run_eval diffusion "${DIFFUSION_DIR}" "${DIFFUSION_DIR}/best.pt"

"${PYTHON_BIN}" \
  examples/simBenchmarks/Robotwin/latent_dynamics/summarize_oracle_trajectory_replay.py \
  --runs-root "${RUNS_ROOT}" \
  --seed "${SEED}"

echo "Study complete: ${RUNS_ROOT}/oracle_summary.md"
