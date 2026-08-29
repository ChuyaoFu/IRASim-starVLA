#!/usr/bin/env bash
set -euo pipefail

# IRASim-B-scale, no-patchify Qwen-latent world-model training.
# The W&B credential is read only from WANDB_API_KEY in the process environment.

REPO_ROOT=${REPO_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/starVLA}
SHARED_PYTHON=${SHARED_PYTHON:-/mnt/dataset/wfm-envs/chuyao/envs/fastwam/bin/python}
PYTHON_BIN=${PYTHON_BIN:-${SHARED_PYTHON}}
MODEL=${MODEL:-/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct}
SEQUENCE_CACHE=${SEQUENCE_CACHE:-/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/qwen_symmetric_50tasks_10hz_v1}
LANGUAGE_CACHE=${LANGUAGE_CACHE:-${SEQUENCE_CACHE}/qwen_task_language_tokens.pt}
RUNS_ROOT=${RUNS_ROOT:-/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/irasim_vlm_world_model}
RUN_NAME=${RUN_NAME:-irasim_b_symmetric_10hz_k8-32_seed3047}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NUM_GPUS=${NUM_GPUS:-8}
SEED=${SEED:-3047}
LATENT_METHOD=${LATENT_METHOD:-symmetric_qwen}
HISTORY_LENGTH=${HISTORY_LENGTH:-4}
MEMORY_LENGTH=${MEMORY_LENGTH:-4}
FRAME_STRIDE=${FRAME_STRIDE:-1}
MEMORY_STRIDE=${MEMORY_STRIDE:-10}
HORIZONS=${HORIZONS:-8,16,24,32}
HORIZON_WEIGHTS=${HORIZON_WEIGHTS:-1,1,1,1}
HIDDEN_DIM=${HIDDEN_DIM:-768}
DEPTH=${DEPTH:-12}
NUM_HEADS=${NUM_HEADS:-12}
POSE_DROPOUT=${POSE_DROPOUT:-0.1}
LANGUAGE_DROPOUT=${LANGUAGE_DROPOUT:-0.1}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}
FLOW_SHIFT=${FLOW_SHIFT:-5.0}

# 100k is the design-validation budget.  Set MAX_TRAIN_STEPS=300000 for the
# IRASim-matched formal budget after the representation/conditioning gates pass.
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-100000}
WARMUP_STEPS=${WARMUP_STEPS:-2000}
BATCH_SIZE=${BATCH_SIZE:-2}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
LEARNING_RATE=${LEARNING_RATE:-1.0e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-0.1}
EMA_DECAY=${EMA_DECAY:-0.9999}
EMA_WARMUP_STEPS=${EMA_WARMUP_STEPS:-1000}
LOG_EVERY_STEPS=${LOG_EVERY_STEPS:-10}
VAL_EVERY_STEPS=${VAL_EVERY_STEPS:-1000}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1}
MAX_VAL_WINDOWS_PER_HORIZON=${MAX_VAL_WINDOWS_PER_HORIZON:-64}
SAMPLE_EVERY_STEPS=${SAMPLE_EVERY_STEPS:-5000}
SAMPLING_STEPS=${SAMPLING_STEPS:-20}
SAMPLE_WINDOWS_PER_HORIZON=${SAMPLE_WINDOWS_PER_HORIZON:-2}
LRU_EPISODES=${LRU_EPISODES:-8}
MAX_EPISODES_PER_SPLIT=${MAX_EPISODES_PER_SPLIT:-0}

export WANDB_MODE=${WANDB_MODE:-online}
export WANDB_PROJECT=${WANDB_PROJECT:-tokenworld-vlm-world-model}
export WANDB_RUN_NAME=${WANDB_RUN_NAME:-${RUN_NAME}}
if [[ "${WANDB_MODE}" == "online" && -z "${WANDB_API_KEY:-}" ]]; then
  echo "WANDB_API_KEY must be exported in the shell for online training." >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python is not executable: ${PYTHON_BIN}" >&2
  exit 1
fi
if [[ ! -f "${SEQUENCE_CACHE}/cache_spec.json" || ! -f "${SEQUENCE_CACHE}/index.json" ]]; then
  echo "Final S-VAE sequence cache is not ready: ${SEQUENCE_CACHE}" >&2
  echo "Export the 50-task symmetric-Qwen S-VAE cache before formal dynamics training." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NCCL_ASYNC_ERROR_HANDLING=${NCCL_ASYNC_ERROR_HANDLING:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "${REPO_ROOT}"
mkdir -p "${RUNS_ROOT}/${RUN_NAME}"
if [[ ! -f "${LANGUAGE_CACHE}" ]]; then
  "${PYTHON_BIN}" \
    examples/simBenchmarks/Robotwin/latent_dynamics/export_qwen_language_cache.py \
    --model "${MODEL}" \
    --sequence-cache "${SEQUENCE_CACHE}" \
    --output "${LANGUAGE_CACHE}"
fi

echo "IRASim-style VLM latent world model"
echo "  GPUs: ${NUM_GPUS}; hidden/depth/heads: ${HIDDEN_DIM}/${DEPTH}/${NUM_HEADS}"
echo "  No patchify; history=${HISTORY_LENGTH}; memory=${MEMORY_LENGTH}; horizons=${HORIZONS}"
echo "  10Hz cache -> training stride ${FRAME_STRIDE}"
echo "  Effective global batch: $((BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))"
echo "  Optimizer steps: ${MAX_TRAIN_STEPS}; LR: ${LEARNING_RATE}; W&B mode: ${WANDB_MODE}"

"${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node "${NUM_GPUS}" \
  examples/simBenchmarks/Robotwin/latent_dynamics/train_irasim_vlm_dynamics.py \
  --cache "${SEQUENCE_CACHE}" \
  --language-cache "${LANGUAGE_CACHE}" \
  --output "${RUNS_ROOT}/${RUN_NAME}" \
  --latent-method "${LATENT_METHOD}" \
  --seed "${SEED}" \
  --history-length "${HISTORY_LENGTH}" \
  --memory-length "${MEMORY_LENGTH}" \
  --frame-stride "${FRAME_STRIDE}" \
  --memory-stride "${MEMORY_STRIDE}" \
  --horizons "${HORIZONS}" \
  --horizon-weights "${HORIZON_WEIGHTS}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --depth "${DEPTH}" \
  --num-heads "${NUM_HEADS}" \
  --pose-dropout "${POSE_DROPOUT}" \
  --language-dropout "${LANGUAGE_DROPOUT}" \
  --gradient-checkpointing "${GRADIENT_CHECKPOINTING}" \
  --flow-shift "${FLOW_SHIFT}" \
  --max-train-steps "${MAX_TRAIN_STEPS}" \
  --warmup-steps "${WARMUP_STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --learning-rate "${LEARNING_RATE}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-grad-norm "${MAX_GRAD_NORM}" \
  --ema-decay "${EMA_DECAY}" \
  --ema-warmup-steps "${EMA_WARMUP_STEPS}" \
  --log-every-steps "${LOG_EVERY_STEPS}" \
  --val-every-steps "${VAL_EVERY_STEPS}" \
  --eval-batch-size "${EVAL_BATCH_SIZE}" \
  --max-val-windows-per-horizon "${MAX_VAL_WINDOWS_PER_HORIZON}" \
  --sample-every-steps "${SAMPLE_EVERY_STEPS}" \
  --sampling-steps "${SAMPLING_STEPS}" \
  --sample-windows-per-horizon "${SAMPLE_WINDOWS_PER_HORIZON}" \
  --lru-episodes "${LRU_EPISODES}" \
  --max-episodes-per-split "${MAX_EPISODES_PER_SPLIT}" \
  --wandb-mode "${WANDB_MODE}" \
  --wandb-project "${WANDB_PROJECT}" \
  --wandb-entity "${WANDB_ENTITY:-}" \
  --wandb-run-name "${WANDB_RUN_NAME}"
