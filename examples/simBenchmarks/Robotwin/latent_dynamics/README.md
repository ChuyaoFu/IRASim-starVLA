# Compressed-latent dynamics study

This experiment tests whether robot-video dynamics can be learned directly in
the frozen Qwen S-VAE space. It does not reconstruct RGB and it does not train
a policy.

Each transition is aligned as:

`z_t, action_t, state_t, task_id -> z_(t+1)`

The success/failure label is never provided to the model. It is retained only
to report validation metrics separately for successful and failed episodes.

## Formal experiment matrix

1. Export all contiguous train and validation trajectories through frozen Qwen,
   E1, and E2. The fixed split contains 45 success + 45 failure train episodes
   and 5 success + 5 failure validation episodes per task.
2. Verify sequence-cache E1/E2 latents against recomputation from the frozen
   codecs.
3. Run a fixed-batch raw-versus-normalized v-prediction overfit gate.
4. Evaluate the E2 persistence baseline.
5. Train and evaluate the deterministic E2 transformer baseline.
6. Train and evaluate action-conditioned E2 diffusion with seeds 3047, 3048,
   and 3049.
7. Train an E2 diffusion no-action ablation.
8. Train an E1 four-latent diffusion representation ablation.
9. Evaluate one-step fidelity and autoregressive horizons 4, 8, and 16 in latent
   space, decoded DeepStack features, and the complete Qwen injection path.

The E2 model operates on `[3 views, 108 spatial tokens, 96 channels]`. The E1
ablation packs its four tap-specific 96-D latents into 384 channels at each of
the same spatial locations; it does not introduce extra query or resampling
tokens.

## Run on eight GPUs

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_latent_dynamics_study_8gpu.sh
```

The launcher explicitly prefers
`/mnt/dataset/wfm-envs/chuyao/envs/fastwam/bin/python`. Missing Python-only
dependencies are installed as wheels in the shared dependency directory; no
`apt-get` package is needed. Cache shards, checkpoints, rollout reports, and
passed gates are resumable.

On the single A800 smoke node, the formal 384-wide/6-block model measured
0.11 s per E2 optimizer step and 0.15 s per E1 step at batch size 32. The full
eight-GPU split has 291 steps per epoch per rank. Allow roughly 3--4 hours for
the default matrix on eight A800s (up to 5 hours under shared-filesystem I/O
contention): 10--20 minutes for the 24 GiB sequence cache, 2--3 hours for six
30-epoch training runs, and 10--25 minutes for gates, seven full-Qwen rollout
evaluations, and summary generation.

Useful smoke-test overrides are:

```bash
NUM_GPUS=1 CUDA_VISIBLE_DEVICES=0 \
MAX_EPISODES_PER_SPLIT=1 EPOCHS=1 BATCH_SIZE=4 EVAL_BATCH_SIZE=4 \
HIDDEN_DIM=96 DEPTH=2 NUM_HEADS=4 OVERFIT_ITERATIONS=20 \
OVERFIT_MAX_LOSS_RATIO=1 MAX_TRAIN_TRANSITIONS_PER_RANK=64 \
MAX_VAL_TRANSITIONS_PER_RANK=32 EVAL_MAX_EPISODES=2 \
ONE_STEP_STARTS_PER_EPISODE=1 ROLLOUT_STARTS_PER_EPISODE=1 \
NUM_SAMPLES=2 SAMPLING_STEPS=2 SEEDS=3047 \
SEQUENCE_CACHE=/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/qwen_e1e2_sequence_smoke_v1 \
RUNS_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/latent_dynamics_smoke \
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_latent_dynamics_study_8gpu.sh
```

## Conditional-bidirectional oracle replay (v2)

The v2 study leaves every v1 checkpoint and launcher untouched.  It tests a
compact LightEWM/Wan-style DiT directly on the frozen E2 latent with the
following deliberately conservative configuration:

- input/output latent: `[T, 3 views, 9, 12, 96]`;
- one clean history frame and eight jointly denoised future frames;
- `first_frame_causal` video mask (future frames are mutually bidirectional);
- `group_diagonal` action-to-future mask;
- Wan shifted rectified flow with velocity target `noise - clean`;
- no x-space prediction and no shortcut training; and
- learned 2x2 patchify/unpatchify, including a cropped padding row for the
  9x12 Qwen grid.

The deterministic baseline instantiates the exact same model class and model
configuration.  It receives zero future queries and directly regresses the
clean future chunk, so the two trainable models have identical parameter
counts and training-window budgets.

This experiment is implemented inside the starVLA codebase.  The train/eval
entry points live in this directory, while the reusable DiT module is
`starVLA/model/modules/conditional_bidirectional_latent_dit.py`.  LightEWM is
an architectural reference only; the oracle replay job does not import or
execute the LightEWM repository.

The first evaluation is intentionally oracle-conditioned.  It supplies the
held-out trajectory's action chunks and state at each eight-frame chunk
boundary.  Only the first visual latent is teacher-forced; later visual chunk
starts use the model's previous prediction.  Reports therefore measure
trajectory replay under known controls, not policy-conditioned counterfactual
dynamics.

Run the matched study on eight GPUs with:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_oracle_bidirectional_dynamics_8gpu.sh
```

The default per-GPU train/eval batch size is 64.  On a single A800-80GB the
36.42M-parameter model used about 23.4 GiB at batch 64; measured peaks for
batch 16/32/64/128 were approximately 6.2/11.9/23.4/46.4 GiB.  Batch 64 is
used as the eight-GPU default because batch 128 would raise the global batch
to 1024 and reduce the number of optimizer updates too aggressively.  Both
values remain configurable through `BATCH_SIZE` and `EVAL_BATCH_SIZE`.

Training is budgeted by optimizer updates rather than epochs.  The formal
run performs at least 5,000 and at most 10,000 updates, with 250-step linear
LR warmup followed by cosine decay.  After the minimum budget, training stops
only when four consecutive 500-step validations fail to improve clean NMSE
by at least 0.002.  EMA exactly copies the online model for its first 100
updates before using decay 0.999, preventing short large-batch runs from
retaining random initialization.  Validation is run on both raw and EMA
weights; the lower-NMSE version is recorded in `best.pt` and used by oracle
replay.  The default output root is
`checkpoints/oracle_bidirectional_dynamics_converged/`, preserving the
invalid 690-step batch-64 run for diagnosis.

A small single-A800 smoke run can be launched without editing the script:

```bash
NUM_GPUS=1 CUDA_VISIBLE_DEVICES=0 \
MIN_TRAIN_STEPS=1 MAX_TRAIN_STEPS=1 EARLY_STOPPING_PATIENCE=0 \
VAL_EVERY_STEPS=1 WARMUP_STEPS=0 EMA_WARMUP_STEPS=1 \
EPOCHS=1 WINDOWS_PER_EPISODE=2 BATCH_SIZE=2 EVAL_BATCH_SIZE=2 \
HIDDEN_DIM=192 DEPTH=3 NUM_HEADS=4 \
OVERFIT_ITERATIONS=20 OVERFIT_MAX_LOSS_RATIO=1.0 \
MAX_EPISODES_PER_SPLIT=1 MAX_VAL_WINDOWS_PER_RANK=8 EVAL_MAX_EPISODES=1 \
STARTS_PER_EPISODE=1 NUM_SAMPLES=1 SAMPLING_STEPS=2 \
RUNS_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/oracle_bidirectional_smoke \
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_oracle_bidirectional_dynamics_8gpu.sh
```

Formal outputs are written under
`checkpoints/oracle_bidirectional_dynamics_converged/` and the final matched
comparison is `oracle_summary.md`.

## IRASim-style VLM world model (v3)

The paper-facing successor is documented in
[`docs/IRASIM_VLM_WORLD_MODEL.md`](../../../../docs/IRASIM_VLM_WORLD_MODEL.md).
It adds a no-patchify 768-D factorized space/time DiT, same-index pose
conditioning, long-term memory, Qwen-native language features, variable
8/16/24/32-frame horizons, streaming cache I/O, and W&B denoising/sampling
curves.  The v1/v2 studies above remain unchanged for reproducibility.
