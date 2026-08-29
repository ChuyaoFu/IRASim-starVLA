# IRASim-style VLM latent world model

This is the v3 dynamics path for TokenWorld.  It leaves the earlier 36M
LightEWM-style oracle-replay experiment unchanged and adds an IRASim-B-scale
model for the paper-facing VLM representation study.

## What E1 and E2 mean

Qwen DeepStack supplies four teacher targets per camera view: three merger
features taken after DeepStack layers 5, 11, and 17, plus the final merger
feature.  Each target has 108 spatial tokens and 2560 channels.

- **E1 (`e1_multi_latent_oracle`)** runs the shared S-VAE encoder separately
  on all four teacher targets.  It therefore stores four independent 96-D
  latents per view (`[3 views, 4 taps, 108 tokens, 96]`) and reconstructs them
  with four decoder heads.  It is a high-bandwidth oracle/reference: its
  dynamics representation carries four times the E2 latent payload.
- **E2 (`e2_final_single_latent`)** encodes only the final Qwen merger feature
  into one 96-D latent per view (`[3 views, 108 tokens, 96]`).  Four decoder
  heads reconstruct the three intermediate DeepStack targets and the final
  target from this single latent.  E2 asks whether one compact final-feature
  representation retains the information needed by all injection depths.

E1 and E2 are controlled representation variants, not two consecutive encoder
stages.  The checkpoints currently under
`checkpoints/deepstack_single_latent_study/` are three-seed, four-task codec
experiments.  They prove the pipeline and comparison; they are not the final
50-task S-VAE checkpoint for formal world-model training.

The formal v3 world model now uses the all-task `symmetric_qwen` S-VAE.  Like
E2 it stores one 96-D latent at every final post-merger spatial position, but
its symmetric encoder/decoder reconstructs the final Qwen feature directly
rather than reconstructing four DeepStack taps.  E1/E2 remain controlled
representation ablations.

## Model contract

Default design-validation model:

- symmetric-Qwen input/output: `[B, T, 3, 9, 12, 96]`;
- no patchify: every frame contains exactly `3 * 9 * 12 = 324` transformer
  tokens, and each 96-D token is mapped with `Linear(96, 768)`;
- hidden size 768, 12 heads, 12 transformer blocks (six spatial/temporal
  pairs), matching the IRASim-B depth/width scale;
- spatial attention over all 324 multi-view tokens inside each frame;
- temporal attention over a token's memory/history/future trajectory;
- clean memory/history queries cannot attend to future keys, while all valid
  future frames attend to one another bidirectionally;
- the pose at each frame enters both spatial and temporal blocks through
  frame-wise AdaLN-zero;
- task language uses the native Qwen tokenizer and frozen Qwen input-token
  embeddings, followed by trainable projection/cross-attention; and
- shifted rectified-flow velocity prediction, EMA 0.9999, and independent
  pose/language classifier-free dropout.

IRASim's Apache-2.0 space/time factorization, AdaLN-zero, conditioning dropout,
LR, gradient clipping, EMA, and 300k-step formal budget are the direct design
references.  The implementation is native to StarVLA because its data and
output domains are Qwen S-VAE tokens rather than RGB VAE feature maps.

## Data alignment and horizons

The full RoboTwin scan established that `action[t]` is exactly equal to
`observation.state[t]` for all 4,999 episodes.  The v3 loader verifies that
identity when a shard is first opened and then ignores `action`.

For a future starting at cache-frame index `f`, frame stride `s`, local
history length `H=4`, and horizon `K`:

```text
history vision/pose = [f-4s, f-3s, f-2s, f-s]
future  vision/pose = [f, f+s, ..., f+(K-1)s]
```

Thus pose and target vision always use the same index.  State is only a
condition and is never predicted.  The design-validation cache is exported
directly at 10 Hz and therefore uses `s=1`; a lossless 50-Hz cache can instead
use `s=5`.  `K` is sampled from `{8,16,24,32}` and padded to 32 with an exact
loss/attention mask.  Equal sampling weights give K=32 25% of optimizer steps
without deleting short episodes from all other horizons.

Four memory frames are sampled before local history at a default spacing of
10 downsampled steps (1 second at 10 Hz).  Early-episode missing memory slots
are masked instead of removing the training window.

Episode shards are streamed through a rank-local LRU.  The trainer never
preloads the complete latent cache into CPU memory.

## Cache plan

Do not launch formal dynamics from the four-task study codec.  Once the final
all-task symmetric-Qwen S-VAE checkpoint is selected, use its all-task manifest.
The existing `tokenworld_episode_split.json` is the four-task study manifest
and must remain unchanged.

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA

python -m torch.distributed.run --standalone --nproc_per_node 8 \
  examples/simBenchmarks/Robotwin/latent_dynamics/export_symmetric_qwen_sequence_cache.py \
  --codec-checkpoint /mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/robotwin_all50_symmetric_qwen_svae_seed3047/best.pt \
  --manifest /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/tokenworld_episode_split_all50_seed3047.json \
  --export-frame-stride 5 \
  --output /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/qwen_symmetric_50tasks_10hz_v1

python \
  examples/simBenchmarks/Robotwin/latent_dynamics/export_symmetric_qwen_sequence_cache.py \
  --output /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/qwen_symmetric_50tasks_10hz_v1 \
  --finalize-only
```

The exporter defaults to `--expected-task-count 50`, hashes the Qwen config,
manifest, and S-VAE checkpoint, and verifies `action == state` in every
episode.  The Qwen language cache is tiny and is created automatically by the
training launcher if absent.

Storage estimates for 1,093,180 source frames (BF16, excluding filesystem and
metadata overhead):

| Cache | Bytes per frame | 50 Hz | 10 Hz |
|---|---:|---:|---:|
| symmetric/E2-sized (`3*108*96`) | 60.75 KiB | about 63.3 GiB | about 12.7 GiB |
| E1 + E2 | 303.75 KiB | about 316 GiB | about 63 GiB |

The launcher defaults to the 10-Hz cache for the first architecture and
conditioning iterations.  Export a separate 50-Hz cache only when testing
temporal-rate ablations; do not run Qwen and S-VAE online inside the dynamics
training loop.

## Training and W&B

The launcher reads the W&B credential only from `WANDB_API_KEY`.  It does not
accept a key argument and never writes the key to config, checkpoint, source,
or logs.

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
export WANDB_API_KEY='...'
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_irasim_vlm_dynamics_8gpu.sh
```

Defaults are 100k optimizer steps for design validation, global batch 64
(`2/GPU * 8 GPUs * accumulation 4`), LR `1e-4`, 2k warmup, cosine decay,
gradient clip `0.1`, and EMA `0.9999`.  Once the gates below pass, set
`MAX_TRAIN_STEPS=300000` for an IRASim-matched formal budget.

Before a long run, the eight-GPU node should execute a one-step integration
smoke against any valid single-96D cache (the old four-task E2 cache is sufficient for
this plumbing check):

```bash
SEQUENCE_CACHE=/path/to/e2_sequence_cache \
LATENT_METHOD=e2_final_single_latent \
RUNS_ROOT=/tmp/tokenworld_v3_smoke RUN_NAME=one_step \
WANDB_MODE=disabled MAX_TRAIN_STEPS=1 WARMUP_STEPS=0 \
HISTORY_LENGTH=2 MEMORY_LENGTH=2 HORIZONS=2,4 HORIZON_WEIGHTS=1,1 \
HIDDEN_DIM=64 DEPTH=2 NUM_HEADS=4 BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=1 VAL_EVERY_STEPS=1 \
MAX_VAL_WINDOWS_PER_HORIZON=1 SAMPLE_EVERY_STEPS=0 \
MAX_EPISODES_PER_SPLIT=16 \
FRAME_STRIDE=5 \
bash examples/simBenchmarks/Robotwin/latent_dynamics/run_irasim_vlm_dynamics_8gpu.sh
```

This smoke validates the CUDA/DDP path and creates a real Qwen language cache;
it is not a representation or convergence result.

W&B records:

- velocity loss, reconstructed-x0 NMSE, LR, gradient norm, EMA decay;
- throughput, maximum allocated GPU memory, and actual horizon fractions;
- four sigma-bin velocity losses (to detect high-noise undertraining);
- raw and EMA validation MSE/NMSE/cosine separately for K=8/16/24/32; and
- periodic 20-step sampled NMSE for all four horizons.

## Required gates before the 300k run

1. **Representation gate:** final 50-task symmetric S-VAE reconstruction and Qwen-injection
   fidelity meet the frozen codec threshold; otherwise dynamics curves are not
   interpretable.
2. **Alignment gate:** sampled windows confirm exact same-index pose/vision,
   10-Hz spacing, variable-horizon masks, and clean-history protection.
3. **Optimization gate:** one small batch overfits; conditioned diffusion beats
   no-pose and shuffled-pose controls; language distinguishes tasks sharing
   similar initial scenes.
4. **Architecture gate (up to 100k):** compare no memory vs four memory frames,
   pose AdaLN vs pose token concatenation, factorized vs compact full attention,
   and K curriculum/weights.  Select by sampled long-horizon metrics, not only
   denoising loss.
5. **Formal scale (300k+):** use all 50 success/failure task sets, three seeds,
   E1 representation upper bound, no-language/no-memory/no-pose ablations, and
   closed-loop policy evaluation.  Decoder-to-RGB remains a qualitative
   interpretability result rather than the central contribution.

The 100k checkpoint is a design-selection result, not a claim of convergence.
Diffusion quality commonly keeps improving after denoising loss appears flat;
the sampled K=16/24/32 curves and closed-loop success determine whether a run
has trained long enough.
