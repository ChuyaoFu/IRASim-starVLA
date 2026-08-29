# Qwen3-VL codec fidelity experiment

This pipeline answers one isolated question: can a compact shared-token codec
reconstruct held-out Qwen3-VL merger features without materially changing the
frozen Qwen text stack? It does **not** train a policy or a world model.

## Fixed contract

- Canonical teacher: `Qwen3-VL-4B-Instruct`.
- RoboTwin input: 288×384 `[height,width]`.
- Qwen grid: `[1,18,24]`, hence 108 merged tokens per view.
- Teacher shape: `108×2560` per view.
- Primary compact shape: `108×96` per view (26.67× fewer scalars).
- Split: the immutable 45-success + 45-failure training and 5+5 validation
  episodes per task from `tokenworld_episode_split.json`.
- Training cache: 32 trajectory-wide frames per training episode.
- Validation cache: every held-out frame.

The default cache is approximately 30.3 GiB: 17.8 GiB of sampled training
features plus 12.5 GiB of complete validation features, with about 2 GiB of
uint8 96×128 RGB targets. A full all-frame BF16 teacher cache would exceed
125 GiB and is intentionally not the default.

## Methods

- `symmetric_qwen` (primary): preserves all 108 tokens and compresses only
  `2560→96`. Its encoder is three freshly initialized Qwen3-VL-style vision
  blocks followed by an MLP that parameterizes 96-channel posterior mean and
  log-variance. Training uses reparameterized samples. The decoder mirrors the
  semantic path: a two-layer expansion MLP followed by three freshly
  initialized Qwen3-VL-style vision blocks. The blocks use LayerNorm,
  bias-bearing QKV self-attention, 2D RoPE, GELU MLPs and residual connections.
  Encoder and decoder parameters are independent.
- `legacy_mlp`: adaptive token pooling plus MLP channel bottleneck.
- `deterministic_transformer`: the earlier learned-query Transformer baseline.
- `psvae_no_pixel`: variational semantic codec without RGB reconstruction.
- `psvae`: semantic + KL + auxiliary RGB reconstruction.

`symmetric_qwen` has no query tokens, resampling, RGB decoder or pixel loss. It
is an S-VAE rather than a deterministic autoencoder:

```text
L = L_semantic + lambda_KL * L_KL
L_semantic = MSE + cosine_distance
lambda_KL = 1e-6 by default
```

The KL term regularizes every `108×96` diagonal-Gaussian posterior toward
`N(0,I)`. It follows the LDM reduction convention: sum token/channel KL per
view, then average views. The paper does not publish its exact KL coefficient;
the default `1e-6` follows the LDM configuration cited by the paper and is
exposed as `KL_WEIGHT` for controlled ablation. Evaluation, checkpoint export
and world-model cache generation use the posterior mean.

The existing cache still contains the RGB targets used by the historical
`psvae` baseline, but the symmetric run neither moves them to GPU nor uses
them in its loss.

The old methods and checkpoints remain loadable for controlled comparison.
They retain their original `16×96` bitrate and behavior.

## Eight-GPU run

### Production all-50-task S-VAE

For the codec that will feed downstream diffusion training, use the streaming
launcher.  It reserves five validation episodes per task and outcome, assigns
every remaining available episode to train, and consumes every train frame
from all three camera views.  Frozen Qwen features exist only for the current
optimizer step and are never written to a feature cache:

```bash
source /mnt/dataset/wfm-envs/chuyao/bin/activate
conda activate fastwam
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA

bash examples/simBenchmarks/Robotwin/codec_fidelity/run_robotwin_all50_svae_8gpu.sh
```

The default one-epoch plan contains 4,499 train episodes, 984,003 train
frames, 2,952,009 unique training views and 46,143 optimizer steps at an 8×8
view batch.  A complete pass is deliberately the default because it already
matches the roughly 50k-step Cube run; `EPOCHS` can be overridden.  The run
writes `resume.pt` every 5,000 steps and removes it after successful
completion.  Use `best.pt` with `common.load_codec_checkpoint` for diffusion
feature export.  `best.pt`, `final.pt` and `last.pt` are hard-linked when they
refer to identical weights.

The all-task split is stored separately as
`tokenworld_episode_split_all50_seed3047.json`, so the historical four-task
fidelity manifest is not overwritten.  RoboTwin failure data contains only 49
`place_a2b_left` episodes; consequently that task has 44 failure-train
episodes after reserving five for validation, while every other
task/outcome has 45.  No episode is unused.

### Sampled codec-fidelity study

The primary launcher performs dependency checks, resumable cache extraction,
three symmetric-codec seeds, frozen-Qwen functional evaluation and aggregation:

```bash
source /mnt/dataset/wfm-envs/chuyao/bin/activate
conda activate fastwam
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA

NUM_GPUS=8 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_symmetric_qwen_codec.sh
```

For the final fixed eight-A800 S-VAE configuration, use the one-command
launcher (it also appends stdout/stderr to `logs/symmetric_qwen_svae_8gpu.log`):

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_symmetric_qwen_svae_8gpu.sh
```

The launcher defaults to the shared environment interpreter at
`/mnt/dataset/wfm-envs/chuyao/envs/fastwam/bin/python`; activating it first is
optional. To select another compatible environment, pass its interpreter
explicitly:

```bash
PYTHON_BIN=/path/to/shared/conda/env/bin/python \
NUM_GPUS=8 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_codec_fidelity.sh
```

The symmetric model is substantially larger than the old query baselines
because all six Transformer blocks operate at 2560 dimensions. Cache
extraction and every seed remain resumable, so a node preemption does not
discard completed episode shards or finished runs.

Useful overrides:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NUM_GPUS=8 \
METHODS="symmetric_qwen" \
SEEDS="3047 3048 3049" \
EPOCHS=20 \
TOKEN_DIM=96 \
PROJECTION_HIDDEN_DIM=1024 \
KL_WEIGHT=1.0e-6 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_codec_fidelity.sh
```

To reproduce the historical baselines, explicitly set:

```bash
METHODS="legacy_mlp deterministic_transformer psvae_no_pixel psvae" \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_codec_fidelity.sh
```

Completed shards and runs are skipped. Set `FORCE_CACHE=1`, `FORCE_TRAIN=1`
or `FORCE_FUNCTIONAL=1` only when an intentional rebuild is needed. A cache
directory cannot be silently reused with different frame-sampling parameters.

## No node-local apt dependency

The pipeline reads MP4 files through the PyAV Python wheel and never invokes
the system `ffmpeg` command. The preflight checks CUDA, GPU count, NCCL, model
files, split manifest and a real video decode. Missing lightweight Python
dependencies can be installed as binary wheels under the shared directory:

```text
/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps
```

This is added to `PYTHONPATH` by the launcher. PyTorch itself is never
implicitly reinstalled; the shared `fastwam` environment supplies the matched
PyTorch/CUDA runtime on both the one- and eight-GPU nodes.

## One-GPU smoke test

```bash
NUM_GPUS=1 \
METHODS=symmetric_qwen \
CACHE_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/codec_fidelity_smoke \
RUNS_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/codec_fidelity_smoke \
TRAIN_FRAMES_PER_EPISODE=2 \
VAL_FRAMES_PER_EPISODE=2 \
MAX_EPISODES_PER_SPLIT=1 \
EPOCHS=1 \
SEEDS=3047 \
FUNCTIONAL_FRAMES_PER_EPISODE=1 \
FUNCTIONAL_MAX_FRAMES=1 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_codec_fidelity.sh
```

Smoke metrics only validate plumbing and must not be interpreted as model
quality.

## Outputs

```text
<cache>/cache_plan.json
<cache>/cache_spec.json
<cache>/index.json
<cache>/{train,val}/<dataset>/episode_XXXXXX.{pt,json}

<runs>/<method>/seed_<seed>/best.pt
<runs>/<method>/seed_<seed>/last.pt
<runs>/<method>/seed_<seed>/metrics.json
<runs>/<method>/seed_<seed>/functional_fidelity.json
<runs>/summary.json
<runs>/summary.md
```

Primary representation metrics are feature NMSE, cosine, R² and latent
effective rank. Functional metrics compare teacher/reconstructed injections
through the same frozen Qwen text stack: text-hidden NMSE/cosine, final-logit
cosine, teacher→reconstruction KL and next-token top-1 agreement.

## Full DeepStack single-latent study

The original cache and evaluator above intentionally remain unchanged, so old
checkpoints and final-merger-only results stay reproducible.  The v2 study uses
a separate cache containing four same-shaped Qwen targets per view:

```text
[deepstack layer 5, deepstack layer 11, deepstack layer 17, final merger]
                           4 x 108 x 2560
```

All three DeepStack targets have already passed through Qwen's corresponding
vision merger.  The codec therefore reconstructs four `108x2560` tensors; it
does not predict pre-merger grids, RGB, resampled tokens or learned queries.
The one-latent variants always export exactly one `108x96` tensor per view.

Four controlled variants are run in this order:

- `e1_multi_latent_oracle`: one `108x96` latent per target (four latents),
  shared encoder blocks and four independent decoder heads.  This is the
  high-bitrate reference.
- `e2_final_single_latent`: encode only the final merger into one latent, then
  reconstruct final + all three DeepStack targets with independent heads.
- `e3_fused_single_latent`: fuse all four teacher targets into one latent,
  retaining independent decoder heads.  Comparing E2/E3 separates source
  information from single-latent capacity.
- `e4_fused_shared_decoder`: the same fused single latent with one
  tap-conditioned shared decoder.  Comparing E3/E4 tests decoder sharing.

Every variant uses the same held-out split and objective:

```text
mean_over_4_taps(MSE + cosine_distance) + 1e-6 * KL
```

Before training, a mandatory identity test injects the cached final feature
into the image-token positions and the three cached DeepStack features into
the first three Qwen language layers.  It compares that path with vanilla RGB
Qwen and stops the study if text hidden states or logits do not match.  The
post-training functional evaluator uses the same complete injection path, so
v2 results measure full pretrained-Qwen behavior rather than the earlier
no-DeepStack approximation.

Run all cache extraction, identity validation, E1-E4 training (three seeds per
variant), full-Qwen functional evaluation and aggregation sequentially on one
eight-GPU node:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_deepstack_single_latent_study_8gpu.sh
```

The default v2 cache is large because every validation frame is retained and
each view now contains four BF16 targets.  The launcher is episode-shard
resumable.  Completed seeds and functional evaluations are skipped unless the
corresponding `FORCE_*` option is set.  Results are written below
`/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_single_latent_study`,
with the final comparison in `summary.md` and `summary.json`.

With the current split, the v2 feature payload is approximately 121 GiB
(71 GiB train + 50 GiB validation).  E1/E2 contain 1.194B parameters, E3
1.202B and E4 485M.  A real one-GPU A800 smoke test at batch size 4 measured
about 20.3 GiB peak allocated memory for the largest variant and 8.3 GiB for
E4.  The complete default matrix is 4 variants x 3 seeds x 20 epochs; allow
roughly 40--55 hours on eight A800s, including functional evaluation and
checkpoint I/O.  The two FP32 checkpoints retained per run require about
91 GiB across the default matrix.

For a one-seed plumbing smoke test, use a fresh cache and run only one method:

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 \
METHODS=e2_final_single_latent SEEDS=3047 \
TRAIN_FRAMES_PER_EPISODE=2 VAL_FRAMES_PER_EPISODE=2 \
MAX_EPISODES_PER_SPLIT=1 EPOCHS=1 \
IDENTITY_MAX_FRAMES=1 FUNCTIONAL_MAX_FRAMES=1 \
CACHE_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/deepstack_smoke_v2 \
RUNS_ROOT=/mnt/dataset/wfm-chuyao/TokenWorld/checkpoints/deepstack_smoke_v2 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_deepstack_single_latent_study_8gpu.sh
```
