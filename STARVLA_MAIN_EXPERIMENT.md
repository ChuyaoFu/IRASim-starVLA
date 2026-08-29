# TokenWorld × StarVLA main experiment

This experiment replaces the OpenPI/Pi0 policy dependency with the StarVLA
codebase in `starVLA/`.  The invariant is that every Qwen3-based StarVLA policy
uses the same frozen vision encoder and the same explicit shared-token codec.

## Token contract

For `Qwen/Qwen3-VL-4B-Instruct` at the aspect-preserving 288×384
`[height,width]` RoboTwin resolution:

- Qwen vision-transformer hidden dimension: **1024**.
- Patch size: **16**, so one image has 18×24 = **432** raw patch tokens.
- Spatial merge size: **2**, so the VLM receives 9×12 = **108** image tokens.
- Post-merger / Qwen text hidden dimension: **2560** (not 2048).
- Three RoboTwin views therefore produce 324×2560 = **829,440 scalars**.
- The legacy comparison codec produces 3×16×256 = **12,288 scalars**, a
  **67.5× reduction**.
- The PS-VAE comparison codec produces 3×16×96 = **4,608 scalars**, an
  **180× reduction** from native Qwen tokens and a **62.5% reduction** from
  the legacy codec.

The codec lives after the Qwen vision merger and before the language model.
RGB fine-tuning and direct-token inference both pass through the same codec,
so TokenWorld never relies on a policy-only hidden representation.

RoboTwin camera videos are 480×640 `[height,width]`. Training, validation,
token export and deployment resize them directly to 288×384, preserving the
4:3 aspect ratio. Both dimensions are multiples of Qwen3-VL's effective
32-pixel merged-token stride, so the official dynamic-resolution processor
keeps the grid unchanged. The code does not override Qwen's min/max pixel
budget. PS-VAE's auxiliary RGB target is likewise 96×128 rather than square.

## Data split

The only data root is:

```text
/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot
```

After the ModelScope download is complete, build the immutable manifest:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
python starVLA/dataloader/build_tokenworld_episode_split.py \
  --data-root /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot
```

The command scans `(episode_index, task_index)` from parquet, verifies dataset
metadata, installs StarVLA's RoboTwin `modality.json` when needed, and enforces
45 success + 45 failure train and 5 success + 5 failure validation episodes
for every task.  It refuses to write a partial manifest while the download is
incomplete and refuses to silently downsample a task with fewer than 50
episodes in either outcome.

The launch script defaults to the four established main-benchmark tasks. To
build that same subset manually, append:

```bash
--tasks grab_roller place_burger_fries place_container_plate stack_bowls_two
```

The dataloader applies the manifest before constructing step indices.  Action
normalization statistics are computed from training episodes only; validation
uses those training statistics.  The validation loader is distinct from the
training iterator and reports overall, success-conditioned and
failure-conditioned action MSE.

Failure trajectories are outcome-conditioned in the prompt.  Without this,
plain behaviour cloning would teach the policy to imitate failure actions.
Deployment adds `Trajectory outcome: success.` by default.

## Freeze and sharing protocol

Both comparison arms learn the shared codec with the Qwen vision encoder frozen:

```yaml
trainer:
  freeze_modules: qwen_vl_interface.model.model.visual
```

The exact path freezes the complete Qwen3 visual module: all 24 vision blocks,
the 2×2 merger, and the three DeepStack mergers.  The action head, language
model and `shared_vision_codec` remain trainable.

The PS-VAE arm has two automatic phases. For the first 10,000 optimizer
steps, it trains semantic reconstruction plus KL; its RGB decoder sees
detached latent tokens and action loss is logged but not optimized. After
that, pixel and action gradients jointly refine the codec. This follows the
paper's semantic-first training order while preserving the globally frozen
Qwen encoder required by the shared-policy experiment.

Each checkpoint also writes a small `shared_vision_codec.pt`.  For policy 2
and later, load it and freeze both the encoder and codec:

```yaml
framework:
  qwenvl:
    shared_token_space:
      checkpoint: /path/to/reference/final_model/shared_vision_codec.pt
trainer:
  freeze_modules: qwen_vl_interface.model.model.visual,qwen_vl_interface.shared_vision_codec
```

This makes the token space immutable across QwenOFT, QwenPI_v3, QwenGR00T and
QwenFast.  Their policy/action heads can differ without changing what
TokenWorld predicts.

## Run

Before policy fine-tuning, run the standalone held-out codec fidelity gate.
It freezes Qwen, caches a common set of merger features, trains every codec at
the same `16x96` bitrate, and measures both feature reconstruction and frozen
Qwen hidden/logit consistency:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
NUM_GPUS=8 \
bash examples/simBenchmarks/Robotwin/codec_fidelity/run_codec_fidelity.sh
```

See `examples/simBenchmarks/Robotwin/codec_fidelity/README.md` for the cache
contract, dependency preflight, one-GPU smoke command and output metrics.

The controlled comparison configurations are:

- `tokenworld_starvla_shared_tokens.yaml`: legacy `16x256` average-pool/MLP.
- `tokenworld_starvla_psvae_tokens.yaml`: PS-VAE `16x96`, three Transformer
  blocks, semantic L2+cosine, KL and auxiliary RGB reconstruction.

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_shared_tokens.sh

# PS-VAE arm
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_psvae_tokens.sh
```

Before a long run, the one-GPU worker can execute the bounded real-data probe:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
python examples/simBenchmarks/Robotwin/probe_tokenworld_vision_codecs.py \
  --model /mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct \
  --steps 25
```

It loads the first three-camera frame from one successful and one failed
episode, freezes Qwen's visual module, caches the real merger features, and
briefly overfits each codec.  The JSON report includes the observed feature
and token shapes, gradient isolation, loss reduction, time and peak GPU
memory.  This is a smoke test, not a substitute for held-out validation.

The `baidu-1gpu` A800-80GB aspect-ratio run (25 codec steps, six real camera
frames) observed `[108,2560]` merger features per view. Qwen occupied 8.32
GiB and feature extraction peaked at 8.44 GiB. The legacy codec reduced its
same-batch semantic loss from 1.424 to 0.603 at 0.0090 s/step and 0.121 GiB
codec-only peak allocation. PS-VAE reduced its combined loss from 1.773 to
0.692 at 0.0625 s/step and 0.421 GiB. These are same-batch smoke tests, not
held-out quality measurements.

The formal dataloader selected 180 success + 180 failure training episodes
and 20 + 20 validation episodes.  A decoded item contained three PIL camera
views, a `[50,14]` action chunk, task text and the outcome tag.  Its
split-specific statistics cache is derived only from the 45-per-outcome
training episodes and is reused by validation.  The equal-weight mixture has
72,987 unique training frames; its epoch length is 73,006 because the shorter
success component is oversampled by 19 items to preserve an exact 50/50 mix.

A complete 288×384 one-sample QwenOFT + PS-VAE policy backward pass also
succeeded: action loss 0.712, codec loss 1.862, 0.83 s forward, 0.20 s
backward and 16.54 GiB peak allocation. Gradients reached the language model,
action head and codec, while the vision encoder remained gradient-free. All
415,347,712 vision parameters stayed frozen. These timings are
smoke-test measurements, not throughput estimates for batch-16 training.

At the same 288×384 resolution, a real stage-1 semantic-only fused-AdamW
update peaked at 11.38 GiB and materialized 0.123 GiB of optimizer state. A
stage-2 joint action+pixel+codec update peaked at 32.21 GiB, materialized
15.60 GiB of optimizer state, and took 0.14 s for the optimizer call. The
vision encoder had zero gradient tensors in both phases. Therefore the single
A800 should use micro-batch 1 plus accumulation for short policy runs; the
YAML's batch 16 is intended for the eight-GPU ZeRO-2 experiment. The launch
script accepts bounded single-GPU overrides:

```bash
NUM_PROCESSES=1 \
PER_DEVICE_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=16 \
MAX_TRAIN_STEPS=100 \
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_psvae_tokens.sh
```

To reuse the token space for a later policy:

```bash
CODEC_CHECKPOINT=/path/to/shared_vision_codec.pt \
RUN_ID=second_policy_same_tokens \
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_shared_tokens.sh
```

## Native QwenOFT teacher policy

Before evaluating codec or world-model latents in action space, train one
native QwenOFT reference policy on successful RoboTwin demonstrations only.
It uses the same four-task manifest but selects `robotwin_success`: 45
episodes per task for training and 5 per task for validation (180/20 total;
36,484/4,061 frames).  Inputs are three 384×288 views, targets are 50×14
absolute-qpos chunks, and the Qwen vision encoder is frozen.  No TokenWorld
codec is enabled in this teacher run; the language backbone and MLP action
head are optimized.

Run the dependency/data/GPU preflight and the eight-A800 ZeRO-2 training with:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_qwenoft_success_8gpu.sh
```

The default is micro-batch 4 per GPU, global batch 32, and 50,000 optimizer
steps. Reusing the same `RUN_ID` resumes from the newest 2,500-step model
checkpoint. For a one-GPU smoke test:

```bash
NUM_PROCESSES=1 \
PER_DEVICE_BATCH_SIZE=1 \
MAX_TRAIN_STEPS=2 \
NUM_WARMUP_STEPS=1 \
EVAL_INTERVAL=1 \
SAVE_INTERVAL=1 \
VAL_BATCHES=1 \
NUM_WORKERS=1 \
RUN_ID=tokenworld_qwenoft_success_smoke \
bash examples/simBenchmarks/Robotwin/train_files/run_tokenworld_qwenoft_success_8gpu.sh
```

The resulting teacher checkpoint is the fixed action decoder for later
paired tests: raw RGB/Qwen features, codec reconstruction, and world-model
predicted latent features must all be scored through this same policy.

The direct-token API is available on the Qwen3 interface:

- `extract_shared_vision_tokens(qwen_inputs)` returns `[B,V,T,D]` plus its
  token spec and image grid (`T=16,D=256` legacy; `T=16,D=96` PS-VAE).
- `build_qwenvl_inputs_from_shared_tokens(tokens, instructions)` bypasses the
  vision encoder.
- StarVLA policy examples may supply `shared_vision_tokens` instead of `image`.

## Export tokens and train TokenWorld

After stage-1 StarVLA fine-tuning, export the exact shared tokens from the same
LeRobot train/validation manifest:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld/starVLA
python examples/simBenchmarks/Robotwin/export_tokenworld_shared_tokens.py \
  --config examples/simBenchmarks/Robotwin/train_files/tokenworld_starvla_psvae_tokens.yaml \
  --checkpoint /path/to/stage1/final_model \
  --data-root /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot \
  --output /mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot/tokenworld_psvae_cache
```

The exporter streams the three videos without retaining an episode of RGB in
memory, writes per-view `[T,16,D]` tensors below the selected output cache,
and records `token_spec.json` with the codec,
checkpoint and split-manifest identities. It is resumable and does not rewrite
completed episodes unless `--overwrite` is passed.

The TokenWorld dataset reader now derives `(N,D)` from that spec/tensor and
refuses to fall back to Pi0's `(256,2048)`. Train the dynamics model with:

```bash
cd /mnt/dataset/wfm-chuyao/TokenWorld
accelerate launch -m dreamer4.train_dreamer_vlm \
  --config configs/tokenworld_starvla_psvae.yaml \
  --tasks grab_roller \
  --task_prompt "Grab the roller."
```

Use the same config with task/prompt overrides for `place_burger_fries`,
`place_container_plate`, and `stack_bowls_two`. The reference dynamics model
uses 16×96 latent tokens per view and the same 512-wide transformer as the
legacy 16×256 arm; no legacy Pi0 decoder is loaded. This isolates token-space
quality and channel dimension from world-model capacity.

## Current data audit

During implementation, the downloaded failure metadata reported 2,499
episodes: 49 tasks have 50 failures, while `place_a2b_left` has 49.  Therefore
the strict all-task 45/5 split cannot be generated for that task until one
failure episode is restored.  The four existing TokenWorld benchmark tasks
(`grab_roller`, `place_burger_fries`, `place_container_plate`, and
`stack_bowls_two`) each have 50 failure episodes in the available metadata.
