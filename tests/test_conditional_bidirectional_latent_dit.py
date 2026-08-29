from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
_DYNAMICS = _ROOT / "examples/simBenchmarks/Robotwin/latent_dynamics"
for _path in (_ROOT, _DYNAMICS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from starVLA.model.modules.conditional_bidirectional_latent_dit import (  # noqa: E402
    ConditionalBidirectionalLatentDiT,
)
from train_windowed_latent_dynamics import _ema_update, _learning_rate_multiplier  # noqa: E402
from windowed_latent_dynamics_common import EpisodeWindowStore, WanVelocityFlow  # noqa: E402


def _tiny_model() -> ConditionalBidirectionalLatentDiT:
    return ConditionalBidirectionalLatentDiT(
        value_dim=4,
        num_views=2,
        grid_height=3,
        grid_width=4,
        history_length=1,
        prediction_horizon=2,
        action_dim=3,
        state_dim=3,
        num_tasks=2,
        hidden_dim=64,
        depth=1,
        num_heads=4,
        patch_size=(2, 2),
        attention_mode="first_frame_causal",
        action_group_mask="group_diagonal",
    )


def test_conditional_bidirectional_masks() -> None:
    model = _tiny_model()
    tokens = model.tokens_per_frame
    mask = model.self_attention_mask
    assert not mask[:tokens, tokens:].any()
    assert mask[tokens:, :].all()

    context_mask = model.context_attention_mask
    assert context_mask[:tokens, :2].all()
    assert not context_mask[:tokens, 2:].any()
    first_future = context_mask[tokens : 2 * tokens]
    second_future = context_mask[2 * tokens :]
    assert first_future[:, 2].all() and not first_future[:, 3].any()
    assert second_future[:, 3].all() and not second_future[:, 2].any()


def test_forward_restores_unpadded_qwen_grid() -> None:
    model = _tiny_model()
    history = torch.randn(2, 1, 2, 3, 4, 4)
    future = torch.randn(2, 2, 2, 3, 4, 4)
    output = model(
        future,
        history,
        torch.tensor([0.2, 0.8]),
        torch.randn(2, 2, 3),
        torch.randn(2, 3),
        torch.tensor([0, 1]),
    )
    assert output.shape == future.shape
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_velocity_flow_algebra() -> None:
    clean = torch.randn(3, 2, 4)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([0.0, 0.25, 1.0])
    noised = WanVelocityFlow.add_noise(clean, noise, sigma)
    velocity = WanVelocityFlow.training_target(clean, noise)
    aligned = sigma.reshape(3, 1, 1)
    reconstructed = noised - aligned * velocity
    torch.testing.assert_close(reconstructed, clean)


def test_step_based_lr_and_ema_warmup() -> None:
    assert _learning_rate_multiplier(0, 5000, 250) == 1.0 / 250.0
    assert _learning_rate_multiplier(249, 5000, 250) == 1.0
    assert _learning_rate_multiplier(250, 5000, 250) == 1.0
    assert _learning_rate_multiplier(5000, 5000, 250) == 0.0

    online = torch.nn.Linear(2, 2, bias=False)
    ema = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        online.weight.fill_(2.0)
        ema.weight.zero_()
    assert _ema_update(ema, online, 0.999, update=1, warmup_steps=10) == 0.0
    torch.testing.assert_close(ema.weight, online.weight)
    with torch.no_grad():
        online.weight.fill_(4.0)
    assert _ema_update(ema, online, 0.999, update=11, warmup_steps=10) == 0.999
    torch.testing.assert_close(ema.weight, torch.full_like(ema.weight, 2.002))


def test_episode_windows_align_actions_and_observed_state(tmp_path: Path) -> None:
    frames = 6
    payload_path = tmp_path / "episode.pt"
    payload = {
        "latents": {
            "e2_final_single_latent": torch.arange(
                frames * 1 * 4 * 2, dtype=torch.float32
            ).reshape(frames, 1, 4, 2)
        },
        "actions": torch.arange(frames * 3, dtype=torch.float32).reshape(frames, 3),
        "states": 100 + torch.arange(frames * 3, dtype=torch.float32).reshape(frames, 3),
    }
    torch.save(payload, payload_path)
    store = EpisodeWindowStore(
        [{"absolute_path": str(payload_path), "task_id": 0}],
        "e2_final_single_latent",
        history_length=1,
        prediction_horizon=2,
        grid_height=2,
        grid_width=2,
    )
    batch = store.batch(store.references[1:2], torch.device("cpu"))
    torch.testing.assert_close(batch["action"][0], payload["actions"][1:3])
    torch.testing.assert_close(batch["state"][0], payload["states"][1])
    assert batch["history"][0, 0, 0, 0, 0, 0] == payload["latents"][
        "e2_final_single_latent"
    ][1, 0, 0, 0]
    assert batch["future"][0, 0, 0, 0, 0, 0] == payload["latents"][
        "e2_final_single_latent"
    ][2, 0, 0, 0]
