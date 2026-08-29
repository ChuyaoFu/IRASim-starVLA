from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
_DYNAMICS = _ROOT / "examples/simBenchmarks/Robotwin/latent_dynamics"
for _path in (_ROOT, _DYNAMICS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from irasim_vlm_dynamics_common import (  # noqa: E402
    VariableHorizonEpisodeStore,
    WanVelocityFlowV3,
)
from train_irasim_vlm_dynamics import _masked_cosine_sums  # noqa: E402
from starVLA.model.modules.irasim_vlm_latent_dit import IRASimVLMLatentDiT  # noqa: E402


def _tiny_model() -> IRASimVLMLatentDiT:
    return IRASimVLMLatentDiT(
        value_dim=4,
        num_views=2,
        grid_height=2,
        grid_width=3,
        memory_length=2,
        history_length=2,
        max_prediction_horizon=4,
        pose_dim=3,
        language_dim=8,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        pose_dropout=0.0,
        language_dropout=0.0,
        gradient_checkpointing=False,
    )


def test_no_patchify_forward_and_backward() -> None:
    model = _tiny_model()
    assert model.uses_patchify is False
    assert isinstance(model.input_projection, torch.nn.Linear)
    assert model.tokens_per_frame == 2 * 2 * 3
    batch = 2
    memory = torch.randn(batch, 2, 2, 2, 3, 4)
    history = torch.randn(batch, 2, 2, 2, 3, 4)
    future = torch.randn(batch, 4, 2, 2, 3, 4)
    future_mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    output = model(
        future,
        history,
        memory,
        torch.tensor([0.2, 0.8]),
        torch.randn(batch, 8, 3),
        torch.randn(batch, 5, 8),
        torch.tensor([[True, True, True, False, False]] * batch),
        torch.tensor([[False, True], [True, True]]),
        future_mask,
        torch.arange(8).float()[None].expand(batch, -1),
    )
    assert output.shape == future.shape
    assert output[0, 2:].count_nonzero() == 0
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_temporal_mask_protects_memory_and_history() -> None:
    model = _tiny_model()
    attention, valid = model.build_temporal_attention_mask(
        torch.tensor([[False, True]]),
        torch.tensor([[True, True, False, False]]),
    )
    assert valid.tolist() == [[False, True, True, True, True, True, False, False]]
    # Every valid clean query is blocked from every future key.
    assert not attention[0, 1:4, 4:].any()
    # Valid future queries are jointly bidirectional and can read clean context.
    assert attention[0, 4:6, 1:6].all()


def test_store_aligns_future_state_and_vision_without_action_offset(tmp_path: Path) -> None:
    frames = 40
    payload_path = tmp_path / "episode.pt"
    latents = torch.arange(frames * 1 * 4 * 3, dtype=torch.float32).reshape(
        frames, 1, 4, 3
    )
    state = torch.arange(frames * 3, dtype=torch.float32).reshape(frames, 3)
    torch.save(
        {
            "latents": {"e2_final_single_latent": latents},
            "actions": state.clone(),
            "states": state,
            "timestamps": torch.arange(frames).float() / 50.0,
        },
        payload_path,
    )
    store = VariableHorizonEpisodeStore(
        [
            {
                "absolute_path": str(payload_path),
                "task_id": 0,
                "num_frames": frames,
            }
        ],
        history_length=2,
        memory_length=2,
        horizons=(2, 4),
        frame_stride=2,
        memory_stride=2,
        grid_height=2,
        grid_width=2,
    )
    batch = store.batch(torch.tensor([[0, 12]]), horizon=2, device=torch.device("cpu"))
    # Vision and pose targets both start at frame 12, then frame 14.
    torch.testing.assert_close(batch["future"][0, 0, 0, 0, 0], latents[12, 0, 0])
    torch.testing.assert_close(batch["future"][0, 1, 0, 0, 0], latents[14, 0, 0])
    torch.testing.assert_close(batch["pose"][0, 4], state[12])
    torch.testing.assert_close(batch["pose"][0, 5], state[14])
    assert batch["future_mask"].tolist() == [[True, True, False, False]]
    assert batch["memory_mask"].tolist() == [[True, True]]


def test_velocity_flow_reconstructs_clean_latent() -> None:
    clean = torch.randn(3, 4, 2)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([0.0, 0.25, 1.0])
    noisy = WanVelocityFlowV3.add_noise(clean, noise, sigma)
    velocity = WanVelocityFlowV3.training_target(clean, noise)
    reconstructed = noisy - sigma[:, None, None] * velocity
    torch.testing.assert_close(reconstructed, clean)


def test_masked_cosine_is_normalized_over_spatial_tokens() -> None:
    target = torch.randn(2, 4, 3, 2, 2, 5)
    future_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]]
    )
    cosine_sum, cosine_count = _masked_cosine_sums(
        target, target.clone(), future_mask
    )
    assert cosine_count == future_mask.sum() * 3 * 2 * 2
    torch.testing.assert_close(cosine_sum / cosine_count, torch.tensor(1.0).double())
