"""Structural guards for the true cam_high-only RoboTwin action expert."""

from pathlib import Path

from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot import registry


STARVLA_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILES = STARVLA_ROOT / "examples/simBenchmarks/Robotwin/train_files"
CONFIG_PATH = TRAIN_FILES / "tokenworld_qwenoft_success_cam_high_teacher.yaml"


def test_cam_high_registry_is_a_single_view_50_step_variant() -> None:
    assert registry.DATASET_NAMED_MIXTURES["tokenworld_robotwin_success_cam_high"] == [
        ("robotwin_success", 1.0, "robotwin50_cam_high")
    ]

    config = registry.ROBOT_TYPE_CONFIG_MAP["robotwin50_cam_high"]
    assert config.video_keys == ["video.cam_high"]
    assert config.action_indices == list(range(50))

    modalities = config.modality_config()
    assert modalities["video"].modality_keys == ["video.cam_high"]
    assert modalities["action"].delta_indices == list(range(50))


def test_cam_high_training_config_matches_controlled_protocol() -> None:
    cfg = OmegaConf.load(CONFIG_PATH)
    assert cfg.datasets.vla_data.data_mix == "tokenworld_robotwin_success_cam_high"
    assert cfg.datasets.vla_data.per_device_batch_size == 2
    assert cfg.trainer.gradient_accumulation_steps == 1
    assert cfg.trainer.max_train_steps == 50_000
    assert cfg.framework.action_model.action_horizon == 50
    assert cfg.framework.action_model.action_dim == 14
    assert cfg.trainer.is_resume is False
    assert "pretrained_checkpoint" not in cfg.trainer


def test_joint_space_import_does_not_require_pytorch3d() -> None:
    from starVLA.dataloader.gr00t_lerobot.transform import state_action

    assert state_action.StateActionTransform is not None
    if state_action.pt is None:
        try:
            state_action.RotationTransform()
        except ImportError as exc:
            assert "requires pytorch3d" in str(exc)
        else:
            raise AssertionError("RotationTransform must fail clearly without pytorch3d")
