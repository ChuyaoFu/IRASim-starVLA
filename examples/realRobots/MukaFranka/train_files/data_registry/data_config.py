"""Muka Franka LeRobot-v3 data registration for StarVLA policies."""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
    StateActionToTensor,
    StateActionTransform,
)


class MukaFrankaAbsEefDataConfig:
    """Two-view Franka data with absolute xyz/RPY/closedness EEF actions."""

    embodiment_tag = EmbodimentTag.FRANKA

    video_keys = ["video.left", "video.left_wrist"]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
        "state.gripper_closedness",
    ]
    action_keys = [
        "action.eef_position",
        "action.eef_rotation",
        "action.gripper_closedness",
    ]
    language_keys = ["annotation.human.action.task_description"]

    # The current observation conditions a 16-frame action chunk (about 1.07 s at 15 Hz).
    observation_indices = [0]
    action_indices = list(range(16))

    state_key_dims = {
        "state.eef_position": 3,
        "state.eef_rotation": 3,
        "state.gripper_closedness": 1,
    }
    action_key_dims = {
        "action.eef_position": 3,
        "action.eef_rotation": 3,
        "action.gripper_closedness": 1,
    }

    def modality_config(self):
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self):
        # The gripper signal is continuous in this dataset, so it is min-max
        # normalized rather than converted to a binary open/close label.
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={key: "min_max" for key in self.state_keys},
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={key: "min_max" for key in self.action_keys},
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "muka_franka_abs_eef": MukaFrankaAbsEefDataConfig(),
}

# The central registry derives this from ``embodiment_tag``. Keep the legacy
# export present so this module also works with older StarVLA registry code.
ROBOT_TYPE_TO_EMBODIMENT_TAG = {}

DATASET_NAMED_MIXTURES = {
    "muka_franka": [
        ("franka-data", 1.0, "muka_franka_abs_eef"),
    ],
}
