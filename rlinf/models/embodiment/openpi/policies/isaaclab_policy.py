# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import dataclasses

import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model


def make_isaaclab_example() -> dict:
    """Creates a random input example for the IsaacLab policy."""
    return {
        "observation/state": np.random.rand(7),
        "observation/image": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(
            256, size=(256, 256, 3), dtype=np.uint8
        ),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class IsaacLabInputs(transforms.DataTransformFn):
    """Convert IsaacLab observations into OpenPI model inputs."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_
                if self.model_type == _model.ModelType.PI0_FAST
                else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class IsaacLabOutputs(transforms.DataTransformFn):
    """Convert OpenPI outputs to IsaacLab action format."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :7])
        # IsaacLab stack-cube expects binary gripper command in {-1, +1}.
        actions[..., -1] = np.sign(actions[..., -1])
        return {"actions": actions}


@dataclasses.dataclass(frozen=True)
class IsaacLabBarInputs(IsaacLabInputs):
    """Use the two Isaac Lab camera slots for the left and right ZED views."""

    def __call__(self, data: dict) -> dict:
        inputs = super().__call__(data)
        state = np.asarray(inputs["state"], dtype=np.float32)
        if state.shape != (32,):
            raise ValueError(f"Expected Bar state shape (32,), got {state.shape}")
        inputs["state"] = state
        if "actions" in inputs:
            actions = np.asarray(inputs["actions"], dtype=np.float32)
            if actions.shape[-1] != 20:
                raise ValueError(f"Expected 20-D Bar pose labels, got {actions.shape}")
            inputs["actions"] = actions
        return inputs


@dataclasses.dataclass(frozen=True)
class IsaacLabBarOutputs(transforms.DataTransformFn):
    """Decode two absolute xyz/rot6d/grip poses into Isaac Lab xyz/wxyz/grip."""

    def __call__(self, data: dict) -> dict:
        from rlinf.utils.rot6d import rot6d_to_quat_xyzw

        # The model pads the 20 supervised coordinates to 32.
        actions = np.asarray(data["actions"], dtype=np.float32)[..., :20]
        if actions.shape[-1] != 20 or not np.isfinite(actions).all():
            raise ValueError(
                f"Expected 20 finite Bar pose coordinates, got {actions.shape}"
            )
        arms = actions.reshape(*actions.shape[:-1], 2, 10)
        xyzw = rot6d_to_quat_xyzw(arms[..., 3:9])
        gripper = np.where(arms[..., 9:] >= 0, 1.0, -1.0).astype(np.float32)
        commands = np.concatenate(
            (arms[..., :3], xyzw[..., [3, 0, 1, 2]], gripper), axis=-1
        )
        return {"actions": commands.reshape(*actions.shape[:-1], 16)}
