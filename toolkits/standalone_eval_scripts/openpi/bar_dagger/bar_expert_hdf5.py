# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Record complete episodes and publish only successful human-assisted episodes."""

from pathlib import Path
import os
import tempfile

import h5py
import numpy as np


CAMERAS = ("zed_left", "zed_right")
STATE_CHANNELS = tuple(
    (name, width)
    for side in ("left", "right")
    for name, width in (
        (f"joint_pos_{side}", 7),
        (f"eef_pos_{side}_b", 3),
        (f"eef_quat_{side}_b", 4),
        (f"gripper_{side}_pos", 2),
    )
)


def _numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class ExpertEpisode:
    def __init__(self, destination: Path, *, rollout: int, timestep: float, prompt: str):
        self.destination = destination
        self.rollout = rollout
        self.timestep = timestep
        self.prompt = prompt
        self.rows = 0
        self.expert_rows = 0
        self.file = None
        self.temp = None
        self.datasets = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            if self.file is not None:
                self.file.close()
        finally:
            if self.temp is not None:
                self.temp.unlink(missing_ok=True)

    def append(self, step: int, intervention: int, policy_obs: dict, action: np.ndarray, *, human: bool):
        values = {
            "actions": np.asarray(action, dtype=np.float32),
            "step": np.int64(step),
            "sim_time": np.float64(step * self.timestep),
            "intervention_id": np.int32(intervention),
            "intervene_flag": np.bool_(human),
        }
        if values["actions"].shape != (16,) or not np.isfinite(values["actions"]).all():
            raise ValueError("Expected 16 finite commanded action values")
        for camera in CAMERAS:
            pixels = _numpy(policy_obs[camera])[0]
            if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
                raise ValueError(f"{camera} must contain uint8 HWC RGB images")
            values[f"obs/{camera}"] = pixels
        for name, width in STATE_CHANNELS:
            state = np.asarray(_numpy(policy_obs[name])[0, :width], dtype=np.float32)
            if state.shape != (width,) or not np.isfinite(state).all():
                raise ValueError(f"Invalid expert observation {name}: {state.shape}")
            values[f"obs/{name}"] = state

        if self.file is None:
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.destination.parent, prefix=".expert-", suffix=".partial", delete=False
            ) as temp:
                self.temp = Path(temp.name)
            self.file = h5py.File(self.temp, "w")
            self.episode = self.file.create_group("data").create_group("demo_0")
            self.episode.create_group("obs")
            for name, value in values.items():
                options = {"compression": "lzf", "chunks": (1, *value.shape)} if name in {
                    f"obs/{camera}" for camera in CAMERAS
                } else {}
                self.datasets[name] = self.episode.create_dataset(
                    name, shape=(0, *value.shape), maxshape=(None, *value.shape), dtype=value.dtype, **options
                )

        for name, value in values.items():
            dataset = self.datasets[name]
            dataset.resize(self.rows + 1, axis=0)
            dataset[self.rows] = value
        self.rows += 1
        self.expert_rows += int(human)

    def finish(self, *, success: bool) -> bool:
        if not success or self.expert_rows == 0:
            return False
        self.episode.attrs.update(
            success=True, fps=round(1 / self.timestep), control_dt=self.timestep,
            task=self.prompt, rollout=self.rollout, expert_steps=self.expert_rows,
        )
        self.file.close()
        self.file = None
        # Publish without overwriting a completed recording from another run.
        os.link(self.temp, self.destination)
        self.temp.unlink()
        self.temp = None
        return True
