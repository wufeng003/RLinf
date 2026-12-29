# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Bar observations and evaluation artifact handling."""

from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
import time
import uuid

import imageio.v2 as imageio
import numpy as np
import torch

LOGGER = logging.getLogger(__name__)
DEFAULT_PROMPT = "Pick up the bar and insert it into the slot"
INTERFACE = "isaaclab_bar_v1"


def _new_attention_run_id() -> str:
    """Give each evaluation a unique, readable attention-output directory."""
    return f"evaluation_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}"


def _check_attention_server(metadata: dict, *, requested: bool = False) -> None:
    if metadata.get("bar_attention_recording") and metadata.get("bar_attention_layout_version") != 4:
        raise ValueError("Attention server uses the old output layout; restart it to use --save-attention")
    if requested and not metadata.get("bar_attention_recording"):
        raise ValueError("--save-attention requires a policy server with attention capture enabled")


def _prepare_video_directories(output_dir: Path) -> None:
    """Create the result folders before recording any rollouts."""
    for name in ("成功", "失败"):
        (output_dir / name).mkdir()


def _save_attention_files(output_dir: Path, context: dict, files) -> None:
    """Save one prediction to the evaluation's temporary rollout folder."""
    names = {"left.png", "right.png", "attention.npz", "attention.json"}
    if not isinstance(files, dict) or set(files) != names or not all(isinstance(data, bytes) for data in files.values()):
        raise ValueError("The attention server did not return the four expected files")
    report = json.loads(files["attention.json"])
    expected = (context["run_id"], context["rollout"], context["prediction"], context["simulation_step"])
    actual = (
        report.get("evaluation_id"),
        report.get("rollout_one_based"),
        report.get("prediction_one_based"),
        report.get("simulation_step_zero_based"),
    )
    if actual != expected:
        raise ValueError(f"Attention files do not match the prediction: expected {expected}, got {actual}")
    video_stem = f"rollout_{context['rollout'] - 1:03d}"
    prediction_dir = (
        output_dir / ".attention_pending" / f"{video_stem}_热力图" / f"{video_stem}_prediction_{context['prediction']:04d}"
    )
    prediction_dir.mkdir(parents=True, exist_ok=False)
    for name in sorted(names):
        (prediction_dir / name).write_bytes(files[name])


def _rollout_archive_category(success: bool | None, intervention_requested: bool) -> str | None:
    if success is False:
        return "失败"
    if intervention_requested:
        return "人工接管"
    return "成功" if success is True else None


def _archive_rollout(
    output_dir: Path, rollout_index: int, *, success: bool | None, save_video: bool, save_attention: bool,
    intervention_requested: bool = False, save_trajectory: bool = False,
) -> Path | None:
    """Place one rollout's video and attention together without overwriting results."""
    if not (save_video or save_attention or save_trajectory):
        return None
    stem = f"rollout_{rollout_index:03d}"
    category = _rollout_archive_category(success, intervention_requested)
    parent = output_dir if category is None else output_dir / category
    directory = parent / stem
    sources = []
    if save_video:
        video = output_dir / f"{stem}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"Rollout video not found: {video}")
        sources.append(video)
    if save_attention:
        attention = output_dir / ".attention_pending" / f"{stem}_热力图"
        if not attention.is_dir():
            raise FileNotFoundError(f"Attention files not found: {attention}")
        sources.append(attention)
    if save_trajectory:
        trajectory = output_dir / f"{stem}_trajectory.jsonl"
        if not trajectory.is_file():
            raise FileNotFoundError(f"Rollout trajectory not found: {trajectory}")
        sources.append(trajectory)
    directory.mkdir(exist_ok=False)
    moved = []
    try:
        for source in sources:
            destination = directory / source.name
            source.rename(destination)
            moved.append((destination, source))
    except OSError:
        for destination, source in reversed(moved):
            try:
                destination.rename(source)
            except OSError:
                LOGGER.exception("Could not restore %s to %s", destination, source)
        with contextlib.suppress(OSError):
            directory.rmdir()
        raise
    if save_attention:
        with contextlib.suppress(OSError):
            (output_dir / ".attention_pending").rmdir()
    return directory


def _save_attention_overviews(output_dir: Path) -> None:
    """Generate overviews for completed rollouts after the evaluation finishes."""
    for category in ("成功", "失败", "人工接管"):
        for directory in sorted((output_dir / category).glob("rollout_*")):
            if not directory.is_dir():
                continue
            stem = directory.name
            try:
                from attention_overview import save_attention_overview

                overview = save_attention_overview(directory / f"{stem}_热力图", stem)
                LOGGER.info("Saved attention overview: %s", overview)
            except Exception:
                LOGGER.exception("Could not create attention overview for %s; original files were retained", stem)


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def make_observation(policy_obs: dict, prompt: str) -> dict:
    """Create the same two-image and 32-D state input used by training."""
    parts = []
    for side in ("left", "right"):
        for name, width in (
            (f"joint_pos_{side}", 7),
            (f"eef_pos_{side}_b", 3),
            (f"eef_quat_{side}_b", 4),
            (f"gripper_{side}_pos", 2),
        ):
            value = _numpy(policy_obs[name])
            if value.ndim != 2 or value.shape[0] != 1 or value.shape[1] < width:
                raise ValueError(f"Expected {name} shape (1, >= {width}), got {value.shape}")
            parts.append(value[0, :width])
    state = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError("Robot state contains non-finite values")

    observation = {"state": state, "prompt": prompt}
    for camera in ("zed_left", "zed_right"):
        image = _numpy(policy_obs[camera])
        if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Expected {camera} uint8 shape (1, H, W, 3), got {image.dtype} {image.shape}")
        observation[camera] = np.ascontiguousarray(image[0])
    return observation


def _check_action_chunk(result: dict, replan_steps: int) -> np.ndarray:
    actions = np.asarray(result["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 16 or actions.shape[0] < replan_steps:
        raise ValueError(f"Expected actions shape (H >= {replan_steps}, 16), got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Policy returned non-finite actions")
    for start in (3, 11):
        norms = np.linalg.norm(actions[:, start : start + 4], axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError("Policy returned non-unit pose quaternions")
    if not np.all(np.isin(actions[:, [7, 15]], [-1.0, 1.0])):
        raise ValueError("Policy returned gripper actions outside {-1, 1}")
    return actions
