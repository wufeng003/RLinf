# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Convert successful Bar expert corrections into contiguous LeRobot episodes."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np

from bar_expert_hdf5 import CAMERAS, STATE_CHANNELS


def convert_actions(raw):
    """Convert xyz+wxyz+gripper to xyz+the first two rotation columns+gripper."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 16 or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite actions of shape (T, 16), got {raw.shape}")
    parts = []
    for offset in (0, 8):
        quaternion = raw[:, offset + 3 : offset + 7].astype(np.float64)
        norms = np.linalg.norm(quaternion, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("Action quaternion must not be zero")
        w, x, y, z = (quaternion / norms).T
        rot6d = np.column_stack((
            1 - 2 * (y*y + z*z), 2 * (x*y + z*w), 2 * (x*z - y*w),
            2 * (x*y - z*w), 1 - 2 * (x*x + z*z), 2 * (y*z + x*w),
        ))
        parts.extend((raw[:, offset : offset + 3], rot6d, raw[:, offset + 7 : offset + 8]))
    return np.concatenate(parts, axis=1).astype(np.float32)


def read_state(group, length, *, start=0):
    parts = []
    for name, width in STATE_CHANNELS:
        values = np.asarray(group[name][start:length], dtype=np.float32)
        if values.shape != (length - start, width) or not np.isfinite(values).all():
            raise ValueError(f"Invalid observation shape or values: {group[name].name}")
        parts.append(values)
    return np.concatenate(parts, axis=1)


@dataclass(frozen=True)
class Segment:
    source: Path
    demo: str
    start: int
    stop: int
    task: str


def expert_segments(flags, steps, interventions):
    """Break at any model-controlled step, step gap, or new takeover."""
    expert_rows = np.flatnonzero(flags)
    if not expert_rows.size:
        return
    discontinuity = (
        (np.diff(expert_rows) != 1)
        | (np.diff(steps[expert_rows]) != 1)
        | (np.diff(interventions[expert_rows]) != 0)
    )
    for rows in np.split(expert_rows, np.flatnonzero(discontinuity) + 1):
        yield int(rows[0]), int(rows[-1] + 1)


def scan_sources(paths, minimum_steps, *, last_correction_only=False):
    segments = []
    expected = None
    for path in paths:
        with h5py.File(path, "r") as hdf5:
            for key, demo in hdf5["data"].items():
                if not bool(demo.attrs.get("success", False)):
                    continue
                n = len(demo["actions"])
                flags = np.asarray(demo["intervene_flag"], dtype=np.bool_)
                steps = np.asarray(demo["step"], dtype=np.int64)
                interventions = np.asarray(demo["intervention_id"], dtype=np.int64)
                if flags.shape != (n,) or steps.shape != (n,) or interventions.shape != (n,):
                    raise ValueError(f"Mismatched expert metadata lengths in {path}:{key}")
                if np.any(np.diff(steps) <= 0):
                    raise ValueError(f"Non-increasing simulation steps in {path}:{key}")
                candidates = list(expert_segments(flags, steps, interventions))
                if last_correction_only:
                    candidates = candidates[-1:]
                usable = [(a, b) for a, b in candidates if b - a >= minimum_steps]
                if not usable:
                    continue

                fps = int(demo.attrs["fps"])
                timestep = float(demo.attrs["control_dt"])
                if fps <= 0 or not math.isclose(fps * timestep, 1.0, rel_tol=1e-4):
                    raise ValueError(f"Control timestep does not match integer fps in {path}:{key}")
                task = str(demo.attrs["task"]).strip()
                if not task:
                    raise ValueError(f"No task prompt in {path}:{key}")
                image_shapes = {}
                for camera in CAMERAS:
                    image = demo["obs"][camera]
                    if image.ndim != 4 or image.shape[0] != n or image.shape[-1] != 3 or image.dtype != np.uint8:
                        raise ValueError(f"Invalid RGB sequence {path}:{key}/{camera}")
                    image_shapes[camera] = tuple(image.shape[1:])
                specification = (fps, image_shapes)
                if expected is not None and specification != expected:
                    raise ValueError(f"Mixed control fps or camera shapes: {path}:{key}")
                expected = specification

                read_state(demo["obs"], n)
                convert_actions(demo["actions"][:])
                segments.extend(Segment(path, key, a, b, task) for a, b in usable)
    if expected is None:
        raise ValueError("No selected corrections from successful rollouts meet --min-steps")
    return segments, *expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True, help="HDF5 file or expert_hdf5 directory")
    parser.add_argument("--repo-id", help="Local LeRobot dataset ID (namespace/name)")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Exact LeRobot dataset directory. Defaults to $HF_LEROBOT_HOME or ~/datasets/lerobot, followed by <repo-id>.",
    )
    parser.add_argument("--min-steps", type=int, default=1, help="Drop contiguous expert segments shorter than this")
    parser.add_argument(
        "--last-correction-only", action="store_true",
        help="Select only the final contiguous correction in each successful rollout.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and count without writing a LeRobot dataset")
    args = parser.parse_args()
    if args.min_steps < 1:
        parser.error("--min-steps must be positive")
    if not args.dry_run and (
        args.repo_id is None or len(args.repo_id.split("/")) != 2
        or any(part in ("", ".", "..") for part in args.repo_id.split("/"))
    ):
        parser.error("--repo-id must have the form namespace/name")
    paths = set()
    for source in args.input:
        source = source.expanduser()
        if source.is_dir():
            paths.update(path.resolve() for pattern in ("*.hdf5", "*.h5") for path in source.glob(pattern))
        elif source.is_file():
            paths.add(source.resolve())
        else:
            parser.error(f"Input does not exist: {source}")
    segments, fps, image_shapes = scan_sources(
        sorted(paths), args.min_steps, last_correction_only=args.last_correction_only
    )
    print(f"{len(segments)} expert segments, {sum(s.stop - s.start for s in segments)} frames, {fps} Hz")
    if args.dry_run:
        return

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(os.environ.get("HF_LEROBOT_HOME") or "~/datasets/lerobot")
    output = (args.output_dir or (root / args.repo_id)).expanduser()
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    features = {
        "state": {"dtype": "float32", "shape": (32,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (20,), "names": ["actions"]},
        "intervene_flag": {"dtype": "int64", "shape": (1,), "names": ["intervene_flag"]},
        **{
            camera: {"dtype": "video", "shape": shape, "names": ["height", "width", "channel"]}
            for camera, shape in image_shapes.items()
        },
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=fps, root=output, robot_type="dual_franka", features=features
    )
    manifest = []
    for segment in segments:
        with h5py.File(segment.source, "r") as hdf5:
            demo = hdf5["data"][segment.demo]
            state = read_state(demo["obs"], segment.stop, start=segment.start)
            actions = convert_actions(demo["actions"][segment.start:segment.stop])
            for i, source_row in enumerate(range(segment.start, segment.stop)):
                frame = dict(state=state[i], actions=actions[i], task=segment.task,
                             intervene_flag=np.array([1], dtype=np.int64))
                frame.update({camera: demo["obs"][camera][source_row] for camera in CAMERAS})
                dataset.add_frame(frame)
            dataset.save_episode()
            manifest.append({
                "source": str(segment.source), "demo": segment.demo,
                "first_sim_step": int(demo["step"][segment.start]),
                "last_sim_step": int(demo["step"][segment.stop - 1]),
                "intervention_id": int(demo["intervention_id"][segment.start]),
                "frames": segment.stop - segment.start,
            })
    (output / "conversion_info.json").write_text(
        json.dumps({"fps": fps, "last_correction_only": args.last_correction_only, "episodes": manifest}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
