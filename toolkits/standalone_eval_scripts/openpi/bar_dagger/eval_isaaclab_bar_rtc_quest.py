# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Collect Bar rollouts with automatic Quest takeover and an OpenPI RTC server."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

LOGGER = logging.getLogger(__name__)
INTERFACE = "isaaclab_bar_v1"
RTC_VERSION = 1


@dataclass(frozen=True)
class ActionPlan:
    start: int
    commands: np.ndarray
    normalized: np.ndarray

    @property
    def end(self) -> int:
        return self.start + len(self.commands)


@dataclass(frozen=True)
class PendingPlan:
    future: Future[ActionPlan]
    switch_at: int


def _request_plan(
    connection, request: dict, origin: int, horizon: int, action_dim: int, attention_output_dir: Path | None = None
) -> ActionPlan:
    from eval_isaaclab_bar import _check_action_chunk
    from eval_isaaclab_bar import _save_attention_files
    from openpi_client import msgpack_numpy

    connection.send(msgpack_numpy.packb(request))
    output = connection.recv(timeout=300)
    if isinstance(output, str):
        raise RuntimeError(output)
    result = msgpack_numpy.unpackb(output)
    actions = _check_action_chunk(result, horizon)
    normalized = np.asarray(result["rtc_model_actions"], dtype=np.float32)
    if len(actions) != horizon or normalized.shape != (horizon, action_dim) or not np.isfinite(normalized).all():
        raise ValueError("RTC server returned an invalid action chunk.")
    if attention_output_dir is not None:
        _save_attention_files(attention_output_dir, request["_attention_context"], result.get("_attention_files"))
    return ActionPlan(origin, actions, normalized)


@dataclass(frozen=True)
class InsertionGeometry:
    distance_m: float
    lateral_error_m: float
    angle_error_deg: float
    depth_m: float
    tip: str

    def report(self) -> dict:
        return dict(vars(self))


def _insertion_geometry(endpoints, opening, inward_axis) -> InsertionGeometry:
    offsets = endpoints - opening
    tip_index = int(np.argmin(np.linalg.norm(offsets, axis=1)))
    tip_offset = offsets[tip_index]
    depth = float(np.dot(tip_offset, inward_axis))
    bar_axis = endpoints[1] - endpoints[0]
    cosine = abs(float(np.dot(bar_axis, inward_axis))) / float(np.linalg.norm(bar_axis))
    return InsertionGeometry(
        distance_m=float(np.linalg.norm(tip_offset)),
        lateral_error_m=float(np.linalg.norm(tip_offset - depth * inward_axis)),
        angle_error_deg=math.degrees(math.acos(min(1.0, cosine))),
        depth_m=depth,
        tip=("bar_head", "bar_end")[tip_index],
    )


# Dimensions in metres, measured from the Bar task's bar.usd and slot.usd.
_BAR_HALF_SIZE = np.array([0.05, 0.0075, 0.0075])
_BAR_SIGNS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
_BAR_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]
_SLOT_WALL_HALF_THICKNESS = 0.0075
_SLOT_OPENING_HALF_SIZE = 0.010
_SLOT_EDGE_TOLERANCE = 0.001
_BASE_SHIFT_LIMIT = 0.003
_BASE_ROTATION_LIMIT_DEG = 3.0


def _bar_slot_state(env):
    from scipy.spatial.transform import Rotation

    bar = env.scene["bar_frame"].data
    slot = env.scene["slot_frame"].data
    endpoints = bar.target_pos_w[0].detach().cpu().numpy()
    opening = slot.target_pos_w[0, 0].detach().cpu().numpy()
    slot_rotation = Rotation.from_quat(np.roll(slot.target_quat_w[0, 0].detach().cpu().numpy(), -1))
    bar_rotation = Rotation.from_quat(np.roll(bar.target_quat_w[0, 0].detach().cpu().numpy(), -1))
    return endpoints, opening, slot_rotation, bar_rotation


def _crosses_solid_at_wall(points, face_y):
    """Test a projected Bar slice against the rectangular opening in the wall."""
    for i, j in _BAR_EDGES:
        a, b = points[i], points[j]
        if min(a[1], b[1]) <= face_y <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-9:
            fraction = (face_y - a[1]) / (b[1] - a[1])
            x, _, z = a + fraction * (b - a)
            # Coordinates are relative to slot_hole (-0.03, 0, 0.02) on the USD mesh.
            in_wall = -0.045 <= x <= 0.105 and -0.010 <= z <= 0.030
            outside_opening = max(abs(x), abs(z)) > _SLOT_OPENING_HALF_SIZE + _SLOT_EDGE_TOLERANCE
            if in_wall and outside_opening:
                return True
    return False


def _predict_wall_hit(obs, commands, corners, opening, slot_rotation, base_to_world, approach_side, eef_world):
    """Sweep the held Bar with up to three planned end-effector targets."""
    from scipy.spatial.transform import Rotation

    policy = obs["policy"]
    current_pos = policy["eef_pos_right_b"][0].detach().cpu().numpy()
    current_rot = Rotation.from_quat(np.roll(policy["eef_quat_right_b"][0].detach().cpu().numpy(), -1))
    to_slot = slot_rotation.inv()
    local_points = to_slot.apply(corners - opening)
    previous_front = np.min(approach_side * local_points[:, 1])
    face_y = approach_side * _SLOT_WALL_HALF_THICKNESS
    if previous_front <= _SLOT_WALL_HALF_THICKNESS:
        return False  # Contact and stall rules handle attempts already at the wall.
    previous_pos, previous_rot = current_pos, current_rot
    for command in commands[:3]:
        target_pos = command[8:11]
        target_rot = Rotation.from_quat(np.roll(command[11:15], -1))
        rotation_vector = (target_rot * previous_rot.inv()).as_rotvec()
        for fraction in (0.25, 0.50, 0.75, 1.0):
            next_pos = previous_pos + fraction * (target_pos - previous_pos)
            next_rot = Rotation.from_rotvec(rotation_vector * fraction) * previous_rot
            world_delta = base_to_world * next_rot * current_rot.inv() * base_to_world.inv()
            # Rotate around the current end effector, with the Bar held in its current relative pose.
            moved = world_delta.apply(corners - eef_world)
            moved += eef_world + base_to_world.apply(next_pos - current_pos)
            projected = to_slot.apply(moved - opening)
            front = np.min(approach_side * projected[:, 1])
            if front < previous_front and _crosses_solid_at_wall(projected, face_y):
                return True
            previous_front = front
        previous_pos, previous_rot = target_pos, target_rot
    return False


def _right_world_to_base(env):
    from scipy.spatial.transform import Rotation

    term = env.action_manager.get_term("arm_action_right")
    root = env.scene[term.cfg.asset_name].data.root_quat_w[0].detach().cpu().numpy()
    return Rotation.from_quat(np.roll(root, -1)).inv()


def _inward_command(obs, command, inward_axis_b):
    current_pos = obs["policy"]["eef_pos_right_b"][0].detach().cpu().numpy()
    delta = command[8:11] - current_pos
    axial = float(np.dot(delta, inward_axis_b))
    lateral = float(np.linalg.norm(delta - axial * inward_axis_b))
    return axial, axial >= 0.001 and axial >= lateral


def _trajectory_row(step, obs, command, *, human):
    policy = obs["policy"]
    return {
        "step": step,
        "intervene_flag": human,
        "action": command.tolist(),
        "eef_pose_before": {
            side: [
                *policy[f"eef_pos_{side}_b"][0].detach().cpu().tolist(),
                *policy[f"eef_quat_{side}_b"][0].detach().cpu().tolist(),
            ]
            for side in ("left", "right")
        },
    }


class InsertionGate:
    """Request assistance for a displaced fixture, predicted collision, or stalled attempt."""

    def __init__(self, radius_m: float):
        self.radius_m = radius_m
        self.progress_time = None
        self.progress_depth = None
        self.progress_lateral = None
        self.progress_angle = None
        self.closest = None
        self.approach_side = None

    def update(
        self, geometry: InsertionGeometry, sim_time: float, *, pushing_inward: bool,
        base_shift_m: float, base_rotation_deg: float, predicted_wall_hit: bool,
    ) -> str | None:
        if self.closest is None or geometry.distance_m < self.closest.distance_m:
            self.closest = geometry
        if base_shift_m >= _BASE_SHIFT_LIMIT or base_rotation_deg >= _BASE_ROTATION_LIMIT_DEG:
            return "slot_base_moved"
        if geometry.distance_m > self.radius_m:
            self.progress_time = None
            self.approach_side = None
            return None
        if predicted_wall_hit:
            return "predicted_slot_wall_hit"

        if self.progress_time is None:
            self.progress_time = sim_time
            self.progress_depth = geometry.depth_m
            self.progress_lateral = geometry.lateral_error_m
            self.progress_angle = geometry.angle_error_deg
        improvements = (
            geometry.depth_m - self.progress_depth >= 0.002,
            self.progress_lateral - geometry.lateral_error_m >= 0.002,
            self.progress_angle - geometry.angle_error_deg >= 5.0,
        )
        if any(improvements):
            self.progress_time = sim_time
            self.progress_depth = max(self.progress_depth, geometry.depth_m)
            self.progress_lateral = min(self.progress_lateral, geometry.lateral_error_m)
            self.progress_angle = min(self.progress_angle, geometry.angle_error_deg)
        wait_limit = 0.50 if pushing_inward else 1.0
        if sim_time - self.progress_time + 1e-9 >= wait_limit:
            return "no_insertion_progress"
        return None


def _wait_for_gate_release(env, app, distance: float, step: int) -> bool:
    from isaaclab.devices import Se3Keyboard

    released = False

    def release():
        nonlocal released
        released = True

    keyboard = Se3Keyboard()
    keyboard.add_callback("P", release)
    LOGGER.info("Pre-insertion pause at step %d (distance %.1f mm). Focus Isaac Sim and press P to resume.", step, distance * 1000)
    while app.is_running() and not released:
        env.sim.render()  # Updates the window with physics stepping disabled.
        time.sleep(0.01)
    return released and app.is_running()


def _ik_hold_command(env, previous):
    """Read the live IK controlled frame for both arms, including the configured TCP offsets."""
    command = np.empty(16, dtype=np.float32)
    for offset, side in ((0, "left"), (8, "right")):
        action_term = env.action_manager.get_term(f"arm_action_{side}")
        position, orientation = action_term._compute_frame_pose()
        command[offset : offset + 3] = position[0].detach().cpu().numpy()
        command[offset + 3 : offset + 7] = orientation[0].detach().cpu().numpy()
        command[offset + 7] = previous[offset + 7] if previous is not None else 1.0
    return command


def _quest_takeover(
    env, app, obs, command, writer, quest, budget, success_term, trajectory, start_step,
    *, expert_recorder=None, intervention_id=1,
):
    import torch
    from scipy.spatial.transform import Rotation
    from quest_bar_control import right_arm_command

    armed = False
    anchor_sample = None
    count = 0
    next_tick = time.monotonic()
    LOGGER.info("Quest gate: release the right grip, then squeeze and hold to control the right arm.")
    while app.is_running() and count < budget:
        quest.send_frames(obs)
        sample = quest.sample()
        if sample is None:
            armed = False
            anchor_sample = None
        elif sample[3] <= 0.35:
            if anchor_sample is not None:
                LOGGER.info("Quest grip released. Returning control to the policy.")
                return obs, command, count, None
            armed = True
        elif armed and sample[3] >= 0.65 and anchor_sample is None:
            anchor_sample = sample
            anchor = _ik_hold_command(env, command)
            manual_action_started = False
            world_to_base = _right_world_to_base(env)
            camera_quat = env.scene[quest.camera].data.quat_w_ros[0].detach().cpu().numpy()
            roll_axis_w = Rotation.from_quat(np.roll(camera_quat, -1)).apply([0.0, 0.0, 1.0])
            command = anchor.copy()
            previous_trigger = sample[4]
            LOGGER.info("Quest grip engaged. Right arm is under manual control.")

        if anchor_sample is None:
            env.sim.render()
            time.sleep(0.01)
            continue
        if time.monotonic() < next_tick:
            env.sim.render()
            time.sleep(0.005)
            continue
        target = right_arm_command(
            anchor_sample, sample, anchor, command, world_to_base, previous_trigger, roll_axis_w=roll_axis_w
        )
        previous_trigger = sample[4]
        if not manual_action_started and np.allclose(target, anchor, atol=1e-6, rtol=0):
            env.sim.render()
            time.sleep(0.01)
            continue
        manual_action_started = True
        command = target
        if writer is not None:
            writer.append_data(obs["policy"]["zed_left"][0].detach().cpu().numpy())
        trajectory.append(_trajectory_row(start_step + count, obs, command, human=True))
        if expert_recorder is not None:
            expert_recorder.append(start_step + count, intervention_id, obs["policy"], command, human=True)
        obs, _, terminated, truncated, _ = env.step(torch.as_tensor(command, device=env.device).unsqueeze(0))
        count += 1
        next_tick = time.monotonic() + env.step_dt
        if bool(terminated[0]) or bool(truncated[0]):
            return obs, command, count, "terminated" if bool(terminated[0]) else "truncated"
        if bool(success_term.func(env, **success_term.params)[0]):
            return obs, command, count, "success"
    return obs, command, count, "horizon" if app.is_running() else "stopped"


def _rollout(
    env, app, connection, executor, success_term, args, metadata, index: int, *, attention_run_id: str, quest=None, expert_recorder=None
) -> dict:
    from eval_isaaclab_bar import make_observation
    import imageio.v2 as imageio
    import torch

    LOGGER.info("Resetting Bar scene for rollout %d.", index)
    obs, _ = env.reset()
    if quest is not None:
        quest.send_frames(obs)
    horizon, action_dim = metadata["action_horizon"], metadata["model_action_dim"]
    dt = float(env.step_dt)
    seeds = np.random.default_rng(np.random.SeedSequence([args.seed, index]))
    prediction_number = 0
    attention_enabled = args.save_attention

    def submit(step: int, prefix: np.ndarray | None = None, delay: int = 0) -> Future[ActionPlan]:
        nonlocal prediction_number
        prediction_number += 1
        snapshot = make_observation(obs["policy"], args.prompt)
        request = {
            "observation": {
                key: value.copy() if isinstance(value, np.ndarray) else value for key, value in snapshot.items()
            },
            "sample_seed": int(seeds.integers(0, 2**32, dtype=np.uint32)),
            "_attention_context": {
                "run_id": attention_run_id,
                "rollout": index + 1,
                "prediction": prediction_number,
                "simulation_step": step,
                "capture_attention": attention_enabled,
            },
        }
        if prefix is not None:
            request.update(rtc_prefix=prefix, rtc_delay=delay)
        if attention_enabled:
            request["_attention_context"]["return_files"] = True
            return executor.submit(_request_plan, connection, request, step, horizon, action_dim, args.output_dir)
        return executor.submit(_request_plan, connection, request, step, horizon, action_dim)

    started = time.monotonic()
    LOGGER.info("Requesting the first RTC action plan.")
    first_plan = submit(0)
    while app.is_running() and not first_plan.done():
        env.sim.render()
        time.sleep(0.01)
    if not app.is_running():
        connection.close()
        return {"rollout": index, "success": False, "reason": "stopped", "steps": 0}
    plan = first_plan.result()
    LOGGER.info("Received the first RTC action plan.")
    pending = None
    next_request_at = args.replan_steps
    next_tick = time.monotonic()
    steps = 0
    inferences = 1
    waits = 0
    wait_seconds = 0.0
    handoffs = []
    gate_step = None
    gate_event = None
    manual_events = []
    gate = InsertionGate(args.pause_distance) if args.pause_distance is not None else None
    if gate is not None:
        base_to_world = _right_world_to_base(env).inv()
        right_arm_term = env.action_manager.get_term("arm_action_right")
        right_base_pos = env.scene[right_arm_term.cfg.asset_name].data.root_pos_w[0].detach().cpu().numpy().copy()
        slot_data = env.scene["slot"].data
        slot_start_pos = slot_data.root_pos_w[0].detach().cpu().numpy().copy()
        from scipy.spatial.transform import Rotation
        slot_start_rot = Rotation.from_quat(np.roll(slot_data.root_quat_w[0].detach().cpu().numpy(), -1))
        slot_peak_shift_m = 0.0
        slot_peak_rotation_deg = 0.0
    if args.manual_takeover:
        quest.discard_takeover_request()
        LOGGER.info("Manual takeover ready. Press A on the right Quest controller to pause.")
    trajectory = []
    last_command = None
    intervention_steps = 0
    reason = "horizon"
    video_path = args.output_dir / f"rollout_{index:03d}.mp4"
    writer = (
        imageio.get_writer(video_path, format="FFMPEG", fps=1 / dt, ffmpeg_log_level="warning")
        if args.save_video else None
    )
    try:
        while steps < args.horizon and app.is_running():
            time.sleep(max(0.0, next_tick - time.monotonic()))
            if quest is not None:
                quest.send_frames(obs)
            manual_request = args.manual_takeover and quest.take_over_requested()
            exhausted = steps >= plan.end
            if not manual_request and pending is not None and (
                exhausted or (steps >= pending.switch_at and pending.future.done())
            ):
                waiting = exhausted and not pending.future.done()
                if waiting:
                    wait_start = time.monotonic()
                    if args.manual_takeover:
                        while app.is_running() and not pending.future.done():
                            if quest.take_over_requested():
                                manual_request = True
                                break
                            env.sim.render()
                            time.sleep(0.01)
                        if not app.is_running():
                            reason = "stopped"
                            break
                if not manual_request:
                    plan = pending.future.result()
                    handoffs.append({"step": steps, "delay_steps": steps - plan.start})
                    pending = None
                    next_request_at = steps + args.replan_steps
                if waiting:
                    waits += 1
                    wait_seconds += time.monotonic() - wait_start

            if not manual_request and not plan.start <= steps < plan.end:
                raise RuntimeError(f"No RTC action covers simulation step {steps}.")
            offset = steps - plan.start
            trigger_reason = "manual_request" if manual_request else None
            if gate is not None and gate_step is None:
                endpoints, opening, slot_rotation, bar_rotation = _bar_slot_state(env)
                bar_center = endpoints.mean(axis=0)
                center_y = slot_rotation.inv().apply(bar_center - opening)[1]
                approach_side = gate.approach_side if gate.approach_side is not None else (1 if center_y >= 0 else -1)
                inward_axis = slot_rotation.apply([0.0, -approach_side, 0.0])
                geometry = _insertion_geometry(endpoints, opening, inward_axis)
                axial, pushing = _inward_command(obs, plan.commands[offset], base_to_world.inv().apply(inward_axis))
                position = slot_data.root_pos_w[0].detach().cpu().numpy()
                orientation = Rotation.from_quat(np.roll(slot_data.root_quat_w[0].detach().cpu().numpy(), -1))
                shift_m = float(np.linalg.norm(position[:2] - slot_start_pos[:2]))
                rotation_deg = math.degrees((orientation * slot_start_rot.inv()).magnitude())
                slot_peak_shift_m = max(slot_peak_shift_m, shift_m)
                slot_peak_rotation_deg = max(slot_peak_rotation_deg, rotation_deg)
                predicted_hit = False
                if geometry.distance_m <= gate.radius_m:
                    gate.approach_side = approach_side
                    corners = bar_center + bar_rotation.apply(_BAR_SIGNS * _BAR_HALF_SIZE)
                    eef_world = right_base_pos + base_to_world.apply(
                        obs["policy"]["eef_pos_right_b"][0].detach().cpu().numpy()
                    )
                    predicted_hit = _predict_wall_hit(
                        obs, plan.commands[offset:], corners, opening, slot_rotation,
                        base_to_world, approach_side, eef_world,
                    )
                trigger_reason = gate.update(
                    geometry, steps * dt, pushing_inward=pushing, base_shift_m=shift_m,
                    base_rotation_deg=rotation_deg, predicted_wall_hit=predicted_hit,
                )
                if trigger_reason is not None:
                    gate_step = steps
                    gate_event = {
                        "reason": trigger_reason, "commanded_push_m": axial,
                        "slot_shift_m": shift_m, "slot_rotation_deg": rotation_deg, **geometry.report(),
                    }
                    LOGGER.info(
                        "Insertion gate at step %d: %s (tip %s, distance %.1f mm, lateral %.1f mm, "
                        "angle %.1f deg, depth %.1f mm, base shift %.1f mm, base rotation %.1f deg).",
                        steps, trigger_reason, geometry.tip, geometry.distance_m * 1000,
                        geometry.lateral_error_m * 1000, geometry.angle_error_deg, geometry.depth_m * 1000,
                        shift_m * 1000, rotation_deg,
                    )
            if manual_request:
                if gate_step is None:
                    gate_step = steps
                    gate_event = {"reason": "manual_request", "button": "A"}
                manual_events.append({"step": steps, "button": "A"})
                LOGGER.info("Manual takeover requested with A at step %d. Simulation paused.", steps)
            if trigger_reason is not None:
                if quest is not None:
                    obs, last_command, manual_steps, outcome = _quest_takeover(
                        env, app, obs, last_command, writer, quest, args.horizon - steps, success_term, trajectory, steps,
                        expert_recorder=expert_recorder, intervention_id=max(1, len(manual_events)),
                    )
                    intervention_steps += manual_steps
                    steps += manual_steps
                    if outcome is not None:
                        reason = outcome
                        break
                elif not _wait_for_gate_release(env, app, geometry.distance_m, steps):
                    reason = "stopped"
                    break
                if pending is not None:
                    # Drain the connection without executing the returned plan.
                    while app.is_running() and not pending.future.done():
                        env.sim.render()
                        time.sleep(0.01)
                    if not app.is_running():
                        reason = "stopped"
                        break
                    pending.future.result()
                    pending = None
                obs = env.observation_manager.compute()
                refreshed = submit(steps)
                inferences += 1
                while app.is_running() and not refreshed.done():
                    env.sim.render()
                    time.sleep(0.01)
                if not app.is_running():
                    reason = "stopped"
                    break
                plan = refreshed.result()
                next_request_at = steps + args.replan_steps
                if args.manual_takeover:
                    quest.discard_takeover_request()
                LOGGER.info("Resumed at step %d with a new RTC plan.", steps)
                continue
            # Start early enough to overlap inference with at least the configured delay.
            if (
                pending is None
                and steps >= min(next_request_at, plan.end - args.rtc_delay_steps)
                and (steps + args.rtc_delay_steps < args.horizon or plan.end < args.horizon)
            ):
                delay = min(args.rtc_delay_steps, plan.end - steps)
                pending = PendingPlan(submit(steps, plan.normalized[offset:], delay), steps + delay)
                inferences += 1

            if writer is not None:
                writer.append_data(obs["policy"]["zed_left"][0].detach().cpu().numpy())
            last_command = plan.commands[offset].copy()
            if gate is not None or args.manual_takeover:
                trajectory.append(_trajectory_row(steps, obs, last_command, human=False))
            if expert_recorder is not None:
                expert_recorder.append(steps, 0, obs["policy"], last_command, human=False)
            command = torch.as_tensor(last_command, device=env.device).unsqueeze(0)
            next_tick = time.monotonic() + dt
            obs, _, terminated, truncated, _ = env.step(command)
            steps += 1
            if bool(terminated[0]) or bool(truncated[0]):
                reason = "terminated" if bool(terminated[0]) else "truncated"
                break
            if bool(success_term.func(env, **success_term.params)[0]):
                reason = "success"
                break
        else:
            if steps < args.horizon:
                reason = "stopped"
    finally:
        if writer is not None:
            writer.close()
    if pending is not None:
        pending.future.result()  # Drain the single in-flight request before resetting the environment.
    if gate_step is not None:
        with (args.output_dir / f"rollout_{index:03d}_trajectory.jsonl").open("x", encoding="utf-8") as stream:
            for row in trajectory:
                stream.write(json.dumps(row) + "\n")
    return {
        "rollout": index,
        "success": reason == "success",
        "reason": reason,
        "steps": steps,
        "inferences": inferences,
        "rtc_handoffs": handoffs,
        "pre_insertion_pause_step": gate_step,
        "insertion_gate": gate_event,
        "manual_takeover_requests": manual_events,
        "closest_insertion_geometry": gate.closest.report() if gate is not None and gate.closest is not None else None,
        "intervention_steps": intervention_steps,
        "slot_peak_shift_before_intervention_m": slot_peak_shift_m if gate is not None else None,
        "slot_peak_rotation_before_intervention_deg": slot_peak_rotation_deg if gate is not None else None,
        "chunk_waits": waits,
        "chunk_wait_seconds": wait_seconds,
        "elapsed_seconds": time.monotonic() - started,
    }


def _configure_stereo_rgb(cfg) -> None:
    """Limit camera rendering to the RGB observations used by the Bar policy."""
    from isaaclab.sensors import CameraCfg

    stereo = ("zed_left", "zed_right")
    cameras = {
        name: camera for name, camera in vars(cfg.scene).items() if isinstance(camera, CameraCfg)
    }
    for name, camera in cameras.items():
        if name in stereo:
            camera.data_types = ["rgb"]
        else:
            setattr(cfg.scene, name, None)

    for group in vars(cfg.observations).values():
        if not hasattr(group, "__dict__"):
            continue
        for name, term in vars(group).items():
            params = getattr(term, "params", {})
            sensor = params.get("sensor_cfg")
            if sensor is not None and sensor.name in cameras:
                if sensor.name not in stereo or params.get("data_type") != "rgb":
                    setattr(group, name, None)


def _evaluate(argv: list[str], *, manual_takeover: bool = False) -> None:
    from eval_isaaclab_bar import DEFAULT_PROMPT
    from eval_isaaclab_bar import _archive_rollout
    from eval_isaaclab_bar import _check_attention_server
    from eval_isaaclab_bar import _new_attention_run_id
    from eval_isaaclab_bar import _prepare_video_directories
    from eval_isaaclab_bar import _rollout_archive_category
    from eval_isaaclab_bar import _save_attention_overviews
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Evaluate the RTC policy in Isaac Lab's Bar task.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--num-rollouts", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=250)
    parser.add_argument("--replan-steps", type=int, default=5, help="Control steps after takeover before next request.")
    parser.add_argument("--rtc-delay-steps", type=int, default=5, help="Expected inference delay in control steps.")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--checkpoint-label", default=None)
    parser.add_argument(
        "--output-dir", type=Path,
        help="New run directory (default: BAR_DAGGER_ROOT/quest_<timestamp> under /model/dagger_data/bar).",
    )
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-expert-hdf5", action="store_true", help="Save full successful Quest rollouts that contain human corrections.")
    parser.add_argument("--save-attention", action="store_true", help="Save attention images beside each rollout video")
    parser.add_argument(
        "--pause-distance", type=float,
        help="Watch for sustained misalignment or lack of progress within this many metres of the slot opening.",
    )
    parser.add_argument("--quest-port", type=int, help="Enable Quest control at the Bar pause gate.")
    parser.add_argument(
        "--quest-camera", choices=("zed_left", "zed_right"), default="zed_left",
        help="Camera shown in both eyes of the Quest headset.",
    )
    parser.add_argument("--keep-open", action="store_true", help="Keep the Isaac Sim viewport open after saving results.")
    parser.add_argument("--disable-antialiasing", action="store_true", help="Start the viewport with anti-aliasing disabled.")
    parser.add_argument(
        "--stereo-rgb-only",
        action="store_true",
        help="Render only the two RGB cameras used by the policy, Quest and HDF5.",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    args.manual_takeover = manual_takeover
    if args.save_expert_hdf5 and args.quest_port is None:
        parser.error("--save-expert-hdf5 requires --quest-port.")
    if args.save_expert_hdf5:
        from bar_expert_hdf5 import ExpertEpisode
    if manual_takeover and (args.quest_port is None or args.headless or args.pause_distance is not None):
        parser.error("Manual takeover requires --quest-port and a window. Remove --pause-distance.")
    if args.pause_distance is not None and (
        not math.isfinite(args.pause_distance) or args.pause_distance <= 0 or args.headless
    ):
        parser.error("--pause-distance requires a positive finite distance and an interactive window.")
    if args.quest_port is not None and (
        (args.pause_distance is None and not manual_takeover) or not 1 <= args.quest_port < 65535
    ):
        parser.error("--quest-port requires a valid port and --pause-distance.")
    if args.keep_open and args.headless:
        parser.error("--keep-open requires an interactive window.")
    if args.output_dir is None:
        root = Path(os.environ.get("BAR_DAGGER_ROOT") or "/model/dagger_data/bar")
        args.output_dir = root / time.strftime("quest_%Y%m%d_%H%M%S")
    args.output_dir = args.output_dir.expanduser().absolute()
    LOGGER.info("Bar rollout output: %s", args.output_dir)
    if (
        min(args.num_rollouts, args.horizon, args.replan_steps, args.rtc_delay_steps) < 1
        or not 1 <= args.port <= 65535
        or not 0 <= args.seed < 2**32
        or not args.prompt.strip()
    ):
        parser.error("Expected positive rollout and RTC settings, a valid port and seed, and a nonempty prompt.")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    from openpi_client import msgpack_numpy
    import torch
    from websockets.sync.client import connect

    attention_run_id = _new_attention_run_id()
    uri = f"ws://127.0.0.1:{args.port}"
    with ThreadPoolExecutor(max_workers=1) as executor, ExitStack() as connections:
        args.enable_cameras = True
        render_options = {"anti_aliasing": 0} if args.disable_antialiasing else {}
        app = AppLauncher(args, **render_options).app
        env = None
        quest = None
        try:
            if args.quest_port is not None:
                from quest_bar_control import QuestControl

                quest = QuestControl(args.quest_port, camera=args.quest_camera)
            import gymnasium as gym
            import isaaclab_tasks  # noqa: F401
            from isaaclab_tasks.utils import parse_env_cfg

            cfg = parse_env_cfg("Bar", device=args.device, num_envs=1)
            if args.stereo_rgb_only:
                _configure_stereo_rgb(cfg)
                LOGGER.info("Rendering only the left and right ZED RGB cameras.")
            cfg.seed = args.seed
            cfg.observations.policy.concatenate_terms = False
            cfg.terminations.time_out = None
            cfg.recorders = None
            success_term = cfg.terminations.success
            if success_term is None:
                raise ValueError("The Bar environment does not define a success condition.")
            cfg.terminations.success = None
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            env = gym.make("Bar", cfg=cfg).unwrapped
            env.seed(args.seed)
            LOGGER.info("Bar environment ready. Connecting to RTC at %s.", uri)
            connection = connections.enter_context(
                connect(uri, proxy=None, compression=None, max_size=None, open_timeout=10)
            )
            metadata = msgpack_numpy.unpackb(connection.recv(timeout=10))
            if metadata.get("interface") != INTERFACE or metadata.get("rtc_version") != RTC_VERSION:
                raise ValueError(f"Expected the Bar RTC server at {uri}; got {metadata!r}.")
            _check_attention_server(metadata, requested=args.save_attention)
            attention_enabled = args.save_attention
            if attention_enabled:
                LOGGER.info("Attention images will be saved beside the classified rollout videos")
            if args.replan_steps + args.rtc_delay_steps > metadata["action_horizon"]:
                parser.error("--replan-steps + --rtc-delay-steps must fit within the model's action horizon.")
            args.output_dir.mkdir(parents=True)
            _prepare_video_directories(args.output_dir)
            (args.output_dir / "人工接管").mkdir()
            run_config = dict(
                vars(args),
                output_dir=str(args.output_dir),
                server_metadata=metadata,
                control_dt=env.step_dt,
                attention_run_id=attention_run_id,
            )
            (args.output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
            successes = 0
            autonomous_successes = autonomous_failures = intervention_rollouts = 0
            with torch.inference_mode(), (args.output_dir / "trials.jsonl").open("w", encoding="utf-8") as log:
                for index in range(args.num_rollouts):
                    if not app.is_running():
                        break
                    expert_path = args.output_dir / "expert_hdf5" / f"rollout_{index:03d}.hdf5"
                    recorder = (
                        ExpertEpisode(expert_path, rollout=index, timestep=float(env.step_dt), prompt=args.prompt)
                        if args.save_expert_hdf5 else nullcontext()
                    )
                    with recorder as expert_recorder:
                        result = _rollout(
                            env,
                            app,
                            connection,
                            executor,
                            success_term,
                            args,
                            metadata,
                            index,
                            attention_run_id=attention_run_id,
                            quest=quest,
                            expert_recorder=expert_recorder,
                        )
                        if expert_recorder is not None and expert_recorder.finish(success=result["success"]):
                            result["expert_hdf5"] = str(expert_path.relative_to(args.output_dir))
                            result["expert_hdf5_steps"] = expert_recorder.expert_rows
                            result["expert_hdf5_total_steps"] = expert_recorder.rows
                            LOGGER.info(
                                "Saved %d rollout steps (%d expert) to %s",
                                expert_recorder.rows, expert_recorder.expert_rows, expert_path,
                            )
                    stem = f"rollout_{index:03d}"
                    video = args.output_dir / f"{stem}.mp4"
                    attention = args.output_dir / ".attention_pending" / f"{stem}_热力图"
                    video_saved = args.save_video and video.is_file() and video.stat().st_size > 0
                    attention_saved = attention_enabled and attention.is_dir()
                    intervention_requested = result.get("pre_insertion_pause_step") is not None
                    trajectory_saved = (args.output_dir / f"{stem}_trajectory.jsonl").is_file()
                    result["intervention_requested"] = intervention_requested
                    success = None if result["reason"] == "stopped" else result["success"]
                    result["archive_category"] = _rollout_archive_category(success, intervention_requested)
                    result["trajectory_saved"] = trajectory_saved
                    result["video_saved"] = video_saved
                    result["attention_saved"] = attention_saved
                    if args.save_video and not video_saved:
                        LOGGER.warning("No MP4 was written for %s. Preserving the other rollout results.", stem)
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                    if result["reason"] == "stopped":
                        _archive_rollout(
                            args.output_dir,
                            index,
                            success=None,
                            save_video=video_saved,
                            save_attention=attention_saved,
                            intervention_requested=intervention_requested,
                            save_trajectory=trajectory_saved,
                        )
                        break
                    successes += int(result["success"])
                    intervention_rollouts += int(intervention_requested)
                    autonomous_successes += int(not intervention_requested and result["success"])
                    autonomous_failures += int(not intervention_requested and not result["success"])
                    summary = {
                        "completed": index + 1,
                        "successes": successes,
                        "success_rate": successes / (index + 1),
                        "requested": args.num_rollouts,
                        "autonomous_successes": autonomous_successes,
                        "autonomous_failures": autonomous_failures,
                        "intervention_rollouts": intervention_rollouts,
                    }
                    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                    _archive_rollout(
                        args.output_dir,
                        index,
                        success=result["success"],
                        save_video=video_saved,
                        save_attention=attention_saved,
                        intervention_requested=intervention_requested,
                        save_trajectory=trajectory_saved,
                    )
                    LOGGER.info(
                        "Rollout %d: %s; successes %d/%d, RTC handoffs %d, chunk waits %d",
                        index,
                        result["reason"],
                        successes,
                        index + 1,
                        len(result["rtc_handoffs"]),
                        result["chunk_waits"],
                    )
                if attention_enabled:
                    _save_attention_overviews(args.output_dir)
            if args.keep_open and app.is_running():
                connection.close()
                LOGGER.info("Evaluation finished. Close Isaac Sim when you are done viewing the scene.")
                final_observations = env.observation_manager.compute() if quest is not None else None
                while app.is_running():
                    if quest is not None:
                        quest.send_frames(final_observations)
                    env.sim.render()
                    time.sleep(0.02)
        except BaseException:
            # Kit can exit the interpreter from app.close(), so report before cleanup.
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            raise
        finally:
            if quest is not None:
                quest.close()
            if env is not None:
                env.close()
            app.close()


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("eval",))
    parser.parse_args(argv[:1])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _evaluate(argv[1:])


if __name__ == "__main__":
    main()
