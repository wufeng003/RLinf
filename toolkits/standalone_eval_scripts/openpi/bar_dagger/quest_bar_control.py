# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Map a recent Quest controller sample to the Bar task's right-arm action."""

import io
import json
import socket
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation


class QuestControl:
    def __init__(self, port, *, camera="zed_left"):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.setblocking(False)
        self.latest = None
        self._button_a = None
        self._takeover_time = None
        self.frame_address = ("127.0.0.1", port + 1)
        self.next_frame = 0.0
        self.camera = camera

    def close(self):
        self.socket.close()

    def send_frames(self, observations):
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + 0.1
        pixels = observations["policy"][self.camera][0].detach().cpu().numpy()
        packet = _encode_preview(pixels)
        try:
            self.socket.sendto(packet, self.frame_address)
        except BlockingIOError:
            pass

    def take_over_requested(self):
        self.sample()
        requested_at = self._takeover_time
        self._takeover_time = None
        return requested_at is not None and 0 <= time.monotonic() - requested_at <= 0.25

    def discard_takeover_request(self):
        self.sample()
        self._takeover_time = None

    def sample(self):
        while True:
            try:
                packet = self.socket.recv(2048)
            except BlockingIOError:
                break
            try:
                data = json.loads(packet)
                position = np.asarray(data["position"], dtype=float)
                quaternion = np.asarray(data["orientation"], dtype=float)
                timestamp = float(data["received"])
                grip, trigger = float(data["grip"]), float(data["trigger"])
                if position.shape != (3,) or quaternion.shape != (4,):
                    continue
                if not np.isfinite([*position, *quaternion, timestamp, grip, trigger]).all():
                    continue
                if not 0.9 < np.linalg.norm(quaternion) < 1.1 or not (0 <= grip <= 1 and 0 <= trigger <= 1):
                    continue
                if not 0 <= time.monotonic() - timestamp <= 0.25:
                    continue
                if self.latest is not None and timestamp - self.latest[0] > 0.25:
                    self._button_a = None
                button_a = data.get("button_a")
                if isinstance(button_a, bool):
                    if button_a and self._button_a is False:
                        self._takeover_time = timestamp
                    self._button_a = button_a
                self.latest = timestamp, position, Rotation.from_quat(quaternion), grip, trigger
            except (KeyError, TypeError, ValueError):
                continue
        if self.latest is None or not 0 <= time.monotonic() - self.latest[0] <= 0.25:
            self._button_a = None
            return None
        return self.latest


def _encode_preview(pixels):
    from PIL import Image

    image = Image.fromarray(pixels)
    image.thumbnail((640, 480))
    for max_size in ((640, 480), (480, 360), (320, 240)):
        image.thumbnail(max_size)
        for quality in (82, 68, 54):
            with io.BytesIO() as buffer:
                image.save(buffer, format="JPEG", quality=quality)
                jpeg = buffer.getvalue()
            if len(jpeg) <= 59_998:
                # An empty second payload instructs the bridge to reuse the first frame for both eyes.
                return struct.pack("!H", len(jpeg)) + jpeg
    raise ValueError("Quest preview frame exceeds the loopback transport limit")


def _bounded(vector, limit):
    return vector * min(1.0, limit / max(np.linalg.norm(vector), 1e-12))


def _deadband(vector, threshold):
    length = np.linalg.norm(vector)
    return vector * max(0.0, 1.0 - threshold / max(length, 1e-12))


def right_arm_command(
    anchor_sample, sample, anchor_command, previous, world_to_base, previous_trigger, *, roll_axis_w=None,
):
    """Apply clutch-relative movement with bounded translation and rotation per control step."""
    _, start_pos, start_rot, _, _ = anchor_sample
    _, pos, orientation, _, trigger = sample
    command = anchor_command.copy()
    # Quest's converted X/Y axes are horizontal and Z is vertical.
    # Correct the horizontal directions observed in the Bar scene before mapping to the arm base.
    world_delta = _deadband(pos - start_pos, 0.004) * np.array([-1.0, -1.0, 1.0])
    target_pos = anchor_command[8:11] + world_to_base.apply(world_delta) * 0.5
    command[8:11] = previous[8:11] + _bounded(target_pos - previous[8:11], 0.008)
    anchor_rot = Rotation.from_quat(np.roll(anchor_command[11:15], -1))
    previous_rot = Rotation.from_quat(np.roll(previous[11:15], -1))
    relative_rotation = orientation * start_rot.inv()
    rotation_vector = _deadband(relative_rotation.as_rotvec(), np.deg2rad(2.0))
    if roll_axis_w is not None:
        # Reverse the component seen as clockwise/counterclockwise rotation in the preview.
        rotation_vector -= 2 * np.dot(rotation_vector, roll_axis_w) * roll_axis_w
    filtered_rotation = Rotation.from_rotvec(rotation_vector)
    delta = world_to_base * filtered_rotation * world_to_base.inv()
    correction = delta * anchor_rot * previous_rot.inv()
    result = Rotation.from_rotvec(_bounded(correction.as_rotvec(), 0.08)) * previous_rot
    command[11:15] = np.roll(result.as_quat(), 1)
    command[15] = previous[15] if (trigger >= 0.5) == (previous_trigger >= 0.5) else (-1.0 if trigger >= 0.5 else 1.0)
    return command
