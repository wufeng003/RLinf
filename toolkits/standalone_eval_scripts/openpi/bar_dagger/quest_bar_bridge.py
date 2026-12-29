# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Receive Quest input and forward the latest right-controller sample over loopback."""

import argparse
import json
import os
import socket
import struct
import time
import traceback


def _decode_preview(decoder, packet):
    import av

    if len(packet) < 3:
        raise ValueError("Quest preview packet is too short")
    left_size = struct.unpack_from("!H", packet)[0]
    if not 0 < left_size <= len(packet) - 2:
        raise ValueError("Quest preview packet has an invalid frame length")
    left = decoder.decode(av.Packet(packet[2 : 2 + left_size]))
    if not left:
        return None
    left_image = left[0].to_ndarray(format="rgb24")
    right_payload = packet[2 + left_size :]
    if not right_payload:
        return left_image, left_image, True
    right = decoder.decode(av.Packet(right_payload))
    if not right:
        return None
    return left_image, right[0].to_ndarray(format="rgb24"), False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--robot-id", help="Register a temporary device name without changing the config.")
    parser.add_argument("--port", type=int, default=18763)
    parser.add_argument("--log-input", action="store_true", help="Show right-hand tracking and trigger levels.")
    args = parser.parse_args()

    if not 1 <= args.port < 65535:
        parser.error("--port must be between 1 and 65534.")
    import av
    from quest.webrtc_headset import WebRTCHeadset

    headset = WebRTCHeadset(signalingSettingsFile=args.config)
    if args.robot_id is not None:
        headset.robotId = args.robot_id
    print(f"Quest device ID: {headset.robotId}", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind(("127.0.0.1", args.port + 1))
        sender.setblocking(False)
        decoder = av.CodecContext.create("mjpeg", "r")
        headset.run_in_thread()
        last_video_track = None
        next_input_log = 0.0
        previous_buttons = None
        try:
            while True:
                frame = None
                while True:
                    try:
                        frame = sender.recv(65507)
                    except BlockingIOError:
                        break
                if frame is not None:
                    try:
                        panels = _decode_preview(decoder, frame)
                        if panels is not None:
                            left, right, shared = panels
                            headset.send_images(left, right)
                            track = headset.left_video_track
                            if track is not None and track is not last_video_track:
                                mode = "same camera for both eyes" if shared else "separate camera feeds"
                                print(f"Quest preview: {left.shape[1]}x{left.shape[0]}, {mode}.", flush=True)
                                last_video_track = track
                    except (av.FFmpegError, ValueError) as exc:
                        print(f"Could not decode Quest preview frame: {exc}", flush=True)
                data = headset.receive_data()
                if data is None:
                    time.sleep(0.005)
                    continue
                packet = {
                    "received": getattr(data, "received_at_monotonic_ns", time.monotonic_ns()) / 1e9,
                    "position": data.r_pos.tolist(),
                    "orientation": data.r_quat.tolist(),
                    "grip": float(data.r_hand_trigger),
                    "trigger": float(data.r_index_trigger),
                    "button_a": bool(data.r_button_one),
                }
                sender.sendto(json.dumps(packet).encode(), ("127.0.0.1", args.port))
                if args.log_input:
                    now = time.monotonic()
                    buttons = packet["grip"] >= 0.35, packet["grip"] >= 0.65, packet["trigger"] >= 0.5
                    if now >= next_input_log or buttons != previous_buttons:
                        position = ", ".join(f"{value:.3f}" for value in packet["position"])
                        print(f"Quest right input: grip={packet['grip']:.3f} trigger={packet['trigger']:.3f} position=({position})", flush=True)
                        next_input_log = now + 2.0
                        previous_buttons = buttons

        except KeyboardInterrupt:
            os._exit(0)
        except Exception:
            traceback.print_exc()
            os._exit(1)


if __name__ == "__main__":
    main()
