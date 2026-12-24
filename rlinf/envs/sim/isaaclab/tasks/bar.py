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

import os
from collections.abc import Callable
from typing import Any

import gymnasium as gym
import torch

from ..isaaclab_env import IsaaclabBaseEnv


def _bar_success(env: gym.Env) -> torch.Tensor:
    # The other termination terms include dropping the bar or the slot.
    return env.termination_manager.get_term("success").float()


class IsaaclabBarEnv(IsaaclabBaseEnv):
    """Dual-arm Bar with ZED stereo observations and absolute pose commands."""

    def _make_env_function(self) -> Callable:
        task_id, num_envs, seed = self.isaaclab_env_id, self.num_envs, self.seed

        headless = self.cfg.init_params.get("headless", True)
        if not isinstance(headless, bool):
            raise ValueError("Bar init_params.headless must be true or false.")
        if not headless and not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "Bar GUI requires DISPLAY. Start from a desktop terminal or set "
                "env.eval.init_params.headless=true."
            )

        def make_env() -> tuple[gym.Env, Any]:
            if headless:
                os.environ.pop("DISPLAY", None)
            else:
                # Isaac Lab otherwise lets inherited settings force headless mode.
                os.environ["HEADLESS"] = "0"
                os.environ["LIVESTREAM"] = "0"
            from isaaclab.app import AppLauncher

            app = AppLauncher(headless=headless, enable_cameras=True).app
            from isaaclab.managers import RewardTermCfg
            from isaaclab_tasks.utils import parse_env_cfg

            cfg = parse_env_cfg(task_id, num_envs=num_envs)
            cfg.seed = seed
            cfg.observations.policy.concatenate_terms = False
            cfg.recorders = None
            cfg.terminations.time_out = None
            # IsaaclabBaseEnv records success from positive step rewards. Isaac
            # Lab multiplies the term by dt before resetting finished envs.
            cfg.rewards = {
                "success": RewardTermCfg(
                    func=_bar_success, weight=1.0 / (cfg.sim.dt * cfg.decimation)
                )
            }
            return gym.make(task_id, cfg=cfg).unwrapped, app

        return make_env

    def _wrap_obs(self, obs: dict) -> dict:
        policy = obs["policy"]
        parts = []
        for side in ("left", "right"):
            # joint_pos includes the fingers. They are stored separately after wxyz.
            parts.extend(
                (
                    policy[f"joint_pos_{side}"][:, :7],
                    policy[f"eef_pos_{side}_b"][:, :3],
                    policy[f"eef_quat_{side}_b"][:, :4],
                    policy[f"gripper_{side}_pos"][:, :2],
                )
            )
        return {
            "main_images": policy["zed_left"],
            "wrist_images": policy["zed_right"],
            "states": torch.cat(parts, dim=-1).float(),
            "task_descriptions": [self.task_description] * self.num_envs,
        }
