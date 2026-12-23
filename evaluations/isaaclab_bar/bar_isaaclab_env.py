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

"""Run the RLinf Bar environment with Isaac Sim's Python 3.10 interpreter."""

import os
import subprocess
import sys
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils._pytree import tree_map


def register():
    from rlinf.envs.sim.isaaclab import REGISTER_ISAACLAB_ENVS

    REGISTER_ISAACLAB_ENVS["Bar-Isolated"] = IsolatedBar


class IsolatedBar(gym.Env):
    """Pass only simulator reset and step results across the interpreter boundary."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = cfg.seed + seed_offset
        self.is_start = True
        self.pipe, child = Pipe()
        python = Path(os.environ["BAR_ISAAC_PYTHON"])
        env = dict(
            os.environ,
            PYTHONPATH=os.environ["BAR_ISAAC_PATH"],
            PATH=f"{python.parent}:{os.environ['PATH']}",
            CONDA_PREFIX=str(python.parent.parent),
        )
        env.pop("VIRTUAL_ENV", None)
        env.pop("RLINF_EXT_MODULE", None)
        self.process = subprocess.Popen(
            [str(python), "-u", __file__, str(child.fileno())],
            pass_fds=(child.fileno(),),
            cwd=os.environ["BAR_ISAAC_ROOT"],
            env=env,
        )
        child.close()
        self.pipe.send(
            (
                OmegaConf.to_container(cfg, resolve=True),
                num_envs,
                seed_offset,
                total_num_processes,
            )
        )
        self._receive()

    def _receive(self):
        result = self.pipe.recv()
        if isinstance(result, str):
            raise RuntimeError(result)
        return tree_map(
            lambda x: torch.from_numpy(x) if isinstance(x, np.ndarray) else x, result
        )

    def reset(self, **kwargs):
        self.pipe.send(("reset", kwargs))
        return self._receive()

    def step(self, action):
        self.pipe.send(("step", action.detach().cpu().numpy()))
        return self._receive()

    def update_reset_state_ids(self):
        pass  # Bar has no reset-state bank.

    def close(self):
        self.pipe.close()
        self.process.wait()


def serve(connection):
    import traceback

    from rlinf.envs.sim.isaaclab.tasks.bar import IsaaclabBarEnv

    cfg, num_envs, offset, count = connection.recv()
    cfg["init_params"]["id"] = "Bar"
    env = None
    try:
        env = IsaaclabBarEnv(OmegaConf.create(cfg), num_envs, offset, count, None)
        connection.send(None)
        while True:
            cmd, value = connection.recv()
            if cmd == "reset":
                result = env.reset(**value)
            elif cmd == "step":
                result = env.step(torch.as_tensor(value, device=env.device))
            else:
                raise ValueError(cmd)
            connection.send(
                tree_map(
                    lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else x,
                    result,
                )
            )
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    except Exception:
        connection.send(traceback.format_exc())
        raise
    finally:
        connection.close()
        if env is not None:
            env.close()


if __name__ == "__main__":
    serve(Connection(int(sys.argv[1])))
