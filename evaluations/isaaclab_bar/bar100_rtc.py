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

"""Use RLinf RTC in one process group. Keep the warm-up separate from the evaluation metrics."""

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import hydra
import torch
from eval_isaaclab_bar import (
    _archive_rollout,
    _new_attention_run_id,
    _prepare_video_directories,
    _save_attention_files,
    _save_attention_overviews,
)
from omegaconf import OmegaConf, open_dict

from rlinf.config import validate_cfg
from rlinf.data.schema.embodied_types import RTCActionResponse, RTCRequest
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.rtc_env_worker import RTCEnvWorker
from rlinf.workers.rollout.hf.rtc_huggingface_worker import RTCMultiStepRolloutWorker


class AttentionCapture:
    """Reconstruct mean attention from layer 18's final suffix query and full cached keys."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.images = []
        self.q = self.keys = None

    def image(self, module, args):
        self.images.append(args[0].detach())

    def query(self, module, args, result):
        self.q = result.detach()

    @torch.no_grad()
    def attention(self, layer, args, output):
        xs, positions, mask, cache = args
        if xs[1] is None or cache is None:
            return
        # Overwrite each step so only the last suffix survives. A Python step
        # counter inside the compiled graph would trigger recompilation.
        self.positions = positions.detach()
        self.mask = mask.detach()
        self.keys = output[1][0].detach()

    @torch.no_grad()
    def snapshot(self, layer):
        """Materialize the captured tensors after publishing the action response."""
        from rlinf.models.embodiment.openpi.modules import gemma, model

        if len(self.images) != 3 or self.q is None or self.keys is None:
            raise ValueError("热力图需要 3 个相机槽和最后一次去噪的注意力数据。")
        positions, mask = self.positions, self.mask
        rope = (
            gemma._apply_rope_pytorch
            if layer.pytorch_numerics
            else gemma._apply_rope_eager
        )
        q = rope(
            self.q.unflatten(-1, (layer.num_heads, layer.head_dim)), positions=positions
        )
        k = self.keys.transpose(1, 2).repeat_interleave(layer.num_query_groups, dim=1)
        q = q.transpose(1, 2) * layer.head_dim**-0.5
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2))
        maps = (
            logits.masked_fill(~mask.bool(), -torch.inf)
            .softmax(-1)
            .mean(1)
            .cpu()
            .numpy()
        )
        if maps.shape[:2] != (1, 50):
            raise ValueError(f"Expected 50 actions, got attention shape {maps.shape}")
        valid = mask[0, 0, 0, :768:256].bool().tolist()
        observation = SimpleNamespace(
            images={
                k: v.float().cpu().numpy()
                for k, v in zip(model.IMAGE_KEYS, self.images, strict=True)
            },
            image_masks={k: [v] for k, v in zip(model.IMAGE_KEYS, valid, strict=True)},
            tokenized_prompt=torch.empty((1, maps.shape[2] - 3 * 256 - 50)),
        )
        return observation, maps


def _checkpoint_label(cfg):
    model = cfg.rollout.model
    pi = model.openpi
    name = Path(model.model_path).name
    step = name.removeprefix("global_step_")
    if name.startswith("bar_") and name.split("_")[1].isdigit():
        step = name.split("_")[1]
    if not pi.train_lora_only:
        return "merged", step

    def branch(key):
        rank = pi[f"action_expert_{key}_rank"]
        alpha = pi[f"action_expert_{key}_alpha"]
        if pi.action_expert_alpha_follows_rank or alpha is None:
            alpha = rank
        return f"r{rank}-a{alpha:g}"

    return f"att-{branch('attn')}_ffn-{branch('ffn')}", step


def _prepare_runs(cfg):
    """Create separate OpenPI result trees, even when one worker runs both phases."""
    runner = cfg.runner
    env = cfg.env.eval
    rtc = runner.rtc
    model = cfg.rollout.model
    label, step = _checkpoint_label(cfg)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    warmup = runner.get("bar_warmup", env.rollout_epoch == 1)
    phases = []
    if warmup:
        phases.append(("hot", 1, Path("hot") / f"new_{timestamp}"))
    count = env.rollout_epoch - int(warmup)
    if count:
        relative = (
            Path("100条数据八万步/关闭几何增强和颜色增强")
            / label
            / f"{step}_{timestamp}"
        )
        phases.append(("eval", count, relative))

    runs = []
    for phase, requested, relative in phases:
        if runner.bar_output_root or len(phases) > 1:
            path = Path(runner.bar_output_root or runner.logger.log_path) / relative
            path.mkdir(parents=True, exist_ok=False)
        else:
            # A caller supplying runner.logger.log_path owns the output location.
            path = Path(runner.logger.log_path)
            path.mkdir(parents=True, exist_ok=True)
            if any(p.name not in {"eval.log", "run.log"} for p in path.iterdir()):
                raise FileExistsError(f"Use a new evaluation directory: {path}")
        run_id = _new_attention_run_id()
        config = {
            "num_rollouts": requested,
            "horizon": env.max_steps_per_rollout_epoch,
            "seed": env.seed,
            "prompt": env.init_params.task_description,
            "replan_steps": rtc.replan_steps,
            "rtc_delay_steps": rtc.expected_delay_steps,
            "control_dt": rtc.chunk_pause_seconds,
            "schedule_mode": rtc.schedule_mode,
            "checkpoint_label": f"{label}_{step}",
            "model_path": model.model_path,
            "norm_stats_path": model.openpi_data.norm_stats_path,
            "output_dir": str(path),
            "save_video": env.video_cfg.save_video,
            "save_attention": runner.bar_attention,
            "attention_write_mode": "async" if runner.bar_attention else "disabled",
            "headless": env.init_params.get("headless", True),
            "attention_run_id": run_id,
            "server_metadata": {
                "backend": "RLinf",
                "action_horizon": model.openpi.action_horizon,
                "model_action_dim": model.openpi.model_action_dim,
                "bar_attention_recording": runner.bar_attention,
                "bar_attention_layout_version": 4,
                "rtc_guidance_mode": model.openpi.rtc_guidance_mode,
                "rtc_guidance_clip": model.openpi.rtc_guidance_clip,
            },
            "log_path": runner.logger.log_path,
        }
        _prepare_video_directories(path)
        with (path / "config.json").open("x", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        (path / "trials.jsonl").touch(exist_ok=False)
        runs.append({"path": str(path), "run_id": run_id, "requested": requested})
        get_logger().info(f"Bar RTC {phase} output {path}")
    return runs


def _episode(cfg, index):
    for run in cfg.runner.bar_runs:
        if index < run.requested:
            return run, index
        index -= run.requested
    raise IndexError("RTC episode exceeds the configured rollout count")


def _write_prediction(recorder, path, ctx, observation, maps):
    files = recorder.save(observation, maps, context=ctx, return_files=True)
    _save_attention_files(path, ctx, files)


class BarRollout(RTCMultiStepRolloutWorker):
    async def evaluate(self, input_channel, output_channel):
        if not self.cfg.runner.bar_attention:
            return await super().evaluate(input_channel, output_channel)
        from openpi.policies.attention_recorder import BarAttentionRecorder

        self.recorder = BarAttentionRecorder(self.cfg.runner.logger.log_path)
        self._bar_output = output_channel
        self._writes = []
        # One writer preserves prediction order and owns the recorder's counter.
        with (
            ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="bar-heatmaps"
            ) as self._writer,
            ExitStack() as hooks,
        ):
            # Stable hook identities allow warmup and evaluation to share the graph.
            self._capture = AttentionCapture()
            attn = self.hf_model.llm.layers[17].attn
            hooks.enter_context(
                self.hf_model.img.register_forward_pre_hook(self._capture.image)
            )
            hooks.enter_context(
                attn.q_proj[1].register_forward_hook(self._capture.query)
            )
            hooks.enter_context(attn.register_forward_hook(self._capture.attention))
            result = await super().evaluate(input_channel, output_channel)
            self._flush_predictions()
            return result

    def _flush_predictions(self):
        for future in self._writes:
            future.result()
        self._writes.clear()

    async def recv_rtc_request(self, input_channel):
        request = await super().recv_rtc_request(input_channel)
        if request.request_type == "flush_attention":
            # The env has drained the last action. Acknowledge only complete files.
            count = len(self._writes)
            self._flush_predictions()
            super().send_rtc_response(
                self._bar_output, RTCActionResponse(chunk_id=count)
            )
            request = await super().recv_rtc_request(input_channel)
        return request

    def _predict_rtc(self, rtc_request):
        if not self.cfg.runner.bar_attention:
            return super()._predict_rtc(rtc_request)
        episode, step = rtc_request.obs.pop("_bar_frame")
        run, index = _episode(self.cfg, episode)
        capture = self._capture
        capture.reset()
        response = super()._predict_rtc(rtc_request)
        ctx = {
            "run_id": run.run_id,
            "rollout": index + 1,
            "prediction": rtc_request.chunk_id + 1,
            "simulation_step": step,
        }
        self._pending_capture = (capture, Path(run.path), ctx)
        return response

    def send_rtc_response(self, output_channel, rtc_response):
        super().send_rtc_response(output_channel, rtc_response)
        if self.cfg.runner.bar_attention:
            capture, path, ctx = self._pending_capture
            self._pending_capture = None
            # Keep CUDA work on the model's stream. Only CPU snapshots go to disk.
            observation, maps = capture.snapshot(self.hf_model.llm.layers[17].attn)
            self._writes.append(
                self._writer.submit(
                    _write_prediction, self.recorder, path, ctx, observation, maps
                )
            )


def _save_result(cfg, result, successes):
    run, index = _episode(cfg, result["rollout"])
    path = Path(run.path)
    video = cfg.env.eval.video_cfg
    if video.save_video:
        source = (
            Path(video.video_base_dir)
            / f"seed_{cfg.env.eval.seed}"
            / f"{result['rollout']}.mp4"
        )
        if not source.stat().st_size:
            raise ValueError(f"Empty video: {source}")
        shutil.move(source, path / f"rollout_{index:03d}.mp4")
    _archive_rollout(
        path,
        index,
        success=result["success"],
        save_video=video.save_video,
        save_attention=cfg.runner.bar_attention,
    )
    with (path / "trials.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(result, rollout=index)) + "\n")
    completed = index + 1
    successes = (successes if index else 0) + int(result["success"])
    summary = {
        "completed": completed,
        "successes": successes,
        "success_rate": successes / completed,
        "requested": run.requested,
    }
    temporary = path / ".summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path / "summary.json")
    return summary


class BarEnv(RTCEnvWorker):
    def send_rtc_request(self, rollout_channel, rtc_request, mode="eval"):
        if self.cfg.runner.bar_attention and rtc_request.request_type != "stop":
            if rtc_request.request_type == "bootstrap":
                self.bar_step = 0
            rtc_request.obs["_bar_frame"] = (self.episode, self.bar_step)
        return super().send_rtc_request(rollout_channel, rtc_request, mode)

    def _evaluate_rtc_action(self, env_action, stage_id):
        self.bar_step += 1
        return super()._evaluate_rtc_action(env_action, stage_id)

    def _on_rtc_episode_end(self, result):
        if self.cfg.runner.bar_attention:
            super().send_rtc_request(
                self._bar_rollout, RTCRequest(obs={}, request_type="flush_attention")
            )
            ack = self.recv_rtc_response(self._bar_input)
            if ack.chunk_id != result["inferences"]:
                raise RuntimeError(
                    f"Saved {ack.chunk_id} heatmaps for {result['inferences']} predictions"
                )
        summary = _save_result(self.cfg, result, self.successes)
        self.successes = summary["successes"]
        self.episode += 1
        self.log_info(
            f"Rollout {summary['completed']}/{summary['requested']} {result['reason']}, "
            f"successes {self.successes}/{summary['completed']} ({summary['success_rate']:.1%})"
        )

    def evaluate(self, input_channel, rollout_channel):
        self._bar_input, self._bar_rollout = input_channel, rollout_channel
        self.episode = self.successes = self.bar_step = 0
        metrics = super().evaluate(input_channel, rollout_channel)
        if len(self.cfg.runner.bar_runs) == 2:
            return {k: v[1:] for k, v in metrics.items()}
        return metrics


@hydra.main(version_base="1.1", config_path=None, config_name=None)
def main(cfg):
    cfg = validate_cfg(cfg)
    root = Path(cfg.runner.logger.log_path)
    with open_dict(cfg.runner):
        cfg.runner.bar_runs = _prepare_runs(cfg)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout = BarRollout.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )
    env = BarEnv.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout, env=env)
    runner.init_workers()
    runner.run()
    if cfg.runner.bar_attention:
        for run in cfg.runner.bar_runs:
            _save_attention_overviews(Path(run.path))
