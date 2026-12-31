# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi0 config for PyTorch, aligned with JAX models/pi0_config.py."""

from __future__ import annotations

import dataclasses
import math

import torch

from rlinf.models.embodiment.openpi.modules import gemma, model, pointnet


@dataclasses.dataclass
class Pi0Config:
    dtype: str = "bfloat16"
    # Match native OpenPI Torch rounding and attention kernels when enabled.
    pytorch_numerics: bool = False
    paligemma_variant: gemma.Variant = "gemma_2b"
    action_expert_variant: gemma.Variant = "gemma_300m"
    pointnet_variant: pointnet.Variant = "pcd"

    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    pi05: bool = False
    discrete_state_input: bool | None = None
    pcd: bool = False
    image_augmentation: bool = True
    short_memory: bool = False
    # Mix history every fourth block through index 15; later blocks use only
    # the current frame.
    short_memory_temporal_layers: tuple[int, ...] = (3, 7, 11, 15)
    short_memory_drop_history_layer: int = 15

    action_expert_attn_rank: int | None = None
    action_expert_ffn_rank: int | None = None
    action_expert_attn_alpha: float | None = None
    action_expert_ffn_alpha: float | None = None
    action_expert_alpha_follows_rank: bool = False
    train_lora_only: bool = False
    train_lora_and_vision_only: bool = False

    @property
    def uses_native_lora(self) -> bool:
        """Whether either Gemma expert has native adapters."""
        return "lora" in self.paligemma_variant or "lora" in self.action_expert_variant

    def __post_init__(self):
        if self.train_lora_and_vision_only and (
            self.train_lora_only or not self.uses_native_lora
        ):
            raise ValueError(
                "train_lora_and_vision_only requires native LoRA and train_lora_only=False"
            )
        if self.train_lora_only and not self.uses_native_lora:
            raise ValueError("train_lora_only=True requires a LoRA Gemma variant")
        ranks = (self.action_expert_attn_rank, self.action_expert_ffn_rank)
        alphas = (self.action_expert_attn_alpha, self.action_expert_ffn_alpha)
        if self.action_expert_alpha_follows_rank or any(
            v is not None for v in ranks + alphas
        ):
            if "lora" not in self.action_expert_variant:
                raise ValueError(
                    "Action expert rank/alpha options require a LoRA action expert, "
                    f"got {self.action_expert_variant!r}"
                )
        if self.action_expert_alpha_follows_rank and any(v is not None for v in alphas):
            raise ValueError(f"Automatic alpha conflicts with manual alphas {alphas}")
        for rank in ranks:
            if rank is not None and (type(rank) is not int or rank <= 0):
                raise ValueError(f"Expected a positive integer LoRA rank, got {rank!r}")
        for alpha in alphas:
            if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
                raise ValueError(
                    f"Expected a finite positive LoRA alpha, got {alpha!r}"
                )
        if self.pi05 and self.max_token_len == 48:
            object.__setattr__(self, "max_token_len", 200)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    def get_action_expert_config(self) -> gemma.Config:
        """Resolve attention and FFN overrides independently, as in JAX OpenPI."""
        expert = gemma.get_config(self.action_expert_variant)
        for key, rank, alpha in (
            ("attn", self.action_expert_attn_rank, self.action_expert_attn_alpha),
            ("ffn", self.action_expert_ffn_rank, self.action_expert_ffn_alpha),
        ):
            if key in expert.lora_configs:
                adapter = expert.lora_configs[key]
                rank = adapter.rank if rank is None else rank
                if self.action_expert_alpha_follows_rank:
                    alpha = float(rank)
                expert.lora_configs[key] = dataclasses.replace(
                    adapter, rank=rank, alpha=adapter.alpha if alpha is None else alpha
                )
        return expert

    def fake_obs(self, batch_size: int = 1) -> model.Observation:
        image = torch.ones(batch_size, *model.IMAGE_RESOLUTION, 3)
        image_mask = torch.ones(batch_size, dtype=torch.bool)
        if self.short_memory:
            image = image[:, None]
            image_mask = image_mask[:, None]
        return model.Observation(
            images={
                "base_0_rgb": image,
                "left_wrist_0_rgb": image,
                "right_wrist_0_rgb": image,
            },
            image_masks={
                "base_0_rgb": image_mask,
                "left_wrist_0_rgb": image_mask,
                "right_wrist_0_rgb": image_mask,
            },
            state=torch.ones(batch_size, self.action_dim),
            tokenized_prompt=torch.ones(
                batch_size, self.max_token_len, dtype=torch.long
            ),
            tokenized_prompt_mask=torch.ones(
                batch_size, self.max_token_len, dtype=torch.bool
            ),
            pcd_xyz=torch.ones(batch_size, 16, 2025, 3) if self.pcd else None,
            history_time_offsets=(
                torch.zeros(batch_size, 1) if self.short_memory else None
            ),
        )

    def fake_act(self, batch_size: int = 1) -> torch.Tensor:
        return torch.ones(batch_size, self.action_horizon, self.action_dim)
