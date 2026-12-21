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

"""LoRA (Low-Rank Adaptation) modules for PyTorch, aligned with JAX models/lora.py."""

from __future__ import annotations

import dataclasses
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class LoRAConfig:
    """Configuration for LoRA."""

    rank: int
    alpha: float = 1.0
    rslora: bool = False
    axes: tuple[int, int] = (-2, -1)
    label: str = "L"

    @property
    def scaling_value(self) -> float:
        return (
            self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank
        )


class Einsum(nn.Module):
    """Einsum with LoRA support. Drop-in replacement for a linear einsum operation.

    Follows the JAX convention of storing weight shape explicitly and
    computing via einsum rather than standard matmul.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        eqn: str,
        init_fn: str = "lecun_normal",
        lora_config: LoRAConfig | None = None,
    ):
        super().__init__()
        self.shape = shape
        self.eqn = eqn
        self.lora_config = lora_config

        # Initialize weight
        w = torch.empty(*shape)
        if init_fn == "lecun_normal":
            # lecun_normal: std = sqrt(1 / fan_in)
            # Weight shape is typically (out_features, in_features) or (num_heads, width, head_dim)
            # For the weight tensor, fan_in is the last dimension size
            nn.init.normal_(w, std=1.0 / math.sqrt(shape[-1]))
        elif init_fn == "zeros":
            nn.init.zeros_(w)
        elif init_fn == "normal":
            nn.init.normal_(w, std=0.01)
        else:
            nn.init.normal_(w, std=0.01)
        self.w = nn.Parameter(w)

        # LoRA parameters
        if lora_config is not None:
            axes = lora_config.axes
            rank = lora_config.rank
            shape_a = list(shape)
            shape_a[axes[1]] = rank
            shape_b = list(shape)
            shape_b[axes[0]] = rank

            w_a = torch.empty(*shape_a)
            w_b = torch.zeros(*shape_b)  # LoRA B initialized to zero
            nn.init.normal_(w_a, std=0.01)
            self.w_a = nn.Parameter(w_a)
            self.w_b = nn.Parameter(w_b)
            self._eqn_a, self._eqn_b = self._make_lora_eqns(
                eqn, axes, lora_config.label
            )
        else:
            self.w_a = None
            self.w_b = None

    def _make_lora_eqns(
        self, eqn: str, axes: tuple[int, int], label: str
    ) -> tuple[str, str]:
        """Create einsum equations for LoRA computation."""
        if "L" in eqn:
            raise ValueError(f"L already in eqn: {eqn}")
        m = re.match(r"(.*),(.*)->(.*)", eqn)
        if not m:
            raise ValueError(f"Unsupported einsum eqn: {eqn}")
        lhs, rhs, out = m.groups()

        a_label, b_label = rhs[axes[0]], rhs[axes[1]]

        a_rhs = rhs.replace(b_label, label)
        a_out = out.replace(b_label, label)
        eqn_a = f"{lhs},{a_rhs}->{a_out}"

        b_rhs = rhs.replace(a_label, label)
        eqn_b = f"{a_out},{b_rhs}->{out}"

        return eqn_a, eqn_b

    def forward(self, x: torch.Tensor, eqn: str | None = None) -> torch.Tensor:
        """Forward pass with optional LoRA."""
        if eqn is None:
            eqn = self.eqn

        # Parse equation: "input_spec,weight_spec->output_spec"
        result = torch.einsum(eqn, x, self.w.to(x.dtype))

        if self.lora_config is not None:
            lora = torch.einsum(self._eqn_a, x, self.w_a.to(x.dtype))
            lora = torch.einsum(self._eqn_b, lora, self.w_b.to(x.dtype))
            result = result + lora * self.lora_config.scaling_value

        return result


class AttentionProjection(nn.Linear):
    """Keep the base linear weight layout and use OpenPI's per-head adapters."""

    def __init__(
        self,
        width: int,
        heads: int,
        head_dim: int,
        lora_config: LoRAConfig,
        *,
        output: bool,
    ):
        if output:
            super().__init__(heads * head_dim, width, bias=False)
            in_dim, out_dim = head_dim, width
        else:
            super().__init__(width, heads * head_dim, bias=False)
            in_dim, out_dim = width, head_dim
        self.output = output
        self.heads = heads
        self.head_dim = head_dim
        self.register_buffer(
            "lora_scale", torch.tensor(lora_config.scaling_value, dtype=torch.float32)
        )
        self.lora_a = nn.Parameter(torch.empty(heads, in_dim, lora_config.rank))
        self.lora_b = nn.Parameter(torch.empty(heads, lora_config.rank, out_dim))
        nn.init.normal_(self.lora_a, std=0.01)
        nn.init.normal_(self.lora_b, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the adapter update in the input dtype."""
        base = F.linear(x, self.weight.to(x.dtype))
        a = self.lora_a.to(x.dtype)
        b = self.lora_b.to(x.dtype)
        if self.output:
            # OpenPI's BTNH,NHD->BTD contracts the head index in both steps.
            heads = x.unflatten(-1, (self.heads, self.head_dim))
            hidden = torch.einsum("btnh,nhl->btl", heads, a)
            update = torch.einsum("btl,nld->btd", hidden, b)
        else:
            hidden = torch.einsum("btd,ndl->btnl", x, a)
            update = torch.einsum("btnl,nlh->btnh", hidden, b).flatten(-2)
        return base + update * self.lora_scale


class FeedForward(nn.Module):
    """FeedForward module with optional LoRA support.

    Uses gated FFN: gate(x) * linear(x) -> output.
    """

    def __init__(
        self,
        features: int,
        hidden_dim: int,
        lora_config: LoRAConfig | None = None,
        *,
        pytorch_numerics: bool = False,
    ):
        super().__init__()
        self.pytorch_numerics = pytorch_numerics
        self.features = features
        self.hidden_dim = hidden_dim
        self.lora_config = lora_config

        # Gating weights: shape (2, features, hidden_dim)
        w_gating = torch.empty(2, features, hidden_dim)
        nn.init.normal_(w_gating, std=1.0 / math.sqrt(features))
        self.w_gating = nn.Parameter(w_gating)

        # Linear weights: shape (hidden_dim, features)
        w_linear = torch.empty(hidden_dim, features)
        nn.init.normal_(w_linear, std=1.0 / math.sqrt(hidden_dim))
        self.w_linear = nn.Parameter(w_linear)

        # LoRA parameters for gating
        if lora_config is not None:
            self.register_buffer(
                "lora_scale",
                torch.tensor(lora_config.scaling_value, dtype=torch.float32),
            )
            rank = lora_config.rank
            # LoRA for w_gating[0] and w_gating[1] separately
            self.w_gating_lora_a = nn.Parameter(torch.empty(2, features, rank))
            self.w_gating_lora_b = nn.Parameter(torch.empty(2, rank, hidden_dim))
            self.w_linear_lora_a = nn.Parameter(torch.empty(hidden_dim, rank))
            self.w_linear_lora_b = nn.Parameter(torch.empty(rank, features))
            nn.init.normal_(self.w_gating_lora_a, std=0.01)
            nn.init.normal_(self.w_gating_lora_b, std=0.01)
            nn.init.normal_(self.w_linear_lora_a, std=0.01)
            nn.init.normal_(self.w_linear_lora_b, std=0.01)
        else:
            self.w_gating_lora_a = None
            self.w_gating_lora_b = None
            self.w_linear_lora_a = None
            self.w_linear_lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with gating and optional LoRA."""
        gate = self._dot(x, self.w_gating[0], 0)
        value = self._dot(x, self.w_gating[1], 1)
        # Flax nn.gelu and OpenPI PyTorch both use the tanh approximation.
        activations = F.gelu(gate, approximate="tanh") * value
        return self._dot(activations, self.w_linear, -1)

    def _dot(self, x: torch.Tensor, w: torch.Tensor, index: int) -> torch.Tensor:
        if self.pytorch_numerics:
            base = F.linear(x, w.T.contiguous().to(x.dtype))
        else:
            base = torch.matmul(x, w.to(x.dtype))
        if self.lora_config is None:
            return base
        if index == -1:
            a, b = self.w_linear_lora_a, self.w_linear_lora_b
        else:
            a, b = self.w_gating_lora_a[index], self.w_gating_lora_b[index]
        update = (x @ a.to(x.dtype)) @ b.to(x.dtype)
        return base + update * self.lora_scale
