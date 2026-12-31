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


"""Tests for mixed demonstration and correction SFT."""

import pytest
import torch
from omegaconf import OmegaConf


def test_sft_padding_gradient():
    from rlinf.models.embodiment.openpi.pi0 import Pi0

    loss = torch.tensor([[[2.0], [90.0]], [[4.0], [8.0]]], requires_grad=True)
    padding = torch.tensor([[False, True], [False, False]])
    assert Pi0._reduce_sft_loss(None, loss, False) == loss.mean()
    masked = Pi0._reduce_sft_loss(None, loss, False, padding)
    assert masked.item() == 4.0
    masked.backward()
    torch.testing.assert_close(
        loss.grad, torch.tensor([[[0.5], [0.0]], [[0.25], [0.25]]])
    )


def test_mixed_requires_paired_micro_batches():
    pytest.importorskip("openpi.training.data_loader")
    from rlinf.data.datasets.openpi.official_sft_data_loader import (
        build_official_openpi_sft_dataloader,
    )

    cfg = OmegaConf.create(
        {
            "actor": {"micro_batch_size": 1, "global_batch_size": 1},
            "data": {"dagger": {"mode": "mixed"}},
        }
    )
    with pytest.raises(ValueError, match="1:1 sampling"):
        build_official_openpi_sft_dataloader(cfg, 1, 0, "demo")


def test_mixed_micro_batch_order():
    pytest.importorskip("openpi.models.model")
    from rlinf.data.datasets.openpi.official_sft_data_loader import _CorrectionLoader

    padding = torch.tensor([[False, True]])
    corrections = [
        {
            "image": {},
            "image_mask": {},
            "state": torch.zeros(1, 32),
            "actions": torch.full((1, 2, 32), value),
            "actions_is_pad": padding,
        }
        for value in (2, 4)
    ]
    batches = iter(_CorrectionLoader(corrections, [1, 3]))
    for value in (1, 3):
        assert next(batches) == value
        correction = next(batches)
        assert correction["actions"][0, 0, 0] == value + 1
        assert torch.equal(correction["actions_is_pad"], padding)


def test_bar_sft_and_correction_presets(monkeypatch):
    from pathlib import Path

    import hydra

    root = Path(__file__).resolve().parents[2] / "examples/sft"
    monkeypatch.setenv("EMBODIED_PATH", str(root))
    with hydra.initialize_config_dir(
        config_dir=str(root / "config"), version_base="1.1"
    ):

        def compose(*overrides):
            return hydra.compose(
                config_name="isaaclab_bar_sft_openpi_pi05", overrides=list(overrides)
            )

        base = compose()
        assert base.data.dagger.mode == "sft"
        assert not base.data.dagger.mask_padding
        assert base.actor.global_batch_size == 1
        assert base.actor.model.model_path.endswith("/pi05_base")
        assert base.runner.max_steps == 80000
        assert base.actor.optim.lr == 2.5e-5
        assert base.actor.optim.total_training_steps == 30000
        names = {base.runner.logger.experiment_name}
        for mode in ("mixed", "only"):
            cfg = compose(f"data.dagger.mode={mode}")
            names.add(cfg.runner.logger.experiment_name)
            assert cfg.actor.model.model_path.endswith("/global_step_50000")
            assert cfg.actor.micro_batch_size == 1
            assert cfg.actor.global_batch_size == 2
            assert cfg.data.dagger.mask_padding
            assert cfg.runner.max_steps == cfg.actor.optim.total_training_steps == 1000
            assert cfg.actor.optim.lr_warmup_steps == 50
            assert cfg.actor.optim.lr == 2.5e-6
            assert cfg.actor.optim.min_lr == 2.5e-7
            assert cfg.runner.save_start_step == cfg.runner.save_interval == 250
            assert cfg.runner.save_weights_only
        assert len(names) == 3
        custom = compose(
            "data.dagger.mode=mixed",
            "actor.optim.lr=1e-6",
            "data.dagger.mask_padding=false",
        )
        assert custom.actor.optim.lr == 1e-6
        assert not custom.data.dagger.mask_padding


def test_lora_and_vision_scope():
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    cfg = Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
        action_expert_attn_rank=32,
        action_expert_ffn_rank=32,
        action_expert_alpha_follows_rank=True,
        train_lora_and_vision_only=True,
    )
    with torch.device("meta"):
        model = Pi0(cfg)
    names = {name for name, param in model.named_parameters() if param.requires_grad}
    assert any(name.startswith("img.") for name in names)
    assert any("lora_" in name for name in names)
    assert names == {
        name
        for name, _ in model.named_parameters()
        if name.startswith("img.") or "lora_" in name
    }
