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

"""CPU tests for the OpenPI checkpoint convertors."""

import numpy as np

from rlinf.utils.ckpt_convertor.openpi.jax_to_openpi import (
    _extract_native_lora,
    _lora_paths,
    _unwrap_value_leaves,
    merge_jax_lora,
)


def test_jax_value_wrappers_are_unwrapped():
    kernel = np.zeros((4, 2), dtype=np.float32)
    bias = np.ones(2, dtype=np.float32)
    tree = {
        "PaliGemma": {
            "img": {"pos_embedding": {"value": kernel}},
            "llm": {"layers": {"Dense_0": {"kernel": {"value": kernel}}}},
        },
        "action_in_proj": {"kernel": {"value": kernel}, "bias": {"value": bias}},
    }

    unwrapped = _unwrap_value_leaves(tree)

    assert unwrapped["PaliGemma"]["img"]["pos_embedding"] is kernel
    assert unwrapped["PaliGemma"]["llm"]["layers"]["Dense_0"]["kernel"] is kernel
    assert unwrapped["action_in_proj"]["kernel"] is kernel
    assert unwrapped["action_in_proj"]["bias"] is bias


def test_merge_jax_lora_combines_both_experts_and_scales():
    rng = np.random.default_rng(4)
    layers = {"attn": {}}
    expected = {}
    for suffix in ("", "_1"):
        for name in ("q_einsum", "kv_einsum", "attn_vec_einsum"):
            w = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
            a = rng.normal(size=(2, 3, 4, 2)).astype(np.float32)
            b = rng.normal(size=(2, 3, 2, 5)).astype(np.float32)
            layers["attn"][name + suffix] = {"w": w, "lora_a": a, "lora_b": b}
            right = b.sum(axis=1)[:, None] if name == "attn_vec_einsum" else b
            expected[("attn", name + suffix)] = w.copy() + (a @ right) * (
                3 if suffix else 2
            )
        mlp = layers["mlp" + suffix] = {}
        for name in ("gating_einsum", "linear"):
            w = rng.normal(size=(2, 3, 4, 5)).astype(np.float32)
            a = rng.normal(size=(2, 3, 4, 2)).astype(np.float32)
            b = rng.normal(size=(2, 3, 2, 5)).astype(np.float32)
            mlp[name], mlp[name + "_lora_a"], mlp[name + "_lora_b"] = w, a, b
            expected[("mlp" + suffix, name)] = w.copy() + (a @ b) * (4 if suffix else 2)
    params = {"PaliGemma": {"llm": {"layers": layers}}}
    merge_jax_lora(params, language_alpha=4, action_alphas={"attn": 6, "ffn": 8})
    for (branch, name), value in expected.items():
        actual = layers[branch][name]
        np.testing.assert_allclose(actual["w"] if branch == "attn" else actual, value)
    assert not _lora_paths(params)


def test_attention_output_lora_merge_matches_jax_contractions():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 4, 3, 5))
    a = rng.normal(size=(3, 5, 2))
    b = rng.normal(size=(3, 2, 7))
    separate = np.einsum("btl,nld->btd", np.einsum("btnh,nhl->btl", x, a), b)
    merged = np.einsum("btnh,nhd->btd", x, a @ b.sum(axis=0))
    np.testing.assert_allclose(merged, separate, atol=1e-12)


def test_keep_lora_preserves_heads_and_separates_kv():
    rng = np.random.default_rng(5)
    layers = {"attn": {}}
    for suffix, rank in (("", 16), ("_1", 4)):
        for name, dims in (
            ("q_einsum", (2,)),
            ("kv_einsum", (2, 1)),
            ("attn_vec_einsum", (2,)),
        ):
            layers["attn"][name + suffix] = {
                "w": rng.normal(size=(2, *dims, 3, 5)),
                "lora_a": rng.normal(size=(2, *dims, 3, rank)),
                "lora_b": rng.normal(size=(2, *dims, rank, 5)),
            }
        mlp = layers["mlp" + suffix] = {}
        for name, dims in (("gating_einsum", (2,)), ("linear", ())):
            mlp[name] = rng.normal(size=(2, *dims, 3, 5))
            mlp[name + "_lora_a"] = rng.normal(size=(2, *dims, 3, rank))
            mlp[name + "_lora_b"] = rng.normal(size=(2, *dims, rank, 5))

    kv = layers["attn"]["kv_einsum_1"]["lora_a"].copy()
    out = layers["attn"]["attn_vec_einsum"]["lora_b"].copy()
    gate = layers["mlp_1"]["gating_einsum_lora_b"].copy()
    base = layers["mlp_1"]["gating_einsum"].copy()
    state, config = _extract_native_lora(layers, 16, {"attn": 8, "ffn": 12})
    assert not _lora_paths(layers)
    assert config["action_expert_attn_rank"] == 4
    assert len(state) == 68
    np.testing.assert_array_equal(layers["mlp_1"]["gating_einsum"], base)
    np.testing.assert_array_equal(state["llm.layers.1.attn.k_proj.1.lora_a"], kv[1, 0])
    np.testing.assert_array_equal(state["llm.layers.1.attn.v_proj.1.lora_a"], kv[1, 1])
    np.testing.assert_array_equal(state["llm.layers.1.attn.o_proj.0.lora_b"], out[1])
    np.testing.assert_array_equal(state["llm.layers.0.mlps.1.w_gating_lora_b"], gate[0])
    assert state["llm.layers.0.mlps.1.lora_scale"].item() == 3
    assert state["llm.layers.1.attn.k_proj.1.lora_scale"].item() == 2
