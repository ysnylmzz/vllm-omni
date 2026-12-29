# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend parity tests for TaoMate-R1 FP8."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@torch.inference_mode()
def test_per_channel_linear_matches_dequantized_operands():
    torch_npu = pytest.importorskip("torch_npu")

    from vllm_omni.quantization.factory import build_quant_config
    from vllm_omni.quantization.npu_fp8_per_channel import NPUPerChannelFP8Config, NPUPerChannelFP8Linear

    if not torch.npu.is_available():
        pytest.skip("requires an available NPU")

    layer = torch.nn.Linear(128, 64, device="npu", dtype=torch.bfloat16)
    config = build_quant_config("fp8_per_channel", ignore=["*patch_proj*"])
    assert isinstance(config, NPUPerChannelFP8Config)
    assert config.get_name() == "fp8_per_channel"
    assert config.ignore == ["*patch_proj*"]

    method = NPUPerChannelFP8Linear()
    method.process_weights_after_loading(layer)
    inputs = torch.randn(2, 8, 128, device="npu", dtype=torch.bfloat16)
    actual = method.apply(layer, inputs, layer.bias)
    quant, scale = torch_npu.npu_dynamic_quant(inputs.flatten(0, 1), dst_type=torch.float8_e4m3fn)
    tokens = quant.cpu().float() * scale.cpu().reshape(-1, 1)
    weights = layer.weight.cpu().float() * layer.weight_scale.cpu().reshape(-1, 1)
    expected = (tokens @ weights.T).bfloat16() + layer.bias.cpu()
    torch.testing.assert_close(actual.cpu(), expected.reshape_as(actual), atol=0.02, rtol=0.02)
