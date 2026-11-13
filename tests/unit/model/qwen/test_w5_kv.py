# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# You may obtain a copy of the License at the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.pipeline import PipelineStage
from pypto_serving.model.qwen.w5_kv import W5StageKV


class MemoryCopies:
    def copy_to(self, destination, source, length, *, dst_offset):
        ctypes.memmove(destination + dst_offset, source, length)

    def copy_from(self, destination, source, length, *, src_offset):
        ctypes.memmove(destination, source + src_offset, length)


def make_kv(keys, values):
    stage = PipelineStage(2, 4, 8)
    pool = SimpleNamespace(key_pages=SimpleNamespace(data_ptr=keys.data_ptr()),
                           value_pages=SimpleNamespace(data_ptr=values.data_ptr()))
    runner = SimpleNamespace(pipeline=stage, _kv_caches={"qwen": pool})
    model = SimpleNamespace(runtime=SimpleNamespace(page_size=2, total_kv_pages=3),
                            config=SimpleNamespace(num_key_value_heads=2, head_dim=4, model_id="qwen"))
    return W5StageKV(runner, model, MemoryCopies())


def test_w5_kv_restores_only_live_tokens_across_pages_in_new_worker():
    keys = torch.arange(96, dtype=torch.bfloat16).reshape(2, 6, 8)
    values = -keys
    payload = make_kv(keys, values).snapshot(3)
    assert len(payload) == 2 * (40 + 2 * 3 * 8 * 4)
    recovered_keys, recovered_values = torch.zeros_like(keys), torch.zeros_like(values)
    restarted = make_kv(recovered_keys, recovered_values)
    restarted.restore(payload, 3)
    assert torch.equal(recovered_keys[:, :3], keys[:, :3])
    assert torch.equal(recovered_values[:, :3], values[:, :3])
    assert not torch.any(recovered_keys[:, 3:])
    assert restarted.snapshot(3) == payload


def test_w5_kv_checks_every_layer_header_before_uploading():
    keys = torch.ones((2, 6, 8), dtype=torch.bfloat16)
    payload = make_kv(keys, keys).snapshot(3)
    payload[len(payload) // 2] = 0
    recovered = torch.zeros_like(keys)
    with pytest.raises(ValueError, match="layer header"):
        make_kv(recovered, recovered).restore(payload, 3)
    assert not torch.any(recovered)
