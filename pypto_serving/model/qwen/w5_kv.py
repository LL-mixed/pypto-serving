# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Convert W5 per-layer KV objects to and from the Qwen paged kernel layout."""

from __future__ import annotations

from struct import Struct

import torch


_LAYER = Struct("<5Q")


class W5StageKV:
    def __init__(self, runner, model, worker):
        self.worker = worker
        self.stage = runner.pipeline
        self.page_size = model.runtime.page_size
        self.pages = model.runtime.total_kv_pages
        self.heads = model.config.num_key_value_heads
        self.head_dim = model.config.head_dim
        pool = runner._kv_caches[model.config.model_id]
        self.tensors = (pool.key_pages, pool.value_pages)

    def _copy(self, tensor, rows, layer, *, upload):
        offset = layer * self.pages * self.page_size * self.heads * self.head_dim * rows.element_size()
        nbytes = rows.numel() * rows.element_size()
        if upload:
            self.worker.copy_to(tensor.data_ptr, rows.data_ptr(), nbytes, dst_offset=offset)
        else:
            self.worker.copy_from(rows.data_ptr(), tensor.data_ptr, nbytes, src_offset=offset)

    def restore(self, payload: bytearray, tokens: int) -> None:
        width = self.heads * self.head_dim
        value_bytes = tokens * width * 4
        layer_bytes = _LAYER.size + 2 * value_bytes
        if not tokens or len(payload) != self.stage.local_layers * layer_bytes:
            raise ValueError("W5 KV object size does not match stage and sequence")
        for layer in range(self.stage.local_layers):
            expected = (self.stage.layer_start + layer, tokens, tokens, tokens, width)
            if _LAYER.unpack_from(payload, layer * layer_bytes) != expected:
                raise ValueError("W5 KV layer header does not match stage and sequence")
        for layer in range(self.stage.local_layers):
            offset = layer * layer_bytes + _LAYER.size
            for stream, tensor in enumerate(self.tensors):
                values = torch.frombuffer(payload, dtype=torch.float32, count=tokens * width,
                                          offset=offset + stream * value_bytes)
                self._copy(tensor, values.bfloat16(), layer, upload=True)

    def snapshot(self, tokens: int) -> bytearray:
        width = self.heads * self.head_dim
        values = torch.empty((tokens, width), dtype=torch.bfloat16)
        payload = bytearray()
        for layer in range(self.stage.local_layers):
            payload.extend(_LAYER.pack(self.stage.layer_start + layer, tokens, tokens, tokens, width))
            for tensor in self.tensors:
                self._copy(tensor, values, layer, upload=False)
                payload.extend(values.float().numpy().tobytes())
        return payload
