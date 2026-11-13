# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run owned Qwen layers and hand their activations to the next serving stage."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import replace

import torch

from pypto_serving.config.types import DecodeResult, PrefillResult
from pypto_serving.model.common.runner.buffer_set import StaticDeviceTensor, resolve_l3_arg, shared_empty
from pypto_serving.model.common.runner.l3_dispatch import L3DispatchMixin
from pypto_serving.model.common.runner.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def require_finite(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise RuntimeError(f"pipeline {name} contains non-finite values")


class QwenStageRunner(L3DispatchMixin, ModelRunner):
    def __init__(self, compiled, stage):
        super().__init__()
        self._init_l3_dispatch(stacked=False)
        self.compiled = compiled
        self.pipeline = stage
        self._pages = 0
        model = compiled.model
        capacity, hidden = model.runtime.max_seq_len, model.config.hidden_size
        self.buffers = {
            "tokens": shared_empty((capacity,), torch.int32),
            "seq": shared_empty((1,), torch.int32),
            "chunk": shared_empty((1,), torch.int32),
            "offset": shared_empty((1,), torch.int32),
            "blocks": shared_empty((math.ceil(capacity / model.runtime.page_size),), torch.int32),
            "slots": shared_empty((capacity,), torch.int32),
            "prefill_in": shared_empty((capacity, hidden), torch.bfloat16),
            "prefill_out": shared_empty((capacity, hidden), torch.bfloat16),
            "decode_in": shared_empty((compiled.batch_pad, hidden), torch.float32),
            "decode_out": shared_empty((compiled.batch_pad, hidden), torch.float32),
        }
        if self.pipeline.is_last:
            self.buffers["head_in"] = shared_empty((compiled.batch_pad, hidden), torch.float32)
            self.buffers["logits"] = shared_empty((1, compiled.padded_vocab), torch.float32)
        self.static = {name: StaticDeviceTensor(tensor) for name, tensor in compiled.weights.items()}
        for name in ("rope_cos", "rope_sin", "embedding", "final_norm", "lm_head"):
            value = getattr(compiled, name)
            if value is not None:
                self.static[name] = StaticDeviceTensor(value)

    def _shared_l3_worker(self):
        if self._l3_worker is None:
            from pypto.runtime import DistributedWorker

            self._l3_worker = DistributedWorker([spec.compiled for spec in self.compiled.programs.values()])
        return self._l3_worker

    def init_kv_cache(self, model_id, config, runtime):
        self._configure_l3_rings(runtime)
        worker = self._shared_l3_worker()
        for value in self.static.values():
            resolve_l3_arg(worker, value, self._l3_static_tensors, stacked=False)
        local = replace(config, num_hidden_layers=self.pipeline.local_layers)
        self._pages = ModelRunner.init_kv_cache(self, model_id, local, runtime)
        return self._pages

    def _alloc_kv_cache_tensor(self, shape, dtype):
        # Attention reads complete pages; masked values must not contain NaNs.
        return self._shared_l3_worker().alloc_tensor(shape, dtype, init=torch.zeros(shape, dtype=dtype))

    def _free_kv_cache_tensor(self, tensor):
        self._shared_l3_worker().free_tensor(tensor)

    def prepare_stage(self, model, tokens, seq_len, pages, *, prefill):
        tokens = tokens.reshape(-1)
        count = int(tokens.numel())
        if not 1 <= count <= model.runtime.max_seq_len or not count <= seq_len <= model.runtime.max_seq_len:
            raise ValueError("pipeline token count or sequence length exceeds runtime bounds")
        if torch.any(tokens < 0) or torch.any(tokens >= model.config.vocab_size):
            raise ValueError("pipeline input token is outside the checkpoint vocabulary")
        if not prefill and count != 1:
            raise ValueError("pipeline decode requires exactly one token")
        if len(pages) < math.ceil(seq_len / model.runtime.page_size) or len(pages) > self.buffers["blocks"].numel():
            raise ValueError("pipeline block table does not cover the sequence")
        if any(not 0 <= page < self._pages for page in pages):
            raise ValueError("pipeline block table references an unallocated KV page")
        buffers = self.buffers
        buffers["tokens"][:count].copy_(tokens)
        buffers["seq"].fill_(seq_len)
        buffers["chunk"].fill_(count)
        buffers["offset"].zero_()
        buffers["blocks"].fill_(-1)
        buffers["blocks"][:len(pages)].copy_(torch.tensor(pages, dtype=torch.int32))
        for index, position in enumerate(range(seq_len - count, seq_len)):
            buffers["slots"][index] = pages[position // model.runtime.page_size] * model.runtime.page_size + (
                position % model.runtime.page_size
            )
        return count

    def _stage_input(self, count, hidden, *, prefill):
        target = self.buffers["prefill_in"][:count] if prefill else self.buffers["decode_in"][:1]
        if self.pipeline.is_first:
            embedded = self.buffers["prefill_in"][:count]
            self._run_l3(self.compiled.programs["embed"], self.buffers["tokens"][:count],
                         self.static["embedding"], embedded)
            if not prefill:
                target.copy_(embedded)
        else:
            if hidden is None or hidden.shape != target.shape:
                raise ValueError("incoming hidden state does not match the stage input shape")
            target.copy_(hidden)
        if not prefill:
            self.buffers["decode_in"][1:].copy_(target.expand(self.compiled.batch_pad - 1, -1))
        return target if prefill else self.buffers["decode_in"]

    def _weight_args(self, *names):
        return tuple(self.static["decode_" + name] for name in names)

    def run_stage(self, model, count, hidden, *, prefill):
        """Run one prepared range and return its active hidden rows and optional logits."""
        incoming = self._stage_input(count, hidden, prefill=prefill)
        phase = "prefill" if prefill else "decode"
        b, w = self.buffers, self.static
        cache = self._kv_caches[model.config.model_id]
        projections = self._weight_args("input_rms_weight", "wq", "wk", "wv", "q_norm_weight", "k_norm_weight")
        mlp = self._weight_args("wo", "w_gate", "w_up", "w_down", "post_rms_weight")
        rope = (w["rope_cos"], w["rope_sin"])
        output = b["prefill_out"][:count] if prefill else b["decode_out"]
        if prefill:
            args = (incoming, b["seq"], b["chunk"], b["offset"], *projections, *rope,
                    b["blocks"], b["slots"][:count], cache.key_pages, cache.value_pages, *mlp, output)
        else:
            args = (incoming, *projections, b["seq"], b["blocks"], b["slots"][:1], *rope,
                    cache.key_pages, cache.value_pages, *mlp, output)
        started = time.monotonic()
        self._run_l3(self.compiled.programs[phase], *args)
        local_s = time.monotonic() - started
        active = output if prefill else output[:1]
        require_finite(active, f"{phase} activation")
        logits = None
        if self.pipeline.is_last:
            b["head_in"].copy_(active[-1:].expand(self.compiled.batch_pad, -1))
            self._run_l3(self.compiled.programs["head"], b["head_in"], w["final_norm"], w["lm_head"], b["logits"])
            logits = b["logits"][:, :model.config.vocab_size]
            require_finite(logits, "logits")
        return active, logits, local_s

    def run_prefill(self, model, batch):
        raise NotImplementedError("the stage requires prepared inputs")

    def run_decode(self, model, batch):
        raise NotImplementedError("the stage requires prepared inputs")

    def close(self):
        try:
            if self._l3_worker is not None:
                self.close_kv_cache()
        finally:
            try:
                if self._l3_worker is not None:
                    self._l3_worker.close()
            finally:
                self._reset_l3_dispatch()


class QwenPipelineRunner(QwenStageRunner):
    def __init__(self, compiled, channel):
        super().__init__(compiled, channel.config)
        self.channel = channel
        self._step = 0
        self._feedback_contract = None

    def preflight(self, record):
        stage_bytes = sum(value.numel() * value.element_size() for value in self.compiled.weights.values())
        self.channel.model_ready()
        self._event("stage_ready", layer_start=self.pipeline.layer_start, layer_end=self.pipeline.layer_end,
                    full_model_layers=record.config.num_hidden_layers, layer_weight_bytes=stage_bytes,
                    kv_pages=self._pages, owns_embedding=self.pipeline.is_first, owns_head=self.pipeline.is_last)

    def _event(self, name, **values):
        logger.info("[pipeline] %s", json.dumps({"event": name, "stage": self.pipeline.stage_index,
                                                "step": self._step, **values}, sort_keys=True))

    def _metadata(self, model, batch, *, prefill):
        if len(batch.request_ids) != 1:
            raise ValueError("Qwen pipeline currently accepts one request per stage")
        tokens = batch.token_ids.reshape(-1)
        seq_len = int(batch.seq_lens[0])
        if prefill and (batch.chunk_lens != [tokens.numel()] or batch.chunk_offsets != [0]
                        or batch.chunk_starts != [seq_len - tokens.numel()]):
            raise ValueError("pipeline prefill requires one contiguous prompt chunk")
        pages = batch.kv_allocations[0].page_ids if batch.kv_allocations else batch.block_ids[0]
        count = self.prepare_stage(model, tokens, seq_len, pages, prefill=prefill)
        phase = "prefill" if prefill else "decode"
        frame = {"phase": phase, "step": self._step, "seq_len": seq_len, "tokens": tokens.tolist()}
        contract = hashlib.sha256(json.dumps(frame, sort_keys=True).encode()).hexdigest()
        return count, contract, phase

    def _receive_hidden(self, count, contract, phase):
        if self.pipeline.is_first:
            return None
        target = self.buffers["prefill_in"][:count] if phase == "prefill" else self.buffers["decode_in"][:1]
        payload = self.channel.receive(self.pipeline.stage_index - 1, kind=phase, contract=contract,
                                       count=target.numel() * target.element_size())
        return torch.frombuffer(bytearray(payload), dtype=target.dtype).reshape(target.shape)

    def _forward(self, model, batch, *, prefill):
        started = time.monotonic()
        count, contract, phase = self._metadata(model, batch, prefill=prefill)
        hidden = self._receive_hidden(count, contract, phase)
        active, logits, local_s = self.run_stage(model, count, hidden, prefill=prefill)
        payload = active.view(torch.uint8).numpy().tobytes()
        checksum = hashlib.sha256(payload).hexdigest()
        if not self.pipeline.is_last:
            self.channel.send(payload, kind=phase, contract=contract, readers=(self.pipeline.stage_index + 1,))
        seq_len = int(self.buffers["seq"][0])
        for allocation in batch.kv_allocations:
            allocation.tokens_used = max(allocation.tokens_used, seq_len)
        self._feedback_contract = contract
        self._event("forward_complete", phase=phase, sequence_length=seq_len,
                    dtype=str(active.dtype), bytes=len(payload), sha256=checksum,
                    local_kernel_s=local_s, elapsed_s=time.monotonic() - started)
        self._step += 1
        return logits

    def run_prefill(self, model, batch):
        try:
            return PrefillResult(last_hidden=None, logits=self._forward(model, batch, prefill=True))
        except BaseException as exc:
            self.channel.abort(str(exc))
            raise

    def run_decode(self, model, batch):
        try:
            return DecodeResult(hidden_states=None, logits=self._forward(model, batch, prefill=False))
        except BaseException as exc:
            self.channel.abort(str(exc))
            raise

    def feedback(self, token):
        if self._feedback_contract is None:
            raise RuntimeError("pipeline token feedback has no preceding forward pass")
        result = self.channel.broadcast_token(token, self._feedback_contract)
        self._event("sampled_token", token_id=result)
        self._feedback_contract = None
        return result
