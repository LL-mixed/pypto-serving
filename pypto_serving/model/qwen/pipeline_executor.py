# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One complete Qwen checkpoint partitioned across serving processes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from pypto_serving.config.pipeline import PipelineConfig, PipelineStage
from pypto_serving.config.types import RuntimeModel
from pypto_serving.model.common.executor.utils import rope_tables, round_up
from pypto_serving.model.qwen.npu_executor import (
    Qwen314BPyptoExecutor, _find_pypto_lib_qwen14b_dir, _load_pypto_lib_qwen14b_module,
)
from pypto_serving.serving.server.pipeline_channel import PipelineChannel


@dataclass
class PipelineKernels:
    programs: dict
    weights: dict[str, torch.Tensor]
    rope_cos: torch.Tensor
    rope_sin: torch.Tensor
    embedding: torch.Tensor | None
    final_norm: torch.Tensor | None
    lm_head: torch.Tensor | None
    model: RuntimeModel
    padded_vocab: int
    batch_pad: int


class Qwen314BStageExecutor(Qwen314BPyptoExecutor):
    """Compile and register one local range of the complete checkpoint."""

    def __init__(self, *args, stage: PipelineStage | PipelineConfig, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage = stage

    @property
    def supports_device_sampling(self) -> bool:
        return False

    @property
    def device_topk_sampling_k(self) -> int:
        return 0

    def _compile_model(self, model: RuntimeModel) -> PipelineKernels:
        self._validate_stage_model(model)
        return self._compile_stage(model)

    def _validate_stage_model(self, model: RuntimeModel) -> None:
        if self._platform != "a2a3sim":
            raise ValueError("Qwen pipeline currently requires the a2a3sim platform")
        self._validate_supported_shape(model)
        if model.extra.get("pipeline") != self.stage:
            raise ValueError("pipeline executor and checkpoint loader disagree on stage ownership")
        if len(self._device_ids) != 1 or model.runtime.max_batch_size != 1:
            raise ValueError("Qwen pipeline requires one local worker and one request")
        if model.runtime.total_kv_pages is None:
            raise ValueError("Qwen pipeline requires an explicit --total-kv-pages budget")
        if model.config.num_hidden_layers != 40:
            raise ValueError("Qwen3-14B pipeline requires the complete 40-layer checkpoint")

    def _compile_stage(self, model: RuntimeModel) -> PipelineKernels:
        directory = _find_pypto_lib_qwen14b_dir()
        prefill = _load_pypto_lib_qwen14b_module("prefill_pipeline", directory)
        decode = _load_pypto_lib_qwen14b_module("decode_pipeline", directory)
        io = _load_pypto_lib_qwen14b_module("pipeline_io", directory)
        if model.runtime.max_seq_len > int(getattr(io.M, "max_seq")):
            raise ValueError("pipeline context exceeds the Qwen kernel's supported sequence length")
        programs = {
            "prefill": self._compile_jit_fwd_callable("pipeline_prefill", prefill.prefill_pipeline_host),
            "decode": self._compile_jit_fwd_callable("pipeline_decode", decode.decode_pipeline_host),
        }
        embedding = final_norm = lm_head = None
        padded_vocab = round_up(model.config.vocab_size, 512)
        if padded_vocab != io.VOCAB:
            raise ValueError("checkpoint vocabulary does not match the Qwen3-14B kernels")
        if self.stage.is_first:
            programs["embed"] = self._compile_jit_fwd_callable("pipeline_embed", io.pipeline_embed_host)
            embedding = self._pad_weight(model.embed_tokens, padded_vocab)
        if self.stage.is_last:
            programs["head"] = self._compile_jit_fwd_callable("pipeline_head", io.pipeline_head_host)
            lm_head = self._pad_weight(model.lm_head, padded_vocab)
            final_norm = self._shared_tensor(model.final_norm_weight.reshape(1, -1).float().contiguous())
        rope_cos, rope_sin = rope_tables(model.runtime.max_seq_len, model.config.head_dim, model.config.rope_theta)
        return PipelineKernels(programs, self._stage_stacked_decode_weights(model),
                               self._shared_tensor(rope_cos), self._shared_tensor(rope_sin),
                               embedding, final_norm, lm_head, model, padded_vocab, io.BATCH_PAD)

    @classmethod
    def _pad_weight(cls, weight: torch.Tensor, rows: int) -> torch.Tensor:
        result = torch.empty((rows, weight.shape[1]), dtype=torch.bfloat16).share_memory_()
        result[:weight.shape[0]].copy_(weight)
        result[weight.shape[0]:].zero_()
        return result

    def _create_runner(self, model_id: str, compiled: PipelineKernels):
        from pypto_serving.model.qwen.pipeline_runner import QwenStageRunner

        return QwenStageRunner(compiled, self.stage)


class Qwen314BPipelineExecutor(Qwen314BStageExecutor):
    """Offline pipeline with its own Memory Service channel and token feedback."""

    def __init__(self, *args, pipeline_config: str, pipeline_request: str, **kwargs):
        config = PipelineConfig.from_file(pipeline_config)
        super().__init__(*args, stage=config, **kwargs)
        self.pipeline_config = config
        self.pipeline_request = pipeline_request
        self.channel = PipelineChannel(config)
        self._initializing_runner = None

    def register_model(self, model_id, record):
        try:
            return super().register_model(model_id, record)
        except BaseException as exc:
            self.channel.abort(str(exc))
            if self._initializing_runner is not None:
                self._initializing_runner.close()
            raise
        finally:
            self._initializing_runner = None

    def _compile_model(self, model: RuntimeModel) -> PipelineKernels:
        self._validate_stage_model(model)
        directory = Path(model.extra["model_dir"])
        identity = hashlib.sha256((directory / "config.json").read_bytes())
        identity.update(json.dumps(model.extra["weight_map"], sort_keys=True).encode())
        identity.update(json.dumps(asdict(model.runtime), sort_keys=True).encode())
        identity.update(self.pipeline_request.encode())
        self.channel.connect(identity.hexdigest())
        return self._compile_stage(model)

    def _create_runner(self, model_id: str, compiled: PipelineKernels):
        from pypto_serving.model.qwen.pipeline_runner import QwenPipelineRunner

        self._initializing_runner = QwenPipelineRunner(compiled, self.channel)
        return self._initializing_runner

    def pipeline_feedback(self, token: int | None) -> int:
        if len(self._runners) != 1:
            raise RuntimeError("pipeline feedback requires one registered model")
        return next(iter(self._runners.values())).feedback(token)

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.channel.close()
