# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# You may obtain a copy of the License at the root of the software repository.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run a Qwen3-14B range on behalf of a local W5 guest scheduler."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import socket
import struct
import time
from pathlib import Path

import torch

from pypto_serving.config.pipeline import PipelineStage
from pypto_serving.config.types import ModelRecord, RuntimeConfig
from pypto_serving.model.model_loader import ModelLoader
from pypto_serving.model.qwen.pipeline_executor import Qwen314BStageExecutor
from pypto_serving.model.qwen.w5_kv import W5StageKV


_REQUEST = struct.Struct("<8Q")
_REPLY = struct.Struct("<5Q")
_CANDIDATE = struct.Struct("<QQQ16sQ")
_READY = b"W5PYPTO1"
logger = logging.getLogger(__name__)


def _read(stream, size):
    payload = bytearray(size)
    if stream.readinto(payload) != size:
        raise EOFError("incomplete W5 worker frame")
    return payload


def _checksum(data, seed):
    for byte in data:
        seed = ((seed ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return seed


def _terminal(logits, tokenizer):
    if logits is None:
        return b"", 0
    scores = logits[0]
    token_ids = torch.argsort(scores, descending=True, stable=True)[:4].tolist()
    result = bytearray()
    for token in token_ids:
        piece = tokenizer.decode([token], skip_special_tokens=False).encode()
        bits = struct.unpack("<I", struct.pack("<f", scores[token].item()))[0]
        checksum = _checksum(piece, 0xCBF29CE484222325 ^ token) ^ (len(piece) << 17)
        result.extend(_CANDIDATE.pack(token, bits, len(piece), piece[:16], checksum))
    return result, _checksum(scores.numpy().tobytes(), 0xCBF29CE484222325)


def _serve(stream, runner, record, stage):
    model = record.runtime_model
    kv = W5StageKV(runner, model, runner._shared_l3_worker())
    stream.write(_READY)
    stream.flush()
    while header := stream.read(_REQUEST.size):
        started = time.monotonic()
        request, step, length, token_count, incoming_bytes, kv_bytes, hidden_bytes, reserved = _REQUEST.unpack(header)
        count = length if step == 0 else 1
        past = length - count
        row_bytes = record.config.hidden_size * 2
        expected_kv = stage.local_layers * (40 + past * record.config.num_key_value_heads * record.config.head_dim * 8)
        if (reserved or not request or not 1 <= length <= record.runtime.max_seq_len or step >= length
                or token_count != (count if stage.is_first else 0)
                or incoming_bytes != (0 if stage.is_first else hidden_bytes)
                or hidden_bytes % row_bytes or hidden_bytes < count * row_bytes
                or hidden_bytes > record.runtime.max_seq_len * row_bytes
                or kv_bytes != (expected_kv if past else 0)):
            raise ValueError("invalid W5 worker request geometry")
        ids = struct.unpack(f"<{token_count}I", _read(stream, token_count * 4))
        hidden = _read(stream, incoming_bytes)
        previous_kv = _read(stream, kv_bytes)
        pages = list(range(math.ceil(length / record.runtime.page_size)))
        runner.prepare_stage(model, torch.tensor(ids or [0] * count, dtype=torch.int32), length, pages,
                             prefill=step == 0)
        if past:
            kv.restore(previous_kv, past)
            logger.info("kv_restored pid=%d request=%d step=%d tokens=%d bytes=%d sha256=%s",
                        os.getpid(), request, step, past, kv_bytes, hashlib.sha256(previous_kv).hexdigest())
        incoming = None if not hidden else torch.frombuffer(hidden, dtype=torch.float16,
                                                             count=count * record.config.hidden_size).reshape(count, -1)
        active, logits, kernel_s = runner.run_stage(model, count, incoming, prefill=step == 0)
        encoded = active.to(torch.float16)
        padding = hidden_bytes // row_bytes - count
        output = encoded.numpy().tobytes() + encoded[-1].numpy().tobytes() * padding
        next_kv = kv.snapshot(length)
        terminal, logits_checksum = _terminal(logits, record.tokenizer)
        stream.write(_REPLY.pack(0, len(output), len(next_kv), len(terminal), logits_checksum))
        for payload in (output, next_kv, terminal):
            stream.write(payload)
        stream.flush()
        logger.info("stage_complete pid=%d request=%d step=%d layers=%d:%d kv_bytes=%d kv_sha256=%s "
                    "kernel_s=%.6f elapsed_s=%.6f", os.getpid(), request, step, stage.layer_start, stage.layer_end,
                    len(next_kv), hashlib.sha256(next_kv).hexdigest(), kernel_s, time.monotonic() - started)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--layer-start", type=int, required=True)
    parser.add_argument("--layer-end", type=int, required=True)
    parser.add_argument("--fd", type=int, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[w5_pypto] %(message)s")
    config = json.loads(args.config.read_text())
    max_seq_len = config["max_seq_len"]
    if type(max_seq_len) is not int or max_seq_len < 1:
        parser.error("max_seq_len must be a positive integer")
    runtime = RuntimeConfig(page_size=128, max_seq_len=max_seq_len,
                            total_kv_pages=math.ceil(max_seq_len / 128),
                            ring_heap=config.get("ring_heap"), ring_task_window=config.get("ring_task_window"),
                            ring_dep_pool=config.get("ring_dep_pool"))
    stage = PipelineStage(args.layer_start, args.layer_end, 40)
    with socket.socket(fileno=args.fd) as connection, connection.makefile("rwb") as stream:
        executor = Qwen314BStageExecutor(stage=stage)
        try:
            loaded = ModelLoader().load("qwen3-14b", config["model"], runtime, pipeline=stage)
            record = ModelRecord(loaded.config, runtime, loaded.tokenizer, loaded.layer_specs, loaded.runtime_model)
            executor.register_model(loaded.model_id, record)
            logger.info("ready pid=%d layers=%d:%d", os.getpid(), stage.layer_start, stage.layer_end)
            _serve(stream, executor._runners[loaded.model_id], record, stage)
        finally:
            executor.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
