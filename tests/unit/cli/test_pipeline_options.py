# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json

import pytest

from pypto_serving.cli.main import build_parser, build_serving_engine_config


def arguments(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 40}))
    config = tmp_path / "nodeD.json"
    config.write_text(json.dumps({
        "version": 1, "session": "test", "rendezvous": str(tmp_path), "stage_index": 3,
        "layer_ranges": [[i * 5, (i + 1) * 5] for i in range(8)], "num_layers": 40,
        "sdk_library": "/unused/libmem_service_comm.so",
    }))
    return ["--model", str(tmp_path), "--pipeline-config", str(config), "--platform", "a2a3sim",
            "--device", "0", "--prompt", "Huawei is", "--max-num-seqs", "1", "--total-kv-pages", "8",
            "--generate-config", '{"temperature":0,"max_new_tokens":2,"min_tokens":2}']


def test_pipeline_cli_preserves_eight_stages_with_one_local_worker(tmp_path):
    config = build_serving_engine_config(build_parser().parse_args(arguments(tmp_path)))
    assert config.executor_cls == "PyptoQwen14BPipelineExecutor"
    assert config.parallel_config.pipeline_parallel_size == 8
    assert config.parallel_config.placement_mode == "pipeline"
    assert config.worker_device_ids() == (0,)
    assert not config.resolve_async_scheduling()
    assert not config.enable_prefix_cache
    assert config.sampling_capabilities().honor_min_tokens
    request = json.loads(config.executor_kwargs["pipeline_request"])
    assert request["prompt"] == ["Huawei is"]
    assert request["generation"]["max_new_tokens"] == 2


@pytest.mark.parametrize("extra,match", [
    (["--pp", "4"], "stage count"), (["--dp", "2"], "one local device"),
    (["--tp", "2"], "one local device"), (["--devices", "0,1"], "one local device"),
    (["--ep", "8"], "one local device"), (["--max-num-seqs", "2"], "one request"),
    (["--platform", "a2a3"], "simulation"),
    (["--platform", "a5sim"], "simulation"),
    (["--generate-config", '{"temperature":0.5}'], "temperature=0"),
])
def test_pipeline_rejects_unsupported_modes_before_startup(tmp_path, extra, match):
    with pytest.raises(ValueError, match=match):
        build_serving_engine_config(build_parser().parse_args(arguments(tmp_path) + extra))


def test_pipeline_rejects_missing_stage_config_and_reduced_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="requires --pipeline-config"):
        build_serving_engine_config(build_parser().parse_args(["--model", str(tmp_path), "--pp", "8"]))
    args = arguments(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 5}))
    with pytest.raises(ValueError, match="complete 40-layer"):
        build_serving_engine_config(build_parser().parse_args(args))
