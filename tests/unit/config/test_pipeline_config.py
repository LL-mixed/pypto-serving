# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Pipeline partitions must preserve the whole model and agree across peers."""

from dataclasses import replace
import json

import pytest

from pypto_serving.config.pipeline import PipelineConfig
from pypto_serving.config.parallel import ParallelConfig


def config(**changes):
    values = dict(session="qwen-pp8-test", rendezvous="/work/pp-control", stage_index=0,
                  layer_ranges=tuple((i * 5, (i + 1) * 5) for i in range(8)),
                  num_layers=40, sdk_library="/work/libmem_service_comm.so")
    values.update(changes)
    return PipelineConfig(**values)


def test_eight_stages_cover_the_complete_model_with_one_identity():
    stages = [config(stage_index=i) for i in range(8)]
    assert [layer for stage in stages for layer in range(stage.layer_start, stage.layer_end)] == list(range(40))
    assert all(stage.local_layers == 5 for stage in stages)
    assert len({stage.identity for stage in stages}) == 1
    assert stages[0].is_first and not stages[0].is_last
    assert stages[-1].is_last and not stages[-1].is_first
    assert len({stage.generation for stage in stages}) == 1


@pytest.mark.parametrize("ranges", [
    ((0, 5), (6, 40)), ((0, 6), (5, 40)), ((0, 0), (0, 40)),
    ((1, 40),), ((0, 39),), ((0, 41),), ((0, 5), (5, 4), (4, 40)),
    ((0, 5, 10),), (), tuple((i, i + 1) for i in range(40)), ((False, 40),),
])
def test_rejects_missing_repeated_reversed_or_empty_layers(ranges):
    with pytest.raises(ValueError):
        config(layer_ranges=ranges)


@pytest.mark.parametrize("changes", [
    {"stage_index": -1}, {"stage_index": 8}, {"stage_index": True},
    {"num_layers": 40.0}, {"num_layers": 0}, {"session": "../another-run"},
    {"session": ""}, {"session": "a" * 97}, {"rendezvous": "relative"},
    {"sdk_library": ""}, {"window_bytes": 4097}, {"window_bytes": 0},
    {"timeout_s": float("nan")}, {"timeout_s": float("inf")}, {"timeout_s": 0},
])
def test_rejects_invalid_runtime_coordinates(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_new_session_or_partition_cannot_reuse_the_old_generation():
    base = config()
    assert replace(base, session="next-run").generation != base.generation
    assert replace(base, layer_ranges=((0, 4), (4, 10), *base.layer_ranges[2:])).identity != base.identity
    assert replace(base, rendezvous="/other/mount", stage_index=7).identity == base.identity


def test_loads_a_versioned_configuration_and_rejects_ambiguous_fields(tmp_path):
    base = config()
    filename = tmp_path / "nodeA.json"
    data = {"version": 1, **base.__dict__}
    filename.write_text(json.dumps(data))
    assert PipelineConfig.from_file(filename) == base
    filename.write_text(json.dumps({**data, "transport": "fallback"}))
    with pytest.raises(ValueError, match="unknown"):
        PipelineConfig.from_file(filename)
    filename.write_text('{"version":1,"version":2}')
    with pytest.raises(ValueError, match="duplicate"):
        PipelineConfig.from_file(filename)
    filename.write_text(json.dumps({**data, "version": True}))
    with pytest.raises(ValueError, match="version"):
        PipelineConfig.from_file(filename)


def test_single_stage_preserves_all_layers_and_both_endpoint_roles():
    stage = config(layer_ranges=((0, 40),))
    assert stage.is_first and stage.is_last and stage.local_layers == 40


def test_pipeline_has_one_local_worker_and_preserves_global_stage_count():
    parallel = ParallelConfig(pipeline_parallel_size=8, placement_mode="pipeline", devices=(3,))
    worker = parallel.for_replica((3,))
    assert worker.pipeline_parallel_size == 8
    assert worker.placement_mode == "pipeline"
    assert worker.replica_device_groups == ((3,),)
    assert worker.num_replicas == worker.worker_group_size == 1


@pytest.mark.parametrize("changes", [
    {"data_parallel_size": 2}, {"tensor_parallel_size": 2}, {"expert_parallel_size": 2},
    {"enable_expert_parallel": True}, {"devices": (0, 1)},
])
def test_pipeline_rejects_unsupported_combined_parallelism(changes):
    with pytest.raises(ValueError, match="one local device"):
        ParallelConfig(pipeline_parallel_size=8, placement_mode="pipeline", **changes)
