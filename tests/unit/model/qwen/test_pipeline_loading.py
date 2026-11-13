# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Each stage loads only its owned layers and global endpoint weights."""

import json
from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.pipeline import PipelineConfig
from pypto_serving.config.types import RuntimeConfig
from pypto_serving.model import model_loader


@pytest.mark.parametrize("stage", [0, 3, 7])
@pytest.mark.parametrize("tied", [False, True])
def test_loader_keeps_full_model_metadata_but_only_owned_globals(tmp_path, monkeypatch, stage, tied):
    data = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 8, "intermediate_size": 16,
            "num_attention_heads": 2, "num_hidden_layers": 40, "vocab_size": 16,
            "max_position_embeddings": 128}
    (tmp_path / "config.json").write_text(json.dumps(data))
    monkeypatch.setattr(model_loader, "load_tokenizer", lambda *a, **kw: SimpleNamespace(
        bos_token_id=0, eos_token_id=1, pad_token_id=0,
    ))
    tensors = {"model.embed_tokens.weight": torch.ones(16, 8), "model.norm.weight": torch.ones(8)}
    if not tied:
        tensors["lm_head.weight"] = torch.full((16, 8), 2.0)
    monkeypatch.setattr(model_loader, "_load_safetensors_weight_map", lambda _: dict.fromkeys(tensors, "a"))
    reads = []

    def subset(path, weight_map, names):
        reads.extend(name for name in names if name in weight_map)
        return {name: tensors[name] for name in names if name in weight_map}

    monkeypatch.setattr(model_loader, "_load_safetensors_subset", subset)
    pipeline = PipelineConfig(session="unit", rendezvous=str(tmp_path), stage_index=stage,
                              layer_ranges=tuple((i * 5, (i + 1) * 5) for i in range(8)),
                              num_layers=40, sdk_library="/unused")
    result = model_loader.HuggingFaceDirectoryLoader().load(model_loader.ModelLoadRequest(
        "model", str(tmp_path), runtime_config=RuntimeConfig(), loader_options={"pipeline": pipeline},
    ))
    assert result.config.num_hidden_layers == 40
    assert len(result.layer_specs) == 40
    model = result.runtime_model
    assert model.extra["pipeline"].local_layers == 5
    assert bool(model.embed_tokens.numel()) == (stage == 0)
    assert bool(model.final_norm_weight.numel()) == (stage == 7)
    assert bool(model.lm_head.numel()) == (stage == 7)
    if stage == 3:
        assert reads == []
    elif stage == 0:
        assert reads == ["model.embed_tokens.weight"]
    else:
        assert set(reads) == {"model.norm.weight", "model.embed_tokens.weight" if tied else "lm_head.weight"}
        assert torch.all(model.lm_head == (1 if tied else 2))
