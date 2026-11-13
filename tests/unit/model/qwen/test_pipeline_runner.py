# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from types import SimpleNamespace

import pytest
import torch

from pypto_serving.config.pipeline import PipelineConfig
from pypto_serving.config.types import ModelConfig, PrefillBatch, RuntimeConfig
from pypto_serving.model.qwen.pipeline_runner import QwenPipelineRunner, require_finite


def runner():
    stage = PipelineConfig(session="test", rendezvous="/unused", stage_index=3,
                           layer_ranges=tuple((i * 5, (i + 1) * 5) for i in range(8)),
                           num_layers=40, sdk_library="/unused")
    model = SimpleNamespace(
        runtime=RuntimeConfig(max_seq_len=16, page_size=4, total_kv_pages=8),
        config=ModelConfig(model_id="test", architecture="Qwen3ForCausalLM", vocab_size=16,
                           hidden_size=8, intermediate_size=16, num_hidden_layers=40,
                           num_attention_heads=2, num_key_value_heads=2, head_dim=4,
                           max_position_embeddings=16, rms_norm_eps=1e-6, rope_theta=10000,
                           bos_token_id=0, eos_token_id=1, pad_token_id=0, torch_dtype="bfloat16"),
    )
    compiled = SimpleNamespace(model=model, weights={}, rope_cos=None, rope_sin=None,
                               embedding=None, final_norm=None, lm_head=None, batch_pad=16)
    result = QwenPipelineRunner(compiled, SimpleNamespace(config=stage))
    result._pages = 8
    return result, model


def batch():
    return PrefillBatch(request_ids=["local-request-id"], token_ids=torch.tensor([1, 2, 3]),
                        input_embeddings=None, seq_lens=[7], chunk_lens=[3], chunk_offsets=[0],
                        chunk_starts=[4], block_ids=[[5, 2]])


def test_metadata_uses_physical_pages_and_absolute_chunk_positions():
    run, model = runner()
    current = batch()
    count, contract, phase = run._metadata(model, current, prefill=True)
    assert count == 3 and phase == "prefill"
    assert run.buffers["slots"][:3].tolist() == [8, 9, 10]
    assert run.buffers["blocks"].tolist() == [5, 2, -1, -1]
    current.request_ids = ["different-local-id"]
    assert run._metadata(model, current, prefill=True)[1] == contract
    current.token_ids[0] = 4
    assert run._metadata(model, current, prefill=True)[1] != contract


@pytest.mark.parametrize("change", ["count", "offset", "pages", "vocab"])
def test_metadata_rejects_bad_inputs_before_dispatch(change):
    run, model = runner()
    current = batch()
    if change == "count":
        current.chunk_lens = [2]
    elif change == "offset":
        current.chunk_starts = [0]
    elif change == "pages":
        current.block_ids = [[5, 8]]
    else:
        current.token_ids[0] = 16
    with pytest.raises(ValueError):
        run._metadata(model, current, prefill=True)


def test_decode_boundary_preserves_fp32_values_not_representable_in_bf16():
    run, _ = runner()
    values = torch.tensor([[1.0001, -2.003, 0.000013, 123.45, 4.001, 8.012, 9.13, -0.0002]])
    assert not torch.equal(values, values.bfloat16().float())
    payload = values.view(torch.uint8).numpy().tobytes()
    run.channel.receive = lambda *args, **kwargs: payload
    hidden = run._receive_hidden(1, "decode-step-0", "decode")
    result = run._stage_input(1, hidden, prefill=False)
    assert result.dtype == torch.float32
    assert torch.equal(result, values.expand(16, -1))


def test_token_feedback_consumes_the_forward_contract_once():
    run, _ = runner()
    observed = []
    run.channel.broadcast_token = lambda token, contract: observed.append((token, contract)) or 42
    with pytest.raises(RuntimeError, match="preceding forward"):
        run.feedback(None)
    run._feedback_contract = "real-forward-contract"
    assert run.feedback(None) == 42
    assert observed == [(None, "real-forward-contract")]
    with pytest.raises(RuntimeError, match="preceding forward"):
        run.feedback(None)


def test_stage_allocates_only_five_layers_of_kv_without_changing_full_model_config():
    run, model = runner()
    allocations = []

    def allocate(shape, dtype, *, init):
        assert init.shape == shape and init.dtype == dtype
        assert torch.count_nonzero(init) == 0
        allocations.append((shape, dtype))
        return SimpleNamespace(shape=shape, dtype=dtype)

    run._l3_worker = SimpleNamespace(alloc_tensor=allocate)
    assert run.init_kv_cache("test", model.config, model.runtime) == 8
    assert allocations == [((5 * 8 * 2 * 4, 4), torch.bfloat16)] * 2
    assert model.config.num_hidden_layers == 40


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_invalid_kernel_values_cannot_be_published_as_activations_or_sampled(value):
    with pytest.raises(RuntimeError, match="non-finite"):
        require_finite(torch.tensor([0.0, value]), "logits")
    require_finite(torch.tensor([0.0, -2.5, 0.00001]), "activation")
