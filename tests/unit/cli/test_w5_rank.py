# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from unittest.mock import Mock

from pypto_serving.cli import main as cli
from pypto_serving.cli import w5_rank


def test_w5_cli_preserves_rank_across_compute_worker_restart(monkeypatch, tmp_path):
    config = tmp_path / "w5-worker.json"
    config.write_text('{"max_seq_len": 4}')
    monkeypatch.setenv("SIM_W5_PYPTO_CONFIG", str(config))
    monkeypatch.setenv("SIM_LLM_INFER_PROMPT_TOKEN_IDS", "81378,37585,374")
    monkeypatch.setenv("SIM_QWEN3_GUEST_DECODE_STEPS", "2")
    monkeypatch.setenv("SIM_W5_PYPTO_RESTART_AFTER_PREFILL", "1")
    lib = Mock()

    def open_rank(out):
        out._obj.value = 42
        return 0

    lib.w5_pypto_rank_open.side_effect = open_rank
    for operation in ("step", "finish", "close"):
        getattr(lib, f"w5_pypto_rank_{operation}").return_value = 0
    monkeypatch.setattr(w5_rank, "_load_library", lambda _: lib)
    assert cli.main(["w5-rank", "--library", "/tmp/libw5_pypto_rank.so"]) == 0
    assert [call[0] for call in lib.mock_calls] == [
        "w5_pypto_rank_open", "w5_pypto_rank_step", "w5_pypto_rank_restart_worker",
        "w5_pypto_rank_step", "w5_pypto_rank_finish", "w5_pypto_rank_close",
    ]
    first, second = lib.w5_pypto_rank_step.call_args_list
    assert first.args[0] is second.args[0]
    assert [first.args[1], second.args[1]] == [0, 1]
    assert list(second.args[2]) == [81378, 37585, 374]


def test_w5_step_failure_closes_rank_and_skips_request_finish(monkeypatch, tmp_path):
    config = tmp_path / "w5-worker.json"
    config.write_text('{"max_seq_len": 128}')
    monkeypatch.setenv("SIM_W5_PYPTO_CONFIG", str(config))
    monkeypatch.setenv("SIM_LLM_INFER_PROMPT_TOKEN_IDS", "81378")
    monkeypatch.setenv("SIM_QWEN3_GUEST_DECODE_STEPS", "2")
    lib = Mock()

    def open_rank(out):
        out._obj.value = 42
        return 0

    lib.w5_pypto_rank_open.side_effect = open_rank
    lib.w5_pypto_rank_step.return_value = -5
    lib.w5_pypto_rank_close.return_value = 0
    monkeypatch.setattr(w5_rank, "_load_library", lambda _: lib)
    assert cli.main(["w5-rank", "--library", "/tmp/libw5_pypto_rank.so"]) == 1
    lib.w5_pypto_rank_step.assert_called_once()
    lib.w5_pypto_rank_finish.assert_not_called()
    lib.w5_pypto_rank_close.assert_called_once()
