# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Run one Qwen3-14B rank using the W5 Memory Service object protocol."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import sys
from pathlib import Path


def _check(operation: str, rc: int) -> None:
    if rc:
        raise RuntimeError(f"{operation} failed ({rc})")


def _load_library(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path.resolve()))
    lib.w5_pypto_rank_open.argtypes = [ct.POINTER(ct.c_void_p)]
    lib.w5_pypto_rank_close.argtypes = [ct.POINTER(ct.c_void_p)]
    lib.w5_pypto_rank_step.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_uint32), ct.c_size_t]
    lib.w5_pypto_rank_finish.argtypes = [ct.c_void_p]
    lib.w5_pypto_rank_restart_worker.argtypes = [ct.c_void_p]
    lib.w5_pypto_rank_restart_worker.restype = None
    return lib


def _run(lib: ct.CDLL, prompt: list[int], steps: int, *, restart: bool) -> None:
    handle = ct.c_void_p()
    tokens = (ct.c_uint32 * len(prompt))(*prompt)
    try:
        _check("open rank", lib.w5_pypto_rank_open(ct.byref(handle)))
        for step in range(steps):
            print(f"[w5_rank] step_begin pid={os.getpid()} step={step}", flush=True)
            _check(f"step {step}", lib.w5_pypto_rank_step(handle, step, tokens, len(prompt)))
            if step == 0 and steps > 1 and restart:
                lib.w5_pypto_rank_restart_worker(handle)
            if step + 1 == steps:
                _check("finish request", lib.w5_pypto_rank_finish(handle))
            print("[w4_guest] pass", flush=True)
    finally:
        if handle:
            rc = lib.w5_pypto_rank_close(ct.byref(handle))
            if rc and sys.exc_info()[0] is not None:
                print(f"[w4_guest] managed runtime cleanup retained rc={rc}", file=sys.stderr, flush=True)
            else:
                _check("close rank", rc)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pypto-serving w5-rank", description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Path to libw5_pypto_rank.so.")
    args = parser.parse_args(argv)
    try:
        config = json.loads(Path(os.environ["SIM_W5_PYPTO_CONFIG"]).read_text())
        max_length = config["max_seq_len"]
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_seq_len must be a positive integer")
        token_csv = os.environ.get("SIM_LLM_INFER_PROMPT_TOKEN_IDS") or os.environ["SIM_QWEN3_GUEST_PROMPT_TOKEN_IDS"]
        prompt = [int(token) for token in token_csv.split(",")]
        steps = int(os.environ.get("SIM_QWEN3_GUEST_DECODE_STEPS", "1"))
        if any(not 0 <= token < 2**32 for token in prompt):
            raise ValueError("prompt token IDs must fit uint32")
        if steps < 1 or len(prompt) + steps - 1 > max_length:
            raise ValueError("decode steps and prompt length exceed the worker context or are invalid")
        if int(os.environ.get("SIM_QWEN3_GUEST_DECODE_STEP", "0")):
            raise ValueError("start a W5 request at step 0")
        print(f"[w5_rank] start pid={os.getpid()} role={os.environ.get('LINQU_UB_ROLE', '')}", flush=True)
        _run(_load_library(args.library), prompt, steps,
             restart=os.environ.get("SIM_W5_PYPTO_RESTART_AFTER_PREFILL") == "1")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"[w4_guest] fail W5 PyPTO rank: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0
