# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Transport failures must not acknowledge corrupt frames or reuse live windows."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import struct
import threading

import pytest

from pypto_serving.config.pipeline import PipelineConfig
from pypto_serving.serving.server.pipeline_channel import PipelineChannel, _PAYLOAD, _READY


class Windows:
    def __init__(self, size, capacity):
        self.data = [bytearray(capacity) for _ in range(size)]
        self.lock = threading.Lock()
        self.closed = []

    def endpoint(self, rank):
        owner = self

        class Endpoint:
            def prepare(self):
                return str(rank)

            def connect(self, descriptors):
                assert descriptors == [str(index) for index in range(len(owner.data))]

            def atomic(self, peer, offset, value=0):
                with owner.lock:
                    previous = struct.unpack_from("<I", owner.data[peer], offset)[0]
                    struct.pack_into("<I", owner.data[peer], offset, previous + value)
                    return previous

            def write(self, offset, value):
                owner.data[rank][offset:offset + len(value)] = value

            def read(self, peer, offset, count):
                return bytes(owner.data[peer][offset:offset + count])

            def close(self):
                owner.closed.append(rank)

        return Endpoint()


def channels(tmp_path, size=2, timeout=1):
    config = PipelineConfig(session="unit", rendezvous=str(tmp_path), stage_index=0,
                            layer_ranges=tuple((i * 5, (i + 1) * 5) for i in range(size)),
                            num_layers=size * 5, sdk_library="/unused", window_bytes=8192, timeout_s=timeout)
    windows = Windows(size, config.window_bytes)
    peers = [PipelineChannel(replace(config, stage_index=i), window=windows.endpoint(i)) for i in range(size)]
    with ThreadPoolExecutor(max_workers=size) as pool:
        list(pool.map(lambda peer: peer.connect("same-checkpoint"), peers))
    return peers, windows


def receive(peer, sender=0, kind="activation", contract="prefill-0", count=4):
    return peer.receive(sender, kind=kind, contract=contract, count=count)


def send(peer, payload=b"abcd", readers=(1,)):
    peer.send(payload, kind="activation", contract="prefill-0", readers=readers)


def test_eight_stage_two_step_relay_and_tail_feedback(tmp_path):
    peers, windows = channels(tmp_path, size=8)

    def run(peer):
        index = peer.config.stage_index
        for step in range(2):
            payload = bytes([step, 0, 255, 0]) if index == 0 else receive(peer, index - 1)
            assert payload == bytes([step, index, 255, 0])
            output = bytes([step, index + 1, 255, 0])
            if index < 7:
                send(peer, output, readers=(index + 1,))
            assert peer.broadcast_token(101 + step if index == 7 else None, str(step)) == 101 + step
        peer.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, peers))
    assert sorted(windows.closed) == list(range(8))
    for filename in tmp_path.rglob("*.json"):
        assert not ({"payload", "token", "activation"} & json.loads(filename.read_text()).keys())


def test_unacknowledged_data_cannot_be_overwritten(tmp_path):
    peers, windows = channels(tmp_path, timeout=0.03)
    send(peers[0])
    with pytest.raises(TimeoutError, match="acknowledgement"):
        send(peers[0], b"new!")
    assert bytes(windows.data[0][_PAYLOAD:_PAYLOAD + 4]) == b"abcd"
    assert receive(peers[1]) == b"abcd"
    send(peers[0], b"new!")
    assert receive(peers[1]) == b"new!"


@pytest.mark.parametrize("changes", [{"kind": "decode"}, {"contract": "prefill-1"}, {"count": 3}])
def test_rejects_wrong_phase_request_or_length_without_ack(tmp_path, changes):
    peers, _ = channels(tmp_path)
    send(peers[0])
    with pytest.raises(ValueError, match="contract mismatch"):
        receive(peers[1], **changes)
    assert peers[1].received[0] == 0


def test_payload_corruption_is_detected_without_ack(tmp_path):
    peers, windows = channels(tmp_path)
    send(peers[0])
    windows.data[0][_PAYLOAD] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        receive(peers[1])
    assert peers[1].received[0] == 0


def test_overwrite_and_peer_abort_fail_closed(tmp_path):
    peers, _ = channels(tmp_path)
    peers[0].window.atomic(0, _READY, 2)
    with pytest.raises(RuntimeError, match="overwritten"):
        receive(peers[1])
    peers[0].abort("injected worker failure")
    with pytest.raises(RuntimeError, match="injected worker failure"):
        receive(peers[1])


def test_duplicate_stage_session_does_not_replace_live_descriptor(tmp_path):
    peers, _ = channels(tmp_path)
    claim = peers[0].config.directory / "claim-0.json"
    original = claim.read_bytes()
    duplicate = PipelineChannel(peers[0].config)
    with pytest.raises(FileExistsError):
        duplicate.connect("different-checkpoint")
    assert claim.read_bytes() == original


def test_model_contract_mismatch_aborts_before_window_export(tmp_path):
    config = PipelineConfig(session="mismatch", rendezvous=str(tmp_path), stage_index=0,
                            layer_ranges=((0, 5), (5, 10)), num_layers=10, sdk_library="/must-not-load",
                            timeout_s=1)
    peers = [PipelineChannel(replace(config, stage_index=i)) for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(peer.connect, f"checkpoint-{i}") for i, peer in enumerate(peers)]
        for future in futures:
            with pytest.raises((ValueError, RuntimeError), match="contract mismatch"):
                future.result()
    assert not list(config.directory.glob("descriptor-*.json"))


def test_single_stage_uses_local_sampling_without_loading_sdk(tmp_path):
    config = PipelineConfig(session="single", rendezvous=str(tmp_path), stage_index=0,
                            layer_ranges=((0, 40),), num_layers=40, sdk_library="/must-not-load")
    peer = PipelineChannel(config)
    peer.connect("checkpoint")
    assert peer.broadcast_token(42, "decode-0") == 42
    peer.close()
    peer.close()
    with pytest.raises(RuntimeError, match="not connected"):
        peer.broadcast_token(42, "decode-1")


def test_stage_readiness_waits_for_every_model_and_propagates_initialization_failure(tmp_path):
    peers, _ = channels(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(peers[0].model_ready)
        peers[0]._wait(lambda: (peers[0].config.directory / "model-ready-0.json").exists(), "local ready")
        assert not first.done()
        pool.submit(peers[1].model_ready).result()
        first.result()
    peers[0].abort("KV allocation failed")
    with pytest.raises(RuntimeError, match="KV allocation failed"):
        peers[1]._gather("model-ready")
