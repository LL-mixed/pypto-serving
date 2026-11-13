# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Ordered pipeline frames over the deployment's Memory Service SDK.

Rendezvous files contain descriptors and lifecycle metadata. Activations and
sampled tokens travel through SDK windows, protected by sequence/ack counters.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import struct
import time

from pypto_serving.config.pipeline import PipelineConfig

_READY = 0
_ACK = 64
_HEADER = 256
_PAYLOAD = 4096
_MAX_SEQUENCE = 2**32 - 1


class _Descriptor(ct.Structure):
    _fields_ = [
        ("version", ct.c_uint32), ("rank", ct.c_uint32), ("world_size", ct.c_uint32),
        ("wire_bytes", ct.c_uint32), ("window_bytes", ct.c_uint64), ("generation", ct.c_uint64),
        ("wire", ct.c_uint8 * 192), ("canary_checksum", ct.c_uint64), ("checksum", ct.c_uint64),
        ("reserved", ct.c_uint8 * 16),
    ]


class MemoryWindow:
    """Bind the provider-neutral SDK ABI; never choose a transport here."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.handle = ct.c_void_p()
        self.windows = (ct.c_void_p * config.size)()
        self.lib = ct.CDLL(config.sdk_library)
        self.lib.mem_service_comm_prepare.argtypes = [
            ct.c_uint32, ct.c_uint32, ct.c_uint64, ct.c_uint64, ct.POINTER(ct.c_void_p),
            ct.POINTER(_Descriptor), ct.POINTER(ct.c_void_p),
        ]
        self.lib.mem_service_comm_import.argtypes = [
            ct.c_void_p, ct.POINTER(_Descriptor), ct.c_uint32, ct.POINTER(ct.c_void_p),
        ]
        self.lib.mem_service_comm_atomic_add32.argtypes = [
            ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_uint32, ct.POINTER(ct.c_uint32),
        ]
        self.lib.mem_service_comm_close.argtypes = [ct.POINTER(ct.c_void_p)]
        if ct.sizeof(_Descriptor) != 256:
            raise RuntimeError("Memory Service descriptor ABI mismatch")

    @staticmethod
    def _check(operation: str, result: int) -> None:
        if result != 0:
            raise RuntimeError(f"Memory Service {operation} failed: {result}")

    def prepare(self) -> str:
        descriptor, local = _Descriptor(), ct.c_void_p()
        self._check("prepare", self.lib.mem_service_comm_prepare(
            self.config.stage_index, self.config.size, self.config.window_bytes,
            self.config.generation, ct.byref(self.handle), ct.byref(descriptor), ct.byref(local),
        ))
        self.windows[self.config.stage_index] = local
        return bytes(descriptor).hex()

    def connect(self, descriptors: list[str]) -> None:
        raw = [bytes.fromhex(value) for value in descriptors]
        if any(len(value) != 256 for value in raw) or len(raw) != self.config.size:
            raise ValueError("invalid Memory Service descriptor set")
        values = (_Descriptor * len(raw))(*(_Descriptor.from_buffer_copy(value) for value in raw))
        self._check("import", self.lib.mem_service_comm_import(
            self.handle, values, len(raw), self.windows,
        ))

    def atomic(self, rank: int, offset: int, value: int = 0) -> int:
        previous = ct.c_uint32()
        self._check("atomic", self.lib.mem_service_comm_atomic_add32(
            self.handle, rank, offset, value, ct.byref(previous),
        ))
        return previous.value

    def write(self, offset: int, value: bytes) -> None:
        if offset < _HEADER or offset + len(value) > self.config.window_bytes:
            raise ValueError("pipeline write exceeds its window")
        ct.memmove(self.windows[self.config.stage_index] + offset, value, len(value))

    def read(self, rank: int, offset: int, count: int) -> bytes:
        if offset < _HEADER or count < 0 or offset + count > self.config.window_bytes:
            raise ValueError("pipeline read exceeds its window")
        # Scalar loads also work for SDKs that expose a device mapping instead of RAM.
        address = self.windows[rank] + offset
        result = bytearray(count)
        words = count // 4
        for index in range(words):
            struct.pack_into("=I", result, index * 4, ct.c_uint32.from_address(address + index * 4).value)
        for index in range(words * 4, count):
            result[index] = ct.c_uint8.from_address(address + index).value
        return bytes(result)

    def close(self) -> None:
        self._check("close", self.lib.mem_service_comm_close(ct.byref(self.handle)))


class PipelineChannel:
    """One producer window per stage, with explicit acknowledgement before reuse."""

    def __init__(self, config: PipelineConfig, *, window=None):
        self.config = config
        self.window = window
        self.sent = 0
        self.received = [0] * config.size
        self._readers: tuple[int, ...] = ()
        self._connected = False
        self._closed = False
        self._claimed = False

    def _publish(self, name: str, data: dict) -> None:
        path = self.config.directory / name
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
        payload = {"identity": self.config.identity, **data}
        with temporary.open("x") as stream:
            json.dump(payload, stream, sort_keys=True)
        try:
            os.link(temporary, path)
        finally:
            temporary.unlink()

    def _wait(self, predicate, description: str, *, check_abort: bool = True):
        deadline = time.monotonic() + self.config.timeout_s
        while True:
            if check_abort:
                failures = list(self.config.directory.glob("abort-*.json"))
                if failures:
                    raise RuntimeError(f"pipeline peer aborted: {failures[0].read_text()}")
            result = predicate()
            if result:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(f"pipeline stage {self.config.stage_index}: timed out waiting for {description}")
            time.sleep(0.002)

    def _gather(self, prefix: str, *, check_abort: bool = True) -> list[dict]:
        paths = [self.config.directory / f"{prefix}-{rank}.json" for rank in range(self.config.size)]
        self._wait(lambda: all(path.exists() for path in paths), prefix, check_abort=check_abort)
        data = [json.loads(path.read_text()) for path in paths]
        if any(item.get("identity") != self.config.identity for item in data):
            raise ValueError(f"pipeline {prefix} identity mismatch")
        return data

    def connect(self, contract: str) -> None:
        if self._connected or self._claimed:
            raise RuntimeError("pipeline channel cannot be connected twice")
        self.config.directory.mkdir(parents=True, exist_ok=True)
        self._publish(f"claim-{self.config.stage_index}.json", {"contract": contract})
        self._claimed = True
        try:
            claims = self._gather("claim")
            if any(item.get("contract") != contract for item in claims):
                raise ValueError("pipeline model/request contract mismatch")
            if self.config.size > 1:
                if self.window is None:
                    self.window = MemoryWindow(self.config)
                descriptor = self.window.prepare()
                self._publish(f"descriptor-{self.config.stage_index}.json", {"descriptor": descriptor})
                peers = self._gather("descriptor")
                self.window.connect([item["descriptor"] for item in peers])
            self._publish(f"ready-{self.config.stage_index}.json", {"data_plane_ready": True})
            self._gather("ready")
            self._connected = True
        except BaseException as exc:
            self.abort(str(exc))
            raise

    def _require_connected(self) -> None:
        if not self._connected or self._closed:
            raise RuntimeError("pipeline data plane is not connected")

    def model_ready(self) -> None:
        """Admit requests only after every stage has uploaded weights and allocated KV."""
        self._require_connected()
        self._publish(f"model-ready-{self.config.stage_index}.json", {})
        self._gather("model-ready")

    def _drain(self) -> None:
        for reader in self._readers:
            self._wait(lambda: self.window.atomic(reader, _ACK + self.config.stage_index * 4) == self.sent,
                       f"acknowledgement from stage {reader} for frame {self.sent}")

    def send(self, payload: bytes, *, kind: str, contract: str, readers: tuple[int, ...]) -> None:
        self._require_connected()
        if not readers or len(set(readers)) != len(readers) or any(
            rank == self.config.stage_index or not 0 <= rank < self.config.size for rank in readers
        ):
            raise ValueError("pipeline frame requires distinct remote readers")
        if len(payload) > self.config.window_bytes - _PAYLOAD or self.sent >= _MAX_SEQUENCE:
            raise ValueError("pipeline frame exceeds window or sequence bounds")
        header = {"identity": self.config.identity, "sender": self.config.stage_index,
                  "sequence": self.sent + 1, "kind": kind, "contract": contract,
                  "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        if len(encoded) + 4 > _PAYLOAD - _HEADER:
            raise ValueError("pipeline frame metadata is too large")
        self._drain()
        self.window.write(_PAYLOAD, payload)
        self.window.write(_HEADER, struct.pack("<I", len(encoded)) + encoded)
        previous = self.window.atomic(self.config.stage_index, _READY, 1)
        if previous != self.sent:
            raise RuntimeError("pipeline producer sequence changed unexpectedly")
        self.sent += 1
        self._readers = readers

    def receive(self, sender: int, *, kind: str, contract: str, count: int) -> bytes:
        self._require_connected()
        if sender == self.config.stage_index or not 0 <= sender < self.config.size:
            raise ValueError("pipeline frame requires a remote sender")
        if not 0 <= count <= self.config.window_bytes - _PAYLOAD:
            raise ValueError("pipeline frame exceeds receive bounds")
        sequence = self.received[sender] + 1

        def ready():
            observed = self.window.atomic(sender, _READY)
            if observed > sequence:
                raise RuntimeError("pipeline frame was overwritten before acknowledgement")
            return observed == sequence

        self._wait(ready, f"frame {sequence} from stage {sender}")
        length = struct.unpack("<I", self.window.read(sender, _HEADER, 4))[0]
        if not 1 <= length <= _PAYLOAD - _HEADER - 4:
            raise ValueError("invalid pipeline frame header length")
        header = json.loads(self.window.read(sender, _HEADER + 4, length))
        expected = {"identity": self.config.identity, "sender": sender, "sequence": sequence,
                    "kind": kind, "contract": contract, "bytes": count}
        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError("pipeline frame contract mismatch")
        payload = self.window.read(sender, _PAYLOAD, count)
        if hashlib.sha256(payload).hexdigest() != header.get("sha256"):
            raise ValueError("pipeline payload checksum mismatch")
        previous = self.window.atomic(self.config.stage_index, _ACK + sender * 4, 1)
        if previous != self.received[sender]:
            raise RuntimeError("pipeline consumer acknowledgement changed unexpectedly")
        self.received[sender] = sequence
        return payload

    def broadcast_token(self, token: int | None, contract: str) -> int:
        self._require_connected()
        if self.config.is_last:
            if type(token) is not int or token < 0:
                raise ValueError("the tail stage must supply a sampled token")
            if self.config.size > 1:
                self.send(struct.pack("<q", token), kind="token", contract=contract,
                          readers=tuple(range(self.config.size - 1)))
            return token
        if token is not None:
            raise ValueError("only the tail stage may sample a token")
        return struct.unpack("<q", self.receive(self.config.size - 1, kind="token", contract=contract, count=8))[0]

    def abort(self, reason: str) -> None:
        if self._claimed:
            try:
                self._publish(f"abort-{self.config.stage_index}.json", {"reason": reason})
            except FileExistsError:
                pass

    def close(self) -> None:
        if self._closed or not self._claimed:
            return
        # Every caller has stopped reading before a window can be unmapped.
        self._publish(f"drained-{self.config.stage_index}.json", {"sent": self.sent})
        self._gather("drained", check_abort=False)
        if self.window is not None:
            self.window.close()
        self._closed = True


def check_pipeline(config: PipelineConfig) -> dict:
    """Exercise every activation edge and tail feedback with exact byte checks."""
    channel = PipelineChannel(config)
    started = time.monotonic()
    results = []
    try:
        channel.connect("pipeline-communication-check-v1")
        for step, count in enumerate((32 * 5120 * 2, 5120 * 4)):
            contract = f"check-{step}-{count}"
            original = bytes(range(256)) * (count // 256)
            if config.is_first:
                payload = original
            else:
                payload = channel.receive(config.stage_index - 1, kind="activation", contract=contract,
                                          count=count)
            expected = bytes((value + config.stage_index) % 256 for value in original)
            if payload != expected:
                raise ValueError(f"communication check differs at stage {config.stage_index}, step {step}")
            output = bytes((value + 1) % 256 for value in payload)
            if not config.is_last:
                channel.send(output, kind="activation", contract=contract, readers=(config.stage_index + 1,))
            checksum = hashlib.sha256(output).hexdigest()
            token = int(checksum[:7], 16) if config.is_last else None
            feedback = channel.broadcast_token(token, contract)
            tail_bytes = bytes((value + config.size) % 256 for value in original)
            if feedback != int(hashlib.sha256(tail_bytes).hexdigest()[:7], 16):
                raise ValueError("communication check token feedback differs")
            results.append({"step": step, "bytes": count, "output_sha256": checksum,
                            "feedback": feedback})
    except BaseException as exc:
        channel.abort(str(exc))
        raise
    finally:
        channel.close()
    return {"communication_check": "PASS", "stage": config.stage_index,
            "elapsed_s": time.monotonic() - started, "frames": results, "model_inference": False}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Check pipeline Memory Service activation and token transport.")
    parser.add_argument("--pipeline-config", required=True)
    args = parser.parse_args()
    print(json.dumps(check_pipeline(PipelineConfig.from_file(args.pipeline_config)), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
