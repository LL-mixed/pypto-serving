# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""An ordered pipeline of complete, disjoint transformer layer ranges."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate pipeline configuration field: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class PipelineStage:
    """The layer range owned by one model worker."""

    layer_start: int
    layer_end: int
    num_layers: int

    def __post_init__(self) -> None:
        if not 0 <= self.layer_start < self.layer_end <= self.num_layers:
            raise ValueError("invalid pipeline stage layer range")

    @property
    def local_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def is_first(self) -> bool:
        return self.layer_start == 0

    @property
    def is_last(self) -> bool:
        return self.layer_end == self.num_layers


@dataclass(frozen=True)
class PipelineConfig:
    """One local stage in a shared model pipeline; coordinates are zero-based."""

    session: str
    rendezvous: str
    stage_index: int
    layer_ranges: tuple[tuple[int, int], ...]
    num_layers: int
    sdk_library: str
    window_bytes: int = 16 * 1024 * 1024
    timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        if not isinstance(self.session, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.session):
            raise ValueError("pipeline session must be a bounded filename-safe identifier")
        for name in ("rendezvous", "sdk_library"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or not Path(value).is_absolute():
                raise ValueError(f"pipeline {name} must be an absolute path")
        _integer(self.num_layers, "num_layers", 1)
        _integer(self.stage_index, "stage_index")
        _integer(self.window_bytes, "window_bytes", 4096)
        if self.window_bytes % 64:
            raise ValueError("pipeline window_bytes must be a multiple of 64")
        if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)):
            raise ValueError("pipeline timeout_s must be a finite positive number")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("pipeline timeout_s must be a finite positive number")
        if not isinstance(self.layer_ranges, (list, tuple)) or not 1 <= len(self.layer_ranges) <= 8:
            raise ValueError("pipeline requires between one and eight layer ranges")
        ranges = []
        next_layer = 0
        for index, bounds in enumerate(self.layer_ranges):
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"pipeline stage {index} requires [start, end]")
            start, end = (_integer(value, "layer bound") for value in bounds)
            if start != next_layer or end <= start:
                raise ValueError("pipeline layer ranges must be nonempty, consecutive and disjoint")
            ranges.append((start, end))
            next_layer = end
        if next_layer != self.num_layers:
            raise ValueError("pipeline layer ranges must cover every model layer exactly once")
        if self.stage_index >= len(ranges):
            raise ValueError("pipeline stage_index is outside the stage list")
        object.__setattr__(self, "layer_ranges", tuple(ranges))

    @classmethod
    def from_file(cls, filename: str | Path) -> PipelineConfig:
        data = json.loads(Path(filename).read_text(), object_pairs_hook=_unique_object)
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("pipeline configuration requires version 1")
        fields = set(cls.__dataclass_fields__)
        extra = set(data) - fields - {"version"}
        if extra:
            raise ValueError(f"unknown pipeline configuration fields: {sorted(extra)}")
        try:
            return cls(**{key: value for key, value in data.items() if key != "version"})
        except TypeError as exc:
            raise ValueError(f"incomplete pipeline configuration: {exc}") from exc

    @property
    def size(self) -> int:
        return len(self.layer_ranges)

    @property
    def layer_start(self) -> int:
        return self.layer_ranges[self.stage_index][0]

    @property
    def layer_end(self) -> int:
        return self.layer_ranges[self.stage_index][1]

    @property
    def local_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def is_first(self) -> bool:
        return self.stage_index == 0

    @property
    def is_last(self) -> bool:
        return self.stage_index == self.size - 1

    @property
    def identity(self) -> str:
        """Shared identity; per-node filesystem paths and stage index are local."""
        payload = {"version": 1, "session": self.session, "num_layers": self.num_layers,
                   "layer_ranges": self.layer_ranges, "window_bytes": self.window_bytes}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @property
    def generation(self) -> int:
        return int(self.identity[:15], 16) + 1

    @property
    def directory(self) -> Path:
        return Path(self.rendezvous) / self.session
