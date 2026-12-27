"""Portable, device-specific timings for the compact tetrahedral CUDA kernels.

Each entry describes one FP64 RK stage in microseconds. The receiver degree
indexes the first dimension of the face table. Equal-order permutations are
already included in the volume timing. Index zero is reserved for boundaries.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


_FORMAT = "dgtd-compact-tet-fp64-rk-stage-us-v1"


@dataclass(frozen=True, eq=False)
class Calibration:
    """A profile can be shared by multiple solves without a CUDA context."""

    name: str
    volume: np.ndarray
    face: np.ndarray
    launch: np.ndarray

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or "\x00" in self.name:
            raise ValueError("DGTD CUDA calibration needs a device name")
        for key, shape in (("volume", (7,)), ("face", (7, 7)), ("launch", (7,))):
            raw = np.asarray(getattr(self, key))
            if raw.shape != shape or raw.dtype.kind not in "fiu":
                raise ValueError(
                    f"DGTD CUDA calibration {key} needs numeric entries of shape {shape}"
                )
            values = raw.astype(float)
            if not np.isfinite(values).all() or (values < 0).any() or values[0].any():
                raise ValueError(f"Invalid DGTD CUDA calibration {key} timings")
            values.flags.writeable = False
            object.__setattr__(self, key, values)
        if np.any(np.diff(self.volume) <= 0):
            raise ValueError("DGTD CUDA volume timings must increase strictly from P1 to P6")
        if self.face[:, 0].any() or self.face.diagonal().any():
            raise ValueError("DGTD CUDA boundary and equal-degree face increments must be zero")

    def save(self, path):
        data = dict(
            format=_FORMAT,
            name=self.name,
            volume=self.volume.tolist(),
            face=self.face.tolist(),
            launch=self.launch.tolist(),
        )
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_profile(path):
    """Read the costs once at setup, without importing the GPU runtime."""
    if isinstance(path, Calibration):
        return path
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        raise ValueError("Expected a compact tetrahedral DGTD FP64 CUDA calibration profile")
    try:
        return Calibration(data["name"], data["volume"], data["face"], data["launch"])
    except KeyError as exc:
        raise ValueError(f"Missing DGTD CUDA calibration field {exc.args[0]}") from exc
