"""Portable, device-specific timings for the compact tetrahedral GPU kernels.

Each entry describes one RK stage or AB update in microseconds. The receiver degree
indexes the first dimension of the face table. Equal-order permutations are
already included in the volume timing. Index zero is reserved for boundaries.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np


_RK_FORMATS = {
    "cuda": "dgtd-compact-tet-fp64-rk-stage-us-v1",
    "metal": "dgtd-compact-tet-metal-fp32-rk-stage-us-v1",
}
_LTS_FORMATS = {
    "cuda": "dgtd-compact-tet-fp64-lts-ab3-us-v1",
    "metal": "dgtd-compact-tet-metal-fp32-lts-ab3-us-v1",
}


@dataclass(frozen=True, eq=False)
class Calibration:
    """A profile can be shared by multiple solves without a GPU context."""

    name: str
    volume: np.ndarray
    face: np.ndarray
    launch: np.ndarray
    backend: str = field(default="cuda", kw_only=True)

    def __post_init__(self):
        if self.backend not in _RK_FORMATS:
            raise ValueError("DGTD calibration requires CUDA or Metal")
        if not isinstance(self.name, str) or not self.name.strip() or "\x00" in self.name:
            raise ValueError("DGTD GPU calibration needs a device name")
        for key, shape in (("volume", (7,)), ("face", (7, 7)), ("launch", (7,))):
            raw = np.asarray(getattr(self, key))
            if raw.shape != shape or raw.dtype.kind not in "fiu":
                raise ValueError(
                    f"DGTD GPU calibration {key} needs numeric entries of shape {shape}"
                )
            values = raw.astype(float)
            if not np.isfinite(values).all() or (values < 0).any() or values[0].any():
                raise ValueError(f"Invalid DGTD GPU calibration {key} timings")
            values.flags.writeable = False
            object.__setattr__(self, key, values)
        if np.any(np.diff(self.volume) <= 0):
            raise ValueError("DGTD GPU volume timings must increase strictly from P1 to P6")
        if self.face[:, 0].any() or self.face.diagonal().any():
            raise ValueError("DGTD GPU boundary and equal-degree face increments must be zero")

    def _data(self):
        return dict(
            format=_RK_FORMATS[self.backend],
            name=self.name,
            volume=self.volume.tolist(),
            face=self.face.tolist(),
            launch=self.launch.tolist(),
        )

    def save(self, path):
        text = json.dumps(self._data(), indent=2, allow_nan=False)
        Path(path).write_text(text + "\n", encoding="utf-8")


@dataclass(frozen=True, eq=False)
class LTSCalibration(Calibration):
    """Compact AB3 Maxwell, tier history and trace register costs.

    History and exchange slopes are per scalar component. Exchange is
    ordered by prediction, accumulation, publication. Overheads are per
    active tier (history) followed by those three per-pair launches.
    """

    history: float
    exchange: np.ndarray
    overhead: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        for key, shape in (("history", ()), ("exchange", (3,)), ("overhead", (4,))):
            raw = np.asarray(getattr(self, key))
            if raw.shape != shape or raw.dtype.kind not in "fiu":
                raise ValueError(f"DGTD LTS-AB3 calibration {key} needs numeric shape {shape}")
            values = raw.astype(float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid DGTD LTS-AB3 calibration {key} timings")
            values.flags.writeable = False
            object.__setattr__(self, key, values if shape else float(values))

    def _data(self):
        return dict(
            super()._data(),
            format=_LTS_FORMATS[self.backend],
            history=self.history,
            exchange=self.exchange.tolist(),
            overhead=self.overhead.tolist(),
        )


def load_profile(path):
    """Read the costs once at setup, without importing the GPU runtime."""
    if isinstance(path, Calibration):
        return path
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    name = data.get("format") if isinstance(data, dict) else None
    for backend in _RK_FORMATS:
        if name in (_RK_FORMATS[backend], _LTS_FORMATS[backend]):
            break
    else:
        raise ValueError("Expected a compact tetrahedral DGTD CUDA or Metal calibration profile")
    try:
        common = data["name"], data["volume"], data["face"], data["launch"]
        if name == _LTS_FORMATS[backend]:
            return LTSCalibration(
                *common, data["history"], data["exchange"], data["overhead"], backend=backend
            )
        return Calibration(*common, backend=backend)
    except KeyError as exc:
        raise ValueError(f"Missing DGTD GPU calibration field {exc.args[0]}") from exc
