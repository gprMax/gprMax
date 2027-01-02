# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Sparse surface-impedance models and voxel-boundary compilation.

Grid-aligned impedance volumes support the main 3-D and reduced 2-D grids
on CPU, CUDA and Metal. Geometry remains represented by
the normal dense Yee arrays, but conductor-interior components are assigned a
private void coefficient row and boundary tangential electric edges are owned
by this sparse subsystem.
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping

import numpy as np
import numpy.typing as npt

from gprMax import config
from gprMax.impedance_traces import SplitTraces, component_material, sectors, sheet_edge_cuts
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry
from gprMax.yee_ownership import explicit_electric_edge

logger = logging.getLogger(__name__)

PRIVATE_IMPEDANCE_ID_PREFIX = "__impedance_"
# Keep the voxel-boundary update away from the precision-sensitive CFL
# endpoint. Scene applies this through TimeStepStabilityFactor before any
# time-dependent objects or coefficients are constructed.
MAX_SIBC_TIMESTEP_FACTOR = 0.99

try:
    from gprMax.cython.impedance_surface import update_impedance_surfaces as _cython_update
except ImportError:  # pragma: no cover - exercised only before an extension rebuild
    _cython_update = None


@dataclass(frozen=True)
class DiscreteSurfaceImpedance:
    """Trapezoidal runtime realization of one continuous impedance model."""

    F: npt.NDArray[np.float64]
    G: npt.NDArray[np.float64]
    L: npt.NDArray[np.float64]
    Z0: float


def _impedance_values(A, B, C, D, frequencies):
    """Evaluate Z(jw) in bounded batches of independent state-space solves."""
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if np.any(frequencies < 0) or not np.all(np.isfinite(frequencies)):
        raise ValueError("surface-impedance frequencies must be finite and non-negative")
    result = np.full(frequencies.shape, D, dtype=np.complex128)
    if B.size:
        identity = np.eye(B.size)
        # Keep each stack of complex system matrices within about 2 MiB.
        width = max(1, (1 << 17) // identity.size)
        flat = frequencies.ravel()
        values = result.ravel()
        for start in range(0, flat.size, width):
            block = slice(start, start + width)
            matrices = (2j * np.pi * flat[block])[:, None, None] * identity - A
            # The final singleton axis makes each right-hand side a column
            # in both NumPy 1.x and 2.x, including for a single frequency.
            rhs = np.broadcast_to(B[:, None], (len(matrices), B.size, 1))
            values[block] += (C @ np.linalg.solve(matrices, rhs))[:, 0]
    return result


@lru_cache(maxsize=64)
def _passivity_limits(a_bytes, b_bytes, c_bytes, D, dt):
    """Share the discrete-band check between anchors using the same wall and dt."""
    B = np.frombuffer(b_bytes, dtype=np.float64)
    A = np.frombuffer(a_bytes, dtype=np.float64).reshape(B.size, B.size)
    C = np.frombuffer(c_bytes, dtype=np.float64)
    # The trapezoidal map covers the entire positive frequency axis.
    # Stopping at physical Nyquist can miss an active high-frequency band.
    phases = np.linspace(0, np.pi, 2049, endpoint=False)
    frequencies = np.tan(0.5 * phases) / (np.pi * dt)
    values = _impedance_values(A, B, C, D, frequencies)
    scale = max(1.0, abs(D), float(np.max(np.abs(values), initial=0.0)))
    return min(float(np.min(values.real)), D), 2048 * np.finfo(np.float64).eps * scale


@dataclass(frozen=True)
class SurfaceImpedanceModel:
    """Real continuous-time realization ``Z(s) = D + C(sI-A)^-1 B``."""

    ID: str
    A: npt.ArrayLike = ()
    B: npt.ArrayLike = ()
    C: npt.ArrayLike = ()
    D: float = 0.0
    fit_fmin_hz: float = 0.0
    fit_fmax_hz: float = np.inf
    allow_active: bool = False
    preset: str | None = None
    provenance: str | None = None
    conductivity_s_per_m: float | None = None
    fit_requested_order: str | int | None = None
    fit_pole_count: int | None = None
    fit_tolerance: float | None = None
    fit_max_relative_error: float | None = None
    fit_rms_relative_error: float | None = None
    fit_method: str | None = None
    plot_fit_in_full_run: bool = False

    def __post_init__(self) -> None:
        if not self.ID or "/" in self.ID or "\x00" in self.ID:
            raise ValueError("surface-impedance ID must be a non-empty HDF5 path component")

        A = np.asarray(self.A, dtype=np.float64)
        if A.size == 0:
            A = np.empty((0, 0), dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("surface-impedance A must be a square real matrix")
        order = A.shape[0]
        B = np.asarray(self.B, dtype=np.float64).reshape(-1)
        C = np.asarray(self.C, dtype=np.float64).reshape(-1)
        if B.size != order or C.size != order:
            raise ValueError("surface-impedance B and C lengths must match A")
        D = float(self.D)
        fmin = float(self.fit_fmin_hz)
        fmax = float(self.fit_fmax_hz)
        fit_error = self.fit_max_relative_error
        fit_rms_error = self.fit_rms_relative_error
        conductivity = self.conductivity_s_per_m
        fit_tolerance = self.fit_tolerance
        fit_pole_count = self.fit_pole_count
        pmc = order == 0 and np.isposinf(D)
        if not all(np.all(np.isfinite(value)) for value in (A, B, C)) or not (
            np.isfinite(D) or pmc
        ):
            raise ValueError(
                "surface-impedance realization coefficients must be finite, "
                "except positive infinite zero-order resistance (PMC)"
            )
        if fmin < 0 or not np.isfinite(fmin) or np.isnan(fmax) or fmax <= fmin:
            raise ValueError("surface-impedance fit band must satisfy 0 <= fmin < fmax")
        if order and np.any(np.real(np.linalg.eigvals(A)) >= 0):
            raise ValueError("surface-impedance A must be strictly Hurwitz")
        if not self.allow_active and D < 0:
            raise ValueError("negative surface-impedance feedthrough requires allow_active=True")
        if fit_error is not None:
            fit_error = float(fit_error)
            if not np.isfinite(fit_error) or fit_error < 0:
                raise ValueError("surface-impedance fit error must be finite and non-negative")
        if fit_rms_error is not None:
            fit_rms_error = float(fit_rms_error)
            if not np.isfinite(fit_rms_error) or fit_rms_error < 0:
                raise ValueError("surface-impedance RMS fit error must be finite and non-negative")
        if conductivity is not None:
            conductivity = float(conductivity)
            if not np.isfinite(conductivity) or conductivity <= 0:
                raise ValueError("surface-impedance conductivity must be finite and positive")
        if fit_tolerance is not None:
            fit_tolerance = float(fit_tolerance)
            if not np.isfinite(fit_tolerance) or fit_tolerance <= 0:
                raise ValueError("surface-impedance fit tolerance must be finite and positive")
        if fit_pole_count is not None:
            fit_pole_count = int(fit_pole_count)
            if fit_pole_count < 1:
                raise ValueError("surface-impedance pole count must be positive")
            if fit_pole_count != order:
                raise ValueError(
                    "surface-impedance fit pole count must match the realization order"
                )

        # The dataclass is frozen, so its array members must be frozen too.
        # Immutable byte backing detaches caller-owned buffers and also blocks
        # writes attempted through NumPy's public ``.base`` chain.
        immutable_arrays = []
        for value in (A, B, C):
            contiguous = np.array(value, dtype=np.float64, order="C", copy=True)
            immutable_arrays.append(
                np.frombuffer(contiguous.tobytes(), dtype=np.float64).reshape(contiguous.shape)
            )
        object.__setattr__(self, "A", immutable_arrays[0])
        object.__setattr__(self, "B", immutable_arrays[1])
        object.__setattr__(self, "C", immutable_arrays[2])
        object.__setattr__(self, "D", D)
        object.__setattr__(self, "fit_fmin_hz", fmin)
        object.__setattr__(self, "fit_fmax_hz", fmax)
        object.__setattr__(self, "conductivity_s_per_m", conductivity)
        object.__setattr__(self, "fit_pole_count", fit_pole_count)
        object.__setattr__(self, "fit_tolerance", fit_tolerance)
        object.__setattr__(self, "fit_max_relative_error", fit_error)
        object.__setattr__(self, "fit_rms_relative_error", fit_rms_error)
        object.__setattr__(self, "plot_fit_in_full_run", bool(self.plot_fit_in_full_run))

    @property
    def order(self) -> int:
        return int(self.A.shape[0])

    @property
    def is_pmc(self) -> bool:
        """Exact zero-admittance, opaque PMC at the main-voxel boundary."""
        return self.order == 0 and bool(np.isposinf(self.D))

    @property
    def model_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.ID.encode("utf-8"))
        for value in (self.A, self.B, self.C, np.asarray((self.D,), dtype=np.float64)):
            digest.update(np.asarray(value, dtype="<f8").tobytes())
        digest.update(np.asarray((self.fit_fmin_hz, self.fit_fmax_hz), dtype="<f8").tobytes())
        digest.update((self.preset or "").encode("utf-8"))
        digest.update((self.provenance or "").encode("utf-8"))
        digest.update((self.fit_method or "").encode("utf-8"))
        digest.update(str(self.fit_requested_order or "").encode("utf-8"))
        optional_numbers = (
            np.nan if self.conductivity_s_per_m is None else self.conductivity_s_per_m,
            np.nan if self.fit_pole_count is None else self.fit_pole_count,
            np.nan if self.fit_tolerance is None else self.fit_tolerance,
            np.nan if self.fit_max_relative_error is None else self.fit_max_relative_error,
            np.nan if self.fit_rms_relative_error is None else self.fit_rms_relative_error,
            float(self.plot_fit_in_full_run),
        )
        digest.update(np.asarray(optional_numbers, dtype="<f8").tobytes())
        return digest.hexdigest()

    def impedance(self, frequencies_hz: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        return _impedance_values(self.A, self.B, self.C, self.D, frequencies_hz)

    def require_fit_frequency(
        self,
        frequency_hz: float,
        *,
        purpose: str,
        frequency_kind: str = "physical",
    ) -> None:
        """Reject extrapolation of a dispersive realization in a solver path."""

        frequency = float(frequency_hz)
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError(f"{purpose} {frequency_kind} frequency must be finite and positive")
        # A zero-order resistance is frequency independent even when the user
        # supplied a descriptive output band. Dynamic realizations, including
        # common-metal fits, must stay inside their declared validity band.
        if self.order and not self.fit_fmin_hz <= frequency <= self.fit_fmax_hz:
            raise ValueError(
                f"{purpose} {frequency_kind} frequency {frequency:g} Hz is outside "
                "surface-impedance "
                f"model {self.ID!r} fit band {self.fit_fmin_hz:g}--"
                f"{self.fit_fmax_hz:g} Hz; expand the fit band to include every "
                "eigenmode anchor and its bilinear-warped evaluation frequency"
            )

    def discretise(self, dt: float) -> DiscreteSurfaceImpedance:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("surface-impedance time step must be finite and positive")
        if self.is_pmc:
            return DiscreteSurfaceImpedance(
                np.empty((0, 0), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.inf,
            )
        identity = np.eye(self.order)
        left = identity - 0.5 * dt * self.A
        right = identity + 0.5 * dt * self.A
        if self.order:
            F = np.linalg.solve(left, right)
            G = np.linalg.solve(left, dt * self.B)
        else:
            F = np.empty((0, 0), dtype=np.float64)
            G = np.empty(0, dtype=np.float64)
        L = 0.5 * self.C @ (identity + F)
        Z0 = float(self.D + 0.5 * self.C @ G)
        tolerance = 256 * np.finfo(np.float64).eps * max(1.0, abs(self.D))
        if not np.isfinite(Z0) or Z0 <= tolerance:
            raise ValueError(
                f"surface-impedance model {self.ID!r} has non-positive discrete feedthrough Z0"
            )

        if not self.allow_active:
            # Cache scalar bounds only. Returning fresh discrete arrays keeps
            # one caller's working copies independent of subsequent anchors.
            minimum, passive_tolerance = _passivity_limits(
                self.A.tobytes(), self.B.tobytes(), self.C.tobytes(), self.D, dt
            )
            if minimum < -passive_tolerance:
                raise ValueError(
                    f"surface-impedance model {self.ID!r} is non-passive on the discrete band "
                    f"(minimum real impedance {minimum:g} Ohm)"
                )

        return DiscreteSurfaceImpedance(
            np.ascontiguousarray(F),
            np.ascontiguousarray(G),
            np.ascontiguousarray(L),
            Z0,
        )


class _PrivateImpedanceMaterial(Material):
    """Private coefficient-table row used for held or void Yee components."""

    def __init__(self, numID: int, ID: str, role: str):
        super().__init__(numID, ID)
        self.type = f"impedance-{role}"
        self.averagable = False
        self.impedance_role = role

    def calculate_update_coeffsE(self, grid) -> None:
        hold = self.impedance_role == "surface-hold"
        self.CA = 1.0 if hold else 0.0
        self.CBx = self.CBy = self.CBz = self.srce = 0.0

    def calculate_update_coeffsH(self, grid) -> None:
        self.DA = self.DBx = self.DBy = self.DBz = self.srcm = 0.0


def is_reserved_impedance_id(ID: str) -> bool:
    """Return whether an ID belongs to the private impedance material namespace."""

    return isinstance(ID, str) and ID.startswith(PRIVATE_IMPEDANCE_ID_PREFIX)


def impedance_marker_id(model_id: str) -> str:
    """Return the reserved voxel-marker ID for one surface model."""

    return f"__impedance_volume__{model_id}"


def private_impedance_material_id(role: str) -> str:
    """Return the reserved coefficient-row ID for one private impedance role."""

    return f"__impedance_{role.replace('-', '_')}__"


def create_impedance_marker_material(grid, model_id: str) -> Material:
    """Return the private voxel marker associated with a surface model."""

    existing_numid = next(
        (numid for numid, value in grid.impedance_marker_models.items() if value == model_id),
        None,
    )
    if existing_numid is not None:
        return grid.materials[existing_numid]

    marker_id = impedance_marker_id(model_id)
    if any(material.ID == marker_id for material in grid.materials):
        raise ValueError(
            f"material ID {marker_id!r} conflicts with a reserved internal "
            "surface-impedance material ID"
        )
    marker = Material(len(grid.materials), marker_id)
    marker.type = "impedance-volume-marker"
    marker.averagable = False
    marker.surface_impedance_id = model_id
    grid.materials.append(marker)
    grid.impedance_marker_models[marker.numID] = model_id
    return marker


def _sentinel_material(grid, role: str) -> _PrivateImpedanceMaterial:
    ID = private_impedance_material_id(role)
    existing = next((material for material in grid.materials if material.ID == ID), None)
    if existing is not None:
        if isinstance(existing, _PrivateImpedanceMaterial) and existing.impedance_role == role:
            return existing
        raise ValueError(
            f"material ID {ID!r} conflicts with a reserved internal "
            "surface-impedance material ID"
        )
    material = _PrivateImpedanceMaterial(len(grid.materials), ID, role)
    grid.materials.append(material)
    return material


_PRIVATE_IMPEDANCE_ROLES = ("surface-hold", "volume-void")


def surface_impedance_model_to_geometry_metadata(model: SurfaceImpedanceModel) -> dict[str, Any]:
    """Describe one model for the material database paired with a geometry file."""

    requested_order = model.fit_requested_order
    if requested_order is not None and not isinstance(requested_order, str):
        requested_order = int(requested_order)
    return {
        "ID": model.ID,
        "A": [[float(value) for value in row] for row in np.asarray(model.A)],
        "B": [float(value) for value in np.asarray(model.B)],
        "C": [float(value) for value in np.asarray(model.C)],
        "D": "inf" if np.isposinf(model.D) else float(model.D),
        "fit_fmin_hz": float(model.fit_fmin_hz),
        "fit_fmax_hz": "inf" if np.isposinf(model.fit_fmax_hz) else float(model.fit_fmax_hz),
        "allow_active": bool(model.allow_active),
        "preset": model.preset,
        "provenance": model.provenance,
        "conductivity_s_per_m": (
            None if model.conductivity_s_per_m is None else float(model.conductivity_s_per_m)
        ),
        "fit_requested_order": requested_order,
        "fit_pole_count": model.fit_pole_count,
        "fit_tolerance": model.fit_tolerance,
        "fit_max_relative_error": model.fit_max_relative_error,
        "fit_rms_relative_error": model.fit_rms_relative_error,
        "fit_method": model.fit_method,
        "plot_fit_in_full_run": bool(model.plot_fit_in_full_run),
    }


def _geometry_metadata_float(
    metadata: Mapping[str, Any], key: str, *, positive_infinity: bool = False
) -> float:
    value = metadata.get(key)
    if isinstance(value, str):
        if positive_infinity and value == "inf":
            return np.inf
        raise ValueError(f"Surface-impedance metadata field '{key}' is not a finite number")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Surface-impedance metadata field '{key}' is not a number")
    value = float(value)
    if not np.isfinite(value) and not (positive_infinity and np.isposinf(value)):
        raise ValueError(f"Surface-impedance metadata field '{key}' is not a finite number")
    return value


def _geometry_metadata_optional_float(
    metadata: Mapping[str, Any], key: str
) -> float | None:
    return None if metadata.get(key) is None else _geometry_metadata_float(metadata, key)


def surface_impedance_model_from_geometry_metadata(
    model_id: str, metadata: Mapping[str, Any]
) -> SurfaceImpedanceModel:
    """Rebuild one model from the metadata of an exported geometry database."""

    if not isinstance(metadata, Mapping):
        raise ValueError(f"Surface-impedance metadata for '{model_id}' must be an object")
    missing = [key for key in ("A", "B", "C", "D") if key not in metadata]
    if missing:
        raise ValueError(
            f"Surface-impedance metadata for '{model_id}' is missing {', '.join(missing)}"
        )
    try:
        A = np.asarray(metadata["A"], dtype=np.float64)
        B = np.asarray(metadata["B"], dtype=np.float64)
        C = np.asarray(metadata["C"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Surface-impedance metadata for '{model_id}' has invalid coefficients"
        ) from error
    allow_active = metadata.get("allow_active")
    plot_fit = metadata.get("plot_fit_in_full_run")
    if not isinstance(allow_active, bool) or not isinstance(plot_fit, bool):
        raise ValueError(
            f"Surface-impedance metadata for '{model_id}' has invalid boolean flags"
        )
    for key in ("preset", "provenance", "fit_method"):
        if metadata.get(key) is not None and not isinstance(metadata[key], str):
            raise ValueError(f"Surface-impedance metadata field '{key}' must be a string")
    requested_order = metadata.get("fit_requested_order")
    if requested_order is not None and not isinstance(requested_order, (str, int)):
        raise ValueError(
            "Surface-impedance metadata field 'fit_requested_order' must be a string or integer"
        )
    return SurfaceImpedanceModel(
        ID=model_id,
        A=A,
        B=B,
        C=C,
        D=_geometry_metadata_float(metadata, "D", positive_infinity=True),
        fit_fmin_hz=_geometry_metadata_float(metadata, "fit_fmin_hz"),
        fit_fmax_hz=_geometry_metadata_float(metadata, "fit_fmax_hz", positive_infinity=True),
        allow_active=allow_active,
        preset=metadata.get("preset"),
        provenance=metadata.get("provenance"),
        conductivity_s_per_m=_geometry_metadata_optional_float(metadata, "conductivity_s_per_m"),
        fit_requested_order=requested_order,
        fit_pole_count=metadata.get("fit_pole_count"),
        fit_tolerance=_geometry_metadata_optional_float(metadata, "fit_tolerance"),
        fit_max_relative_error=_geometry_metadata_optional_float(
            metadata, "fit_max_relative_error"
        ),
        fit_rms_relative_error=_geometry_metadata_optional_float(
            metadata, "fit_rms_relative_error"
        ),
        fit_method=metadata.get("fit_method"),
        plot_fit_in_full_run=plot_fit,
    )


def restore_surface_impedance_model(
    grid, model_id: str, metadata: Mapping[str, Any]
) -> SurfaceImpedanceModel:
    """Restore one exported model, or verify an identical scene definition."""

    incoming = surface_impedance_model_from_geometry_metadata(model_id, metadata)
    existing = grid.surface_impedance_models.get(model_id)
    if existing is not None:
        if surface_impedance_model_to_geometry_metadata(existing) != dict(metadata):
            raise ValueError(
                f"Geometry surface-impedance model '{model_id}' conflicts with the model "
                "already defined in this scene"
            )
        return existing
    if any(material.ID == model_id for material in grid.materials):
        raise ValueError(
            f"Geometry surface-impedance ID '{model_id}' conflicts with an existing material ID"
        )
    grid.surface_impedance_models[model_id] = incoming
    return incoming


def restore_private_impedance_material(grid, role: str) -> _PrivateImpedanceMaterial:
    """Recreate one exported private coefficient row under its fixed role ID."""

    if role not in _PRIVATE_IMPEDANCE_ROLES:
        raise ValueError(f"Unknown private impedance material role {role!r}")
    return _sentinel_material(grid, role)


def _electric_quadrants(owner: npt.NDArray[np.int32], axis: int, *, outside: int = -1):
    """Return cyclic surrounding-cell owner arrays and cell offsets for one E axis."""

    nx, ny, nz = owner.shape
    if axis == 0:
        padded = np.pad(owner, ((0, 0), (1, 1), (1, 1)), constant_values=outside)
        arrays = (
            padded[:, 0 : ny + 1, 0 : nz + 1],
            padded[:, 1 : ny + 2, 0 : nz + 1],
            padded[:, 1 : ny + 2, 1 : nz + 2],
            padded[:, 0 : ny + 1, 1 : nz + 2],
        )
        offsets = ((0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0))
    elif axis == 1:
        padded = np.pad(owner, ((1, 1), (0, 0), (1, 1)), constant_values=outside)
        arrays = (
            padded[0 : nx + 1, :, 0 : nz + 1],
            padded[0 : nx + 1, :, 1 : nz + 2],
            padded[1 : nx + 2, :, 1 : nz + 2],
            padded[1 : nx + 2, :, 0 : nz + 1],
        )
        offsets = ((-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1))
    else:
        padded = np.pad(owner, ((1, 1), (1, 1), (0, 0)), constant_values=outside)
        arrays = (
            padded[0 : nx + 1, 0 : ny + 1, :],
            padded[1 : nx + 2, 0 : ny + 1, :],
            padded[1 : nx + 2, 1 : ny + 2, :],
            padded[0 : nx + 1, 1 : ny + 2, :],
        )
        offsets = ((-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0))
    return arrays, offsets


def _component_valid_view(array: np.ndarray, component: int, grid):
    if component == 0:
        return array[0 : grid.nx, 0 : grid.ny + 1, 0 : grid.nz + 1]
    if component == 1:
        return array[0 : grid.nx + 1, 0 : grid.ny, 0 : grid.nz + 1]
    if component == 2:
        return array[0 : grid.nx + 1, 0 : grid.ny + 1, 0 : grid.nz]
    if component == 3:
        return array[0 : grid.nx + 1, 0 : grid.ny, 0 : grid.nz]
    if component == 4:
        return array[0 : grid.nx, 0 : grid.ny + 1, 0 : grid.nz]
    return array[0 : grid.nx, 0 : grid.ny, 0 : grid.nz + 1]


def _matched_faces(grid, component, reduced):
    """Yield the device cell and active part of each internal matched Yee cut."""
    matched = getattr(grid, "_matched_apertures", ())
    if not matched:
        return
    for port in (*grid.eigenmodesources, *grid.eigenmodereceivers):
        normal, plane = port.normal_axis, port.plane_index
        if port.port_index not in matched or not 0 < plane < grid.size[normal]:
            continue
        # Only tangential E and normal H lie on the cut. E along a physical
        # aperture rim retains the window's separate PEC condition.
        if component not in (*port.transverse_axes, normal + 3):
            continue
        face = [slice(plane, plane + 1)] * 3
        for axis, start, stop in zip(
            port.transverse_axes, port.transverse_start, port.transverse_stop
        ):
            node = component < 3 and component != axis
            rim = node and not (reduced and axis == reduced.invariant_axis)
            face[axis] = slice(start + int(rim), stop + int(node and not rim))
        yield normal, plane if port.direction == "+" else plane - 1, tuple(face)


def _assign_magnetic_component_ids(grid, owner, void_numid: int) -> None:
    """Void interior H and restore unconstrained interface H from the retained cell."""

    shapes = (
        (grid.nx + 1, grid.ny, grid.nz),
        (grid.nx, grid.ny + 1, grid.nz),
        (grid.nx, grid.ny, grid.nz + 1),
    )
    reduced = mode2d_geometry(config.get_model_config().mode)
    for axis, shape in enumerate(shapes):
        if reduced and f"H{'xyz'[axis]}" not in reduced.active_magnetic:
            continue
        padding = [(0, 0), (0, 0), (0, 0)]
        padding[axis] = (1, 1)
        # Outside the physical grid is neither retained dielectric (-1) nor
        # an impedance owner. At a symmetry cut through metal, normal H is
        # interior to the reflected body, not an exposed surface sample.
        padded = np.pad(owner, padding, constant_values=-2)
        low_slice = [slice(None), slice(None), slice(None)]
        high_slice = [slice(None), slice(None), slice(None)]
        low_slice[axis] = slice(0, shape[axis])
        high_slice[axis] = slice(1, shape[axis] + 1)
        low = padded[tuple(low_slice)]
        high = padded[tuple(high_slice)]
        target = grid.ID[3 + axis][tuple(slice(0, value) for value in shape)]
        has_metal = (low >= 0) | (high >= 0)
        has_retained = (low == -1) | (high == -1)
        for normal, device, face in _matched_faces(grid, axis + 3, reduced):
            cells = list(face)
            cells[normal] = slice(device, device + 1)
            # H normal to the aperture is interior to the continued wall.
            # The low/high arrays share storage, so only change the masks.
            has_metal[face] = owner[tuple(cells)] >= 0
            has_retained[face] = ~has_metal[face]
        if reduced:
            live = np.zeros(shape, dtype=bool)
            selection = [slice(None)] * 3
            selection[reduced.invariant_axis] = reduced.live_index
            live[tuple(selection)] = True
            has_metal &= live
        target[has_metal & ~has_retained] = void_numid
        interface = has_metal & has_retained
        for coord in np.argwhere(interface):
            if grid.materials[int(target[tuple(coord)])].is_pmc:
                # Preserve an explicit component constraint, including a
                # MagneticEdge with no corresponding PMC voxel in solid.
                continue
            cell = coord.copy()
            if high[tuple(coord)] >= 0:
                cell[axis] -= 1
            target[tuple(coord)] = component_material(grid, grid.solid[tuple(cell)], axis).numID


def _check_plane_wave_compatibility(
    plane_waves: Iterable,
    boundary_keys: set[tuple[int, int, int, int]],
    invariant_axis: int | None = None,
) -> None:
    """Require a homogeneous DPW whose TFSF box clears the impedance boundary."""

    if not plane_waves:
        return
    boundary_coordinates = np.asarray(
        [(i, j, k) for _, i, j, k in boundary_keys], dtype=np.int32
    ).reshape(-1, 3)
    for plane_wave in plane_waves:
        # The axial DPW samples the completed grid along its propagation
        # line when it is initialised.  An opaque impedance volume on
        # that line is not a valid layered background.  Vector/angle
        # DPWs instead carry an explicit homogeneous background and are
        # safe provided the scatterer is clear of the TFSF corrections.
        if plane_wave.axial:
            raise ValueError(
                "impedance volumes require a vector/angle plane wave with an "
                "explicit homogeneous background; axial plane waves sample the geometry"
            )
        corners = np.asarray(plane_wave.corners, dtype=np.int32)
        lower, upper = corners[:3], corners[3:]
        inside = np.all((boundary_coordinates > lower) & (boundary_coordinates < upper), axis=0)
        if invariant_axis is not None:
            # The 2D TFSF box spans the live layer (TM 0..1, TE 1..1).
            # Only the in-plane axes have injection faces to clear.
            inside[invariant_axis] = True
        if not inside.all():
            raise ValueError(
                "an impedance boundary illuminated by a plane wave must lie strictly "
                "inside its TFSF box"
            )


def _check_supported_configuration(
    grid, boundary_keys: set[tuple[int, int, int, int]], invariant_axis: int | None = None
) -> None:
    if config.sim_config.general["solver"] not in ("cpu", "cuda", "metal"):
        raise ValueError("impedance volumes require the CPU, CUDA or Metal solver")
    from gprMax.subgrids.grid import SubGridBaseGrid

    if isinstance(grid, SubGridBaseGrid):
        raise ValueError("impedance volumes are not yet supported in subgrids")
    if getattr(grid, "is_distributed", False) is True:
        raise ValueError("impedance volumes are not yet supported with MPI domain decomposition")
    if config.sim_config.general.get("subgrid", False):
        raise ValueError("impedance volumes are not yet supported in subgridded models")
    if grid.thinwires:
        raise ValueError("impedance volumes cannot yet share a grid with thin wires")
    _check_plane_wave_compatibility(grid.discreteplanewaves, boundary_keys, invariant_axis)
    validate_impedance_sources(grid, boundary_keys)


def validate_impedance_sources(grid, boundary_keys=None) -> None:
    """Check source locations at compilation and after a scan or study moves them."""
    from gprMax.impedance_pml import _edge_cells

    def check_interior(key):
        material = grid.materials[int(grid.ID[key])]
        if getattr(material, "impedance_role", None) == "volume-void":
            raise ValueError(
                f"A source or network terminal lies inside an opaque impedance volume at {key[1:]}"
            )

    # A study or scan can replace the nominal dipole coordinates before
    # the first shot. Model.build checks those positions after every move.
    # Voltage sources, transmission lines and network terminals stay fixed.
    defer_dipoles = boundary_keys is not None and (
        any(getattr(grid, "srcsteps", ())) or getattr(config.sim_config, "study", None) is not None
    )
    writers = [*grid.voltagesources, *grid.transmissionlines, *grid.networkterminals]
    if not defer_dipoles:
        writers.extend(grid.hertziandipoles)
        for source in getattr(grid, "magneticdipoles", ()):
            key = ("xyz".index(source.polarisation.lower()), *map(int, source.coord))
            if key in getattr(grid, "impedance_sheets", {}):
                raise ValueError("A magnetic dipole overlaps an impedance sheet's normal H sample")
            check_interior((3 + key[0], *key[1:]))

    from gprMax.terminal_geometry import terminal_edges

    for writer in writers:
        polarisation = getattr(writer, "polarisation", "").lower()
        coord = getattr(writer, "coord", None)
        if polarisation in ("x", "y", "z") and coord is not None:
            for coord in terminal_edges(writer):
                key = ("xyz".index(polarisation), *(int(value) for value in coord))
                check_interior(key)
                if boundary_keys is not None:
                    on_wall = key in boundary_keys
                else:
                    # Avoid retaining the complete Python set of boundary edges
                    # between shots. Four incident cells suffice for a volume.
                    on_wall = key in grid.impedance_surfaces.split_edges or any(
                        int(grid.solid[cell]) in grid.impedance_marker_models
                        for cell in _edge_cells(grid, key[0], key[1:])
                    )
                if on_wall:
                    raise ValueError(
                        "an electric source/network terminal overlaps an impedance edge"
                    )


class ImpedanceSurfaceSystem:
    """Packed sparse boundary records and local per-port Foster state."""

    def __init__(
        self,
        *,
        edge_info,
        edge_params,
        edge_runtime,
        edge_fraction,
        h_info,
        h_weight,
        port_info,
        port_g,
        port_g_over_Z0,
        port_inv_Z0,
        port_normal,
        port_area,
        model_info,
        model_f,
        model_q,
        model_Z0,
        state_y,
        model_ids,
        edge_dispersion=None,
        pole_offsets=None,
        pole_coeffs=None,
        state_p=None,
    ):
        self.edge_info = edge_info
        self.edge_params = edge_params
        self.edge_runtime = edge_runtime
        self.edge_fraction = edge_fraction
        self.h_info = h_info
        self.h_weight = h_weight
        self.port_info = port_info
        self.port_g = port_g
        self.port_g_over_Z0 = port_g_over_Z0
        self.port_inv_Z0 = port_inv_Z0
        self.port_normal = port_normal
        self.port_area = port_area
        self.model_info = model_info
        self.model_f = model_f
        self.model_q = model_q
        self.model_Z0 = model_Z0
        self.state_y = state_y
        self.model_ids = tuple(model_ids)
        # S = epsilon0 * retained_area * T is a boundary-owned bulk history.
        # Store complex values as real/imaginary pairs in the field precision,
        # so the same sparse kernel handles Debye and complex Lorentz poles.
        dtype = edge_runtime.dtype
        self.edge_dispersion = (
            np.empty((0, 2), dtype=dtype) if edge_dispersion is None else edge_dispersion
        )
        self.pole_offsets = np.empty(0, dtype=np.int32) if pole_offsets is None else pole_offsets
        self.pole_coeffs = np.empty((0, 6), dtype=dtype) if pole_coeffs is None else pole_coeffs
        self.split = None
        self.split_edges = frozenset()
        self.state_p = (
            np.zeros((len(self.pole_coeffs), 2), dtype=dtype) if state_p is None else state_p
        )

    @property
    def edge_count(self) -> int:
        return int(self.edge_info.shape[0])

    @property
    def port_count(self) -> int:
        return int(self.port_info.shape[0])

    def reset(self) -> None:
        if self.split is not None:
            self.split.extra_e.fill(0)
            self.split.extra_h.fill(0)
        self.state_y.fill(0)
        self.state_p.fill(0)
        self._pending_pml_rhs = None
        self._pending_modal_delta = None

    def capture_modal_source(self, grid, source, iteration):
        """Collect modal forcing for the implicit solve without modifying old E.

        Native modal kernels use dense curl coefficients, which are zero on
        held SIBC rows. A source-only coefficient table supplies A/den/dn on
        those rows and zero elsewhere. The resulting solved E increment is
        applied after the sparse solve together with its ADE correction.
        """
        normal = int(source.normal_axis)
        indices = np.flatnonzero(
            (self.edge_info[:, 0] != normal) & (self.edge_info[:, normal + 1] == source.plane_index)
        )
        if not len(indices):
            return
        if not hasattr(self, "_modal_source_tables"):
            self._modal_source_tables = {}
        if normal not in self._modal_source_tables:
            ids = np.zeros(self.edge_count, dtype=grid.ID.dtype)
            coefficients = list(np.zeros_like(grid.updatecoeffsE))
            material_rows = {}
            for index, edge in enumerate(self.edge_info):
                if edge[0] == normal:
                    continue
                area = float(self.edge_fraction[index]) * float(
                    np.prod(np.delete(grid.dl, edge[0]))
                )
                coefficient = area * float(self.edge_runtime[index, 1]) / grid.dl[normal]
                if coefficient not in material_rows:
                    row = np.zeros(grid.updatecoeffsE.shape[1], dtype=grid.updatecoeffsE.dtype)
                    row[normal + 1] = coefficient
                    material_rows[coefficient] = len(coefficients)
                    coefficients.append(row)
                ids[index] = material_rows[coefficient]
            self._modal_source_tables[normal] = ids, np.ascontiguousarray(coefficients)
        edges = self.edge_info[indices, :4]
        held = []
        for component, field in enumerate((grid.Ex, grid.Ey, grid.Ez)):
            selection = np.flatnonzero(edges[:, 0] == component)
            points = tuple(edges[selection, 1:].T)
            held.append((field, points, field[points].copy(), selection))
            field[points] = 0
        id_points = tuple(edges.T)
        original_ids = grid.ID[id_points].copy()
        coefficients = grid.updatecoeffsE
        delta = np.zeros(len(indices), dtype=self.edge_runtime.dtype)
        try:
            source_ids, grid.updatecoeffsE = self._modal_source_tables[normal]
            grid.ID[id_points] = source_ids[indices]
            source.update_eigenmode_electric(iteration, grid)
            for field, points, _, selection in held:
                delta[selection] = field[points]
        finally:
            grid.ID[id_points] = original_ids
            grid.updatecoeffsE = coefficients
            for field, points, values, _ in held:
                field[points] = values
        if getattr(self, "_pending_modal_delta", None) is None:
            self._pending_modal_delta = np.zeros(self.edge_count, dtype=self.edge_runtime.dtype)
        self._pending_modal_delta[indices] += delta

    @contextmanager
    def capture_electric_pml(self, grid):
        """Collect native PML circulation without changing the physical old E.

        Electric PML kernels read only H and their own convolution histories.
        Temporarily zeroing the held boundary E therefore gives the additive
        correction directly, without subtracting nearly equal field values.
        """
        indices = getattr(self, "pml_edge_indices", ())
        if not len(indices):
            yield
            return
        edges = self.edge_info[indices, :4]
        held = []
        for component, field in enumerate((grid.Ex, grid.Ey, grid.Ez)):
            selection = np.flatnonzero(edges[:, 0] == component)
            points = tuple(edges[selection, 1:].T)
            held.append((field, points, field[points].copy(), selection))
            field[points] = 0
        correction = np.zeros(len(indices), dtype=self.edge_runtime.dtype)
        try:
            yield
            for field, points, _, selection in held:
                correction[selection] = field[points]
            self._pending_pml_rhs = correction * self.pml_edge_scale
        finally:
            for field, points, values, _ in held:
                field[points] = values

    def _electric_correction_states(self):
        """Map an additive solved E increment to its trapezoidal histories."""
        if not hasattr(self, "_correction_states"):
            edge_indices, state_indices, weights = [], [], []
            for edge_index, edge in enumerate(self.edge_info):
                for port in range(int(edge[6]), int(edge[6] + edge[7])):
                    model, start = self.port_info[port]
                    count, coefficient = self.model_info[model]
                    edge_indices.extend([edge_index] * count)
                    state_indices.extend(range(start, start + count))
                    weights.extend(
                        self.model_q[coefficient : coefficient + count]
                        * (0.5 * self.port_inv_Z0[port])
                    )
            self._correction_states = (
                np.asarray(edge_indices, dtype=np.intp),
                np.asarray(state_indices, dtype=np.intp),
                np.asarray(weights, dtype=self.edge_runtime.dtype),
            )
        return self._correction_states

    def apply_electric_correction(self, grid, edge_indices, delta_e, *, update_fields=True):
        """Add solved forcing and its exact linear Foster/polarization response.

        For a circulation forcing r, delta_e = r / denominator. Correcting
        y by q*delta_e/(2*Z0) is algebraically identical to including r in the
        implicit edge solve; treating it as a change to E_old is not.
        """
        edge_indices = np.asarray(edge_indices, dtype=np.intp)
        delta_e = np.asarray(delta_e, dtype=self.edge_runtime.dtype)
        if update_fields:
            edges = self.edge_info[edge_indices, :4]
            for component, field in enumerate((grid.Ex, grid.Ey, grid.Ez)):
                selection = edges[:, 0] == component
                field[tuple(edges[selection, 1:].T)] += delta_e[selection]
        if self.state_y.size:
            full_delta = np.zeros(self.edge_count, dtype=self.edge_runtime.dtype)
            full_delta[edge_indices] = delta_e
            rows, states, weights = self._electric_correction_states()
            self.state_y[states] += weights * full_delta[rows]
        if self.pole_coeffs.size:
            for row, increment in zip(edge_indices, delta_e):
                start, stop = self.pole_offsets[row : row + 2]
                self.state_p[start:stop] -= self.pole_coeffs[start:stop, 2:4] * increment

    def polarization_admittance(self, edge_index: int, theta: float) -> complex:
        """Exact harmonic bulk-polarization load relative to midpoint-time E.

        The real-output recurrence is S' = f*S + b*(E_old-E_new),
        Phi = Re(c*S). Both conjugate branches are needed for Lorentz poles;
        taking the real part of a complex-frequency transfer is incorrect.
        The instantaneous and Drude conductivity terms are included here,
        leaving edge_params as the physical epsilon-infinity/sigma masses.
        """
        if not self.pole_coeffs.size:
            return 0j
        start, stop = self.pole_offsets[edge_index : edge_index + 2]
        coefficients = self.pole_coeffs[start:stop].astype(np.float64)
        f = coefficients[:, 0] + 1j * coefficients[:, 1]
        b = coefficients[:, 2] + 1j * coefficients[:, 3]
        c = coefficients[:, 4] + 1j * coefficients[:, 5]
        z = np.exp(1j * theta)
        cb = c * b
        transfer = 0.5 * np.sum(cb / (z - f) + cb.conj() / (z - f.conj()))
        plus, minus = self.edge_dispersion[edge_index].astype(np.float64)
        return complex(
            1j * np.sin(theta / 2) * (plus + minus - 2 * transfer)
            + np.cos(theta / 2) * (plus - minus)
        )

    @staticmethod
    def _field(fields, component, i, j, k):
        return fields[component][i, j, k]

    def _update_python(self, grid) -> None:
        electric = (grid.Ex, grid.Ey, grid.Ez)
        magnetic = (grid.Hx, grid.Hy, grid.Hz)
        for edge_index, edge in enumerate(self.edge_info):
            component, i, j, k, h_start, h_count, port_start, port_count = edge
            if not 1 <= port_count <= 2:
                raise ValueError("surface-impedance boundary edges require one or two local ports")
            ei = self.split.edge_trace[edge_index] if self.split is not None else -1
            e_old = float(self.split.extra_e[ei] if ei >= 0 else electric[component][i, j, k])
            r_h = 0.0
            for h_index in range(h_start, h_start + h_count):
                h_component, hi, hj, hk = self.h_info[h_index]
                trace = self.split.h_trace[h_index] if self.split is not None else -1
                h = self.split.extra_h[trace] if trace >= 0 else magnetic[h_component][hi, hj, hk]
                r_h += self.h_weight[h_index] * h
            old_e_coefficient, inverse_denominator = self.edge_runtime[edge_index]
            rhs = old_e_coefficient * e_old + r_h
            if self.pole_coeffs.size:
                start, stop = self.pole_offsets[edge_index : edge_index + 2]
                coefficients = self.pole_coeffs[start:stop]
                states = self.state_p[start:stop]
                rhs -= float(
                    np.sum(
                        coefficients[:, 4] * states[:, 0] - coefficients[:, 5] * states[:, 1],
                        dtype=np.float64,
                    )
                )
            histories = []
            for port_index in range(port_start, port_start + port_count):
                model_index, state_start = self.port_info[port_index]
                state_count, _ = self.model_info[model_index]
                section = slice(state_start, state_start + state_count)
                history = float(np.sum(self.state_y[section], dtype=np.float64))
                histories.append(history)
                rhs -= self.port_g_over_Z0[port_index] * history
            e_new = rhs * inverse_denominator
            if ei >= 0:
                self.split.extra_e[ei] = e_new
            else:
                electric[component][i, j, k] = e_new
            if self.pole_coeffs.size:
                old_real = states[:, 0].copy()
                old_imag = states[:, 1].copy()
                states[:, 0] = (
                    coefficients[:, 0] * old_real
                    - coefficients[:, 1] * old_imag
                    + coefficients[:, 2] * (e_old - e_new)
                )
                states[:, 1] = (
                    coefficients[:, 1] * old_real
                    + coefficients[:, 0] * old_imag
                    + coefficients[:, 3] * (e_old - e_new)
                )
            midpoint_e = 0.5 * (e_new + e_old)
            for history, port_index in zip(
                histories,
                range(port_start, port_start + port_count),
            ):
                model_index, state_start = self.port_info[port_index]
                state_count, coefficient_start = self.model_info[model_index]
                if not state_count:
                    continue
                section = slice(state_start, state_start + state_count)
                coefficients = slice(
                    coefficient_start,
                    coefficient_start + state_count,
                )
                current = (midpoint_e - history) * self.port_inv_Z0[port_index]
                self.state_y[section] = (
                    self.model_f[coefficients] * self.state_y[section]
                    + self.model_q[coefficients] * current
                )

    def update(self, grid, *, advance=None) -> None:
        """Wrap the CPU or shared-memory binary64 edge solve in aperture and drive corrections."""
        # A virtual guide owns its aperture E and detached rear. Preserve
        # those completed values without changing the physical sparse rows,
        # which modal extraction and metadata still need on reused runs.
        frozen = getattr(self, "virtual_frozen_edges", None)
        held = []
        held_states = []
        if frozen is not None and len(frozen):
            for component, field in enumerate((grid.Ex, grid.Ey, grid.Ez)):
                points = frozen[frozen[:, 0] == component, 1:]
                indices = tuple(points.T)
                held.append((field, indices, field[indices].copy()))
            if getattr(self, "_frozen_state_key", None) is not frozen:
                coordinates = {tuple(edge) for edge in frozen}
                frozen_rows = [
                    index
                    for index, edge in enumerate(self.edge_info)
                    if tuple(edge[:4]) in coordinates
                ]
                rows, states, _ = self._electric_correction_states()
                self._frozen_y = states[np.isin(rows, frozen_rows)]
                self._frozen_p = np.asarray(
                    [
                        pole
                        for row in frozen_rows
                        for pole in (
                            range(*self.pole_offsets[row : row + 2])
                            if self.pole_coeffs.size
                            else ()
                        )
                    ],
                    dtype=np.intp,
                )
                self._frozen_state_key = frozen
            held_states = [
                (self.state_y, self._frozen_y, self.state_y[self._frozen_y].copy()),
                (self.state_p, self._frozen_p, self.state_p[self._frozen_p].copy()),
            ]
        try:
            if advance is None:
                advance = self._advance
            advance(grid)
            rhs = getattr(self, "_pending_pml_rhs", None)
            if rhs is not None:
                indices = self.pml_edge_indices
                self.apply_electric_correction(grid, indices, rhs * self.edge_runtime[indices, 1])
            delta = getattr(self, "_pending_modal_delta", None)
            if delta is not None:
                indices = np.flatnonzero(delta)
                self.apply_electric_correction(grid, indices, delta[indices])
        finally:
            self._pending_pml_rhs = None
            self._pending_modal_delta = None
            for field, indices, values in held:
                field[indices] = values
            for state, indices, values in held_states:
                state[indices] = values

    def _advance(self, grid) -> None:
        if not self.edge_count:
            return
        if _cython_update is None:
            self._update_python(grid)
            return
        polarization = (
            (self.pole_offsets, self.pole_coeffs, self.state_p) if self.pole_coeffs.size else ()
        )
        traces = ()
        if self.split is not None:
            polarization = polarization or (None, None, None)
            traces = (self.split.edge_trace, self.split.h_trace, self.split.extra_e, self.split.extra_h)
        _cython_update(
            config.get_model_config().ompthreads,
            self.edge_info,
            self.edge_runtime,
            self.h_info,
            self.h_weight,
            self.port_info,
            self.port_g_over_Z0,
            self.port_inv_Z0,
            self.model_info,
            self.model_f,
            self.model_q,
            self.state_y,
            grid.Ex,
            grid.Ey,
            grid.Ez,
            grid.Hx,
            grid.Hy,
            grid.Hz,
            *polarization,
            *traces,
        )


def compile_impedance_surfaces(grid) -> ImpedanceSurfaceSystem | None:
    """Compile impedance volumes and sheets into sparse boundary edge/port records."""

    if not grid.impedance_marker_models:
        grid.impedance_surfaces = None
        return None

    sheet_ids = set(getattr(grid, "impedance_sheets", {}).values())
    material_ids = set(np.unique(grid.solid).tolist())
    used_markers = [
        (marker_numid, ID)
        for marker_numid, ID in grid.impedance_marker_models.items()
        if marker_numid in material_ids or ID in sheet_ids
    ]
    model_ids = tuple(dict.fromkeys(ID for _, ID in used_markers))
    model_index = {ID: index for index, ID in enumerate(model_ids)}
    owner = np.full(grid.solid.shape, -1, dtype=np.int32)
    for marker_numid, ID in used_markers:
        owner[grid.solid == marker_numid] = model_index[ID]
    occupied = np.argwhere(owner >= 0)
    if not occupied.size and not sheet_ids:
        grid.impedance_surfaces = None
        return None
    reduced = mode2d_geometry(config.get_model_config().mode)
    if reduced:
        section = np.take(grid.solid, 0, axis=reduced.invariant_axis)
        if not np.all(grid.solid == np.expand_dims(section, reduced.invariant_axis)):
            raise ValueError(
                "2-D impedance geometry and retained materials must be uniform "
                "across the invariant-axis storage layers; extrude volumes "
                "through the full invariant dimension using float('inf')."
            )
    if occupied.size:
        minimum = occupied.min(axis=0)
        maximum = occupied.max(axis=0)
    symmetry = grid.symmetry_boundaries
    for axis, letter in enumerate("xyz"):
        if not occupied.size or (reduced and axis == reduced.invariant_axis):
            continue
        faces = (f"{letter}0", f"{letter}max")
        mirrored = tuple(symmetry.get(face) in ("pec", "pmc") for face in faces)
        touches = (minimum[axis] == 0, maximum[axis] == owner.shape[axis] - 1)
        continued = tuple(grid.pmls["thickness"][face] > 0 for face in faces)
        for face, contact, mirror, continuation in zip(faces, touches, mirrored, continued):
            if contact and not (mirror or continuation):
                raise ValueError(
                    "an impedance volume must have at least one retained cell on every "
                    f"non-symmetry side; it touches domain face {face}"
                )

    hold = _sentinel_material(grid, "surface-hold")
    void = _sentinel_material(grid, "volume-void")
    _assign_magnetic_component_ids(grid, owner, void.numID)

    cuts, upper_faces = sheet_edge_cuts(grid, owner, model_index, reduced)
    edge_trace = []
    h_trace = []
    upper_index = {key: i for i, key in enumerate(upper_faces)}
    masks = []
    extra_count = 0
    edge_records = []
    edge_params = []
    edge_fractions = []
    edge_dispersion = []
    pole_offsets = [0]
    pole_coeffs = []
    material_dispersion = {}
    h_records = []
    h_weights = []
    port_models = []
    port_g = []
    port_normals = []
    port_areas = []
    boundary_keys = set()
    pec_contact_count = 0
    pec_contact_examples = []
    dl = np.asarray((grid.dx, grid.dy, grid.dz), dtype=np.float64)
    e0 = float(config.sim_config.em_consts["e0"])
    side_b = (-1, 1, 1, -1)
    side_c = (-1, -1, 1, 1)
    across_b = (1, 0, 3, 2)
    across_c = (3, 2, 1, 0)

    for axis in range(3):
        if reduced and f"E{'xyz'[axis]}" not in reduced.active_electric:
            continue
        b_axis = (axis + 1) % 3
        c_axis = (axis + 2) % 3
        quadrants, offsets = _electric_quadrants(owner, axis, outside=-2)
        metal = tuple(value >= 0 for value in quadrants)
        count = sum(value.astype(np.uint8) for value in metal)
        physical_count = sum((value != -2).astype(np.uint8) for value in quadrants)
        target = _component_valid_view(grid.ID[axis], axis, grid)
        eligible = np.ones(count.shape, dtype=bool)
        if reduced:
            eligible[:] = False
            selection = [slice(None)] * 3
            selection[reduced.invariant_axis] = reduced.live_index
            eligible[tuple(selection)] = True
        target[(count == physical_count) & eligible] = void.numID

        candidates = (count > 0) & (count < physical_count)
        for component, *point in cuts:
            if component != axis:
                continue
            # Tangential E on a PEC exterior remains zero, even where the
            # sheet ends. A PMC symmetry plane has a half-sized contour.
            if any(
                (not reduced or d != reduced.invariant_axis)
                and point[d] in (0, owner.shape[d])
                and symmetry.get("xyz"[d] + ("0" if point[d] == 0 else "max")) != "pmc"
                for d in (b_axis, c_axis)
            ):
                continue
            candidates[tuple(point)] = True
        # Reflect the *material* stencil across the cut, leaving the actual
        # magnetic samples on their staggered sides. Only mixed edges can
        # change classification. Never overwrite the shared quadrant views
        # or the user geometry on the detached side of a port.
        matched_edges = {}
        for normal, device, face in _matched_faces(grid, axis, reduced):
            start = np.array([s.start for s in face])
            mirror = across_b if normal == b_axis else across_c
            samples = tuple(
                q if start[normal] + offset[normal] == device else mirror[q]
                for q, offset in enumerate(offsets)
            )
            for xyz in np.argwhere(candidates[face] & eligible[face]) + start:
                matched_edges[tuple(xyz)] = normal, device, samples
        for coord_array in np.argwhere(candidates & eligible):
            coord = tuple(int(value) for value in coord_array)
            cut = matched_edges.get(coord)
            qowners = [int(values[coord]) for values in quadrants]
            material_offsets = offsets
            if cut is not None:
                normal, device, samples = cut
                physical = tuple(q for q, v in enumerate(qowners) if v == -1)
                if (axis, *coord) in cuts or len(sectors(physical, 0)) > 1:
                    raise ValueError(
                        "Keep impedance sheets and diagonal impedance contacts outside the modal window"
                    )
                # Both halves of the contour use the device cell, including
                # its retained dielectric and any bulk dispersion.
                qowners = [qowners[q] for q in samples]
                material_offsets = [offsets[q] for q in samples]
                if not any(v >= 0 for v in qowners):
                    continue
                if -1 not in qowners:
                    target[coord] = void.numID
                    continue
            # Keep every geometric boundary edge in compatibility checks,
            # including edges subsequently constrained by PEC.
            boundary_keys.add((axis, *coord))
            # On a PMC symmetry plane the contour closes with H_t=0. Keep
            # only physical quadrants: their half area and half port lengths
            # give the same E update as odd-H images, without counting image
            # surface area or allocating duplicate surface-current states.
            # PEC symmetry E IDs are preserved by the constraint branch below.
            retained = [index for index, value in enumerate(qowners) if value == -1]
            retained_materials = {}
            for quadrant in retained:
                cell = tuple(coord[dim] + material_offsets[quadrant][dim] for dim in range(3))
                material = grid.materials[int(grid.solid[cell])]
                # Directional geometry now stores an anisotropic material in
                # solid (older geometry used a dielectric-smoothed average).
                # This scalar boundary compiler cannot resolve its conductor
                # axis. Preserve the guard for both material representations.
                if material.type in ("dielectric-smoothed", "anisotropic") and (
                    material.is_pec or material.is_pmc
                ):
                    raise ValueError(
                        "impedance-volume boundary does not yet support directional "
                        "PEC/PMC mixtures; use isotropic PEC/PMC volumes"
                    )
                retained_materials[quadrant] = component_material(grid, material.numID, axis)

            walls = cuts.get((axis, *coord), {})
            pec_quadrants = [q for q, material in retained_materials.items() if material.is_pec]
            existing_material = grid.materials[int(target[coord])]
            # A diagonal contact or two cuts through a dual face can
            # isolate a live sector even when another sector contains PEC.
            blocked = 0
            if walls:
                sides = ((b_axis, -1), (c_axis, 1), (b_axis, 1), (c_axis, -1))
                blocked = sum(1 << q for q, side in enumerate(sides) if side in walls)
            groups = sectors(tuple(retained), blocked)
            if pec_quadrants or existing_material.is_pec:
                # Store a PEC sector in the dense field even when a later
                # impedance primitive overwrote its component ID.
                target[coord] = (
                    existing_material.numID
                    if existing_material.is_pec
                    else retained_materials[pec_quadrants[0]].numID
                )
                if len(pec_quadrants) == 1 and len(retained) == 3:
                    opposite = (pec_quadrants[0] + 2) % 4
                    if qowners[opposite] >= 0:
                        pec_contact_count += 1
                        if len(pec_contact_examples) < 3:
                            pec_contact_examples.append(f"E{'xyz'[axis]} at {coord}")
                # An explicit PEC edge or plate constrains the entire
                # component. An incident PEC voxel only clamps its sector.
                if (
                    len(groups) == 1
                    or not pec_quadrants
                    or (existing_material.is_pec and explicit_electric_edge(grid, axis, coord))
                ):
                    continue

            if len(groups) > 1:
                primary = [q for group in groups if any(p in group for p in pec_quadrants) for q in group]
                primary_mask = sum(1 << q for q in (primary or groups[0]))
            for part, retained in enumerate(groups):
                # A PEC backing cannot short the opposite sheet face. Keep
                # the zero value in dense storage for clamped quadrants and
                # put every disconnected, live sector in a separate field.
                if pec_quadrants and any(q in pec_quadrants for q in retained):
                    continue
                secondary = part > 0 or bool(pec_quadrants)
                if secondary:
                    masks.append((primary_mask, sum(1 << q for q in retained)))
                m_eps = 0.0
                m_sigma = 0.0
                local_h = {}
                local_ports = {}
                dispersive_areas = {}
                quarter_area = dl[b_axis] * dl[c_axis] / 4

                for quadrant in retained:
                    material = retained_materials[quadrant]
                    if getattr(material, "poles", 0):
                        dispersive_areas[material.numID] = (
                            dispersive_areas.get(material.numID, 0.0) + quarter_area
                        )
                    m_eps += e0 * float(material.er) * quarter_area
                    m_sigma += float(material.se) * quarter_area

                    hcoord = list(coord)
                    if side_b[quadrant] < 0:
                        hcoord[b_axis] -= 1
                    upper = side_c[quadrant] > 0 and (c_axis, side_b[quadrant]) in walls
                    hkey = ((c_axis, *hcoord), upper)
                    local_h[hkey] = local_h.get(hkey, 0.0) + side_b[quadrant] * dl[c_axis] / 2

                    hcoord = list(coord)
                    if side_c[quadrant] < 0:
                        hcoord[c_axis] -= 1
                    upper = side_b[quadrant] > 0 and (b_axis, side_c[quadrant]) in walls
                    hkey = ((b_axis, *hcoord), upper)
                    local_h[hkey] = local_h.get(hkey, 0.0) - side_c[quadrant] * dl[b_axis] / 2

                    neighbour = across_b[quadrant]
                    wall = walls.get((b_axis, side_c[quadrant]), qowners[neighbour])
                    if wall >= 0:
                        key = (b_axis, side_b[quadrant], wall)
                        local_ports[key] = local_ports.get(key, 0.0) + dl[c_axis] / 2
                    neighbour = across_c[quadrant]
                    wall = walls.get((c_axis, side_b[quadrant]), qowners[neighbour])
                    if wall >= 0:
                        key = (c_axis, side_c[quadrant], wall)
                        local_ports[key] = local_ports.get(key, 0.0) + dl[b_axis] / 2

                h_start = len(h_records)
                for (key, upper), weight in sorted(local_h.items()):
                    h_component, hi, hj, hk = key
                    if reduced and f"H{'xyz'[h_component]}" not in reduced.active_magnetic:
                        continue
                    if cut is not None and h_component != normal:
                        # The auxiliary half of the loop samples the device
                        # material even when the detached host contains PMC.
                        h_cell = [hi, hj, hk]
                        h_cell[normal] = device
                        material_id = grid.ID[3 + h_component, *h_cell]
                    else:
                        material_id = upper_faces[key] if upper else grid.ID[3 + h_component, hi, hj, hk]
                    h_material = grid.materials[int(material_id)]
                    # Prune only a known-zero term of the existing circulation.
                    # PMC remains a retained electric material: neither area nor
                    # surface-current ports change when an H sample is clamped.
                    if h_material.is_pmc:
                        continue
                    h_trace.append(upper_index[key] if upper else -1)
                    h_records.append(key)
                    h_weights.append(weight)
                port_start = len(port_models)
                for (normal_axis, normal_sign, surface_model), length in sorted(local_ports.items()):
                    port_models.append(surface_model)
                    port_g.append(-length)
                    port_normals.append((normal_axis, normal_sign))
                    port_areas.append(length * dl[axis])
                if not 1 <= len(local_ports) <= 2:
                    raise RuntimeError(
                        "an impedance boundary sector must have one or two surface ports"
                    )

                edge_trace.append(extra_count if secondary else -1)
                extra_count += int(secondary)
                edge_records.append(
                    (
                        axis,
                        *coord,
                        h_start,
                        len(h_records) - h_start,
                        port_start,
                        len(local_ports),
                    )
                )
                edge_params.append((m_eps / grid.dt + m_sigma / 2, m_eps / grid.dt - m_sigma / 2))
                correction = np.zeros(2, dtype=np.float64)
                for material_id, area in sorted(dispersive_areas.items()):
                    if material_id not in material_dispersion:
                        material = grid.materials[material_id]
                        # Compilation precedes the dense coefficient-table build.
                        # Reuse its constitutive calculation once per material;
                        # recalculation later is idempotent, including Drude sigma.
                        material.calculate_update_coeffsE(grid)
                        base_plus = e0 * float(material.er) / grid.dt + float(material.se) / 2
                        base_minus = e0 * float(material.er) / grid.dt - float(material.se) / 2
                        delta = np.asarray(
                            (1 / material.srce - base_plus, material.CA / material.srce - base_minus)
                        )
                        n = material.poles
                        f = material.eqt[:n]
                        b = e0 * material.zt[:n]
                        c = material.eqt2[:n]
                        coefficients = np.column_stack((f.real, f.imag, b.real, b.imag, c.real, c.imag))
                        material_dispersion[material_id] = (delta, coefficients)
                    delta, coefficients = material_dispersion[material_id]
                    correction += area * delta
                    coefficients = coefficients.copy()
                    coefficients[:, 2:4] *= area
                    pole_coeffs.extend(coefficients)
                edge_dispersion.append(correction)
                pole_offsets.append(len(pole_coeffs))
                edge_fractions.append(len(retained) / 4)
                if not secondary:
                    target[coord] = hold.numID

    _check_supported_configuration(grid, boundary_keys, reduced.invariant_axis if reduced else None)

    marker_ids = np.asarray(tuple(grid.impedance_marker_models), dtype=np.uint32)
    for component in range(6):
        view = _component_valid_view(grid.ID[component], component, grid)
        if reduced:
            active = np.zeros(view.shape, dtype=bool)
            name = ("E" if component < 3 else "H") + "xyz"[component % 3]
            if name in (*reduced.active_electric, *reduced.active_magnetic):
                selection = [slice(None)] * 3
                selection[reduced.invariant_axis] = reduced.live_index
                active[tuple(selection)] = True
            # Marker IDs on inactive storage components must also disappear;
            # they never acquire a sparse row or a surface-current history.
            view[np.isin(view, marker_ids) & ~active] = void.numID
        if np.isin(view, marker_ids).any():
            raise RuntimeError("impedance marker material survived component compilation")

    real_dtype = np.dtype(config.sim_config.dtypes["float_or_double"])
    discrete = [grid.surface_impedance_models[ID].discretise(grid.dt) for ID in model_ids]
    model_info = np.zeros((len(discrete), 2), dtype=np.int32)
    f_values = []
    q_values = []
    coefficient_offset = 0
    for index, item in enumerate(discrete):
        order = item.G.size
        diagonal_f = np.diag(item.F)
        if not np.array_equal(item.F, np.diag(diagonal_f)):
            raise ValueError(
                f"surface-impedance model {model_ids[index]!r} cannot use the local "
                "Foster runtime because its discrete state matrix is not diagonal"
            )
        model_info[index] = (order, coefficient_offset)
        f_values.extend(diagonal_f)
        # Scale x_m by L_m so the boundary history is the direct local sum of
        # y_m and every independent pole advances as y'_m=f_m*y_m+q_m*K.
        q_values.extend(item.L * item.G)
        coefficient_offset += order

    port_info = np.zeros((len(port_models), 2), dtype=np.int32)
    state_offset = 0
    for index, surface_model in enumerate(port_models):
        order = int(model_info[surface_model, 0])
        port_info[index] = (surface_model, state_offset)
        state_offset += order

    model_Z0 = np.asarray([item.Z0 for item in discrete], dtype=np.float64)
    port_inv_Z0 = 1.0 / model_Z0[np.asarray(port_models, dtype=np.intp)]
    port_g_over_Z0 = np.asarray(port_g, dtype=np.float64) * port_inv_Z0
    edge_runtime = np.empty((len(edge_records), 2), dtype=np.float64)
    for edge_index, edge in enumerate(edge_records):
        port_start = edge[6]
        port_stop = port_start + edge[7]
        metric_admittance = float(np.sum(port_g_over_Z0[port_start:port_stop]))
        a_plus, a_minus = edge_params[edge_index]
        a_plus += edge_dispersion[edge_index][0]
        a_minus += edge_dispersion[edge_index][1]
        denominator = a_plus - 0.5 * metric_admittance
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("surface-impedance local edge solve has a non-positive denominator")
        edge_runtime[edge_index] = (
            a_minus + 0.5 * metric_admittance,
            1.0 / denominator,
        )

    def packed(values):
        array = np.asarray(values, dtype=real_dtype)
        return np.ascontiguousarray(array if array.size else np.zeros(1, dtype=real_dtype))

    system = ImpedanceSurfaceSystem(
        edge_info=np.ascontiguousarray(np.asarray(edge_records, dtype=np.int32).reshape(-1, 8)),
        edge_params=np.ascontiguousarray(np.asarray(edge_params, dtype=real_dtype).reshape(-1, 2)),
        edge_runtime=np.ascontiguousarray(edge_runtime, dtype=real_dtype),
        edge_fraction=np.ascontiguousarray(np.asarray(edge_fractions, dtype=real_dtype)),
        h_info=np.ascontiguousarray(np.asarray(h_records, dtype=np.int32).reshape(-1, 4)),
        h_weight=packed(h_weights),
        port_info=np.ascontiguousarray(port_info),
        port_g=packed(port_g),
        port_g_over_Z0=packed(port_g_over_Z0),
        port_inv_Z0=packed(port_inv_Z0),
        port_normal=np.ascontiguousarray(np.asarray(port_normals, dtype=np.int8).reshape(-1, 2)),
        port_area=packed(port_areas),
        model_info=np.ascontiguousarray(model_info),
        model_f=packed(f_values),
        model_q=packed(q_values),
        model_Z0=packed(model_Z0),
        state_y=np.zeros(max(state_offset, 1), dtype=real_dtype),
        model_ids=model_ids,
        edge_dispersion=(
            np.ascontiguousarray(edge_dispersion, dtype=real_dtype) if pole_coeffs else None
        ),
        pole_offsets=(np.asarray(pole_offsets, dtype=np.int32) if pole_coeffs else None),
        pole_coeffs=(np.ascontiguousarray(pole_coeffs, dtype=real_dtype) if pole_coeffs else None),
    )
    system.split_edges = frozenset(cuts)
    if extra_count or upper_faces:
        system.split = SplitTraces(system, edge_trace, h_trace, upper_faces, masks)
        system.split_edges = system.split_edges.union(
            tuple(edge[:4]) for edge in system.edge_info[system.split.edge_trace >= 0]
        )
        logger.info(
            f"Impedance contacts and sheets use {extra_count} extra E and "
            f"{len(upper_faces)} extra H samples [{grid.name}]."
        )
    grid.impedance_surfaces = system
    if grid.pmls["slabs"]:
        from gprMax.impedance_pml import prepare_impedance_pml

        prepare_impedance_pml(grid, system)
    if pec_contact_count:
        logger.warning(
            "PEC and surface-impedance voxels meet diagonally in edge-only contact "
            f"at {pec_contact_count} Yee edge(s) [{grid.name}]. "
            f"Examples: {'; '.join(pec_contact_examples)}. "
            "The shared E components are forced to zero by PEC. "
            "Verify that these edge-only contacts are intended."
        )
    logger.info(
        f"Compiled {system.edge_count} impedance boundary E edges and "
        f"{system.port_count} surface-current ports [{grid.name}]."
    )
    return system
