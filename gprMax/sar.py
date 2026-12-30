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

"""Frequency-domain specific absorption rate from tagged FDTD cells.

Geometry tags select cell-centred material and density data. The monitor
collects only the Yee electric edges needed by those cells, then collocates
their complex DFTs before computing absorbed power. Source normalisation and
mass-based spatial averaging follow collection; radiometry reuses the same
electric-field and absorbed-power path without requiring mass density.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import numpy.typing as npt

import gprMax.config as config
from gprMax.mode2d import mode2d_geometry

try:
    from gprMax.cython.ntff import accumulate_sparse_dft as _accumulate_sparse_dft
except ImportError:  # pragma: no cover - source tree before Cython compilation
    _accumulate_sparse_dft = None
from gprMax.ntff.conventions import (
    FORWARD_TRANSFORM_KERNEL,
    PHASOR_TIME_DEPENDENCE,
    engineering_dft,
)
from gprMax.ntff.frequency_domain import (
    HANN_END_FRACTION,
    _window,
    validate_nyquist_frequencies,
)
from gprMax.ports import (
    DEFAULT_INCIDENT_FLOOR_DB,
    DEFAULT_MINIMUM_WAVELENGTH_CELLS,
    evaluate_port_power_spectrum,
    minimum_wavelength_sampling,
    model_port_output_registry,
    port_output_registry,
    validate_spectrum_limit,
)
from gprMax.sar_averaging import apply_spatial_average_plan, build_spatial_average_plan
from gprMax.waveforms import sample_drive

if TYPE_CHECKING:
    from gprMax.grid.fdtd_grid import FDTDGrid
    from gprMax.model import Model


logger = logging.getLogger(__name__)


SOURCE_NORMALISATION_METADATA = {
    "VoltageSource": ("generator_voltage", "V"),
    "HertzianDipole": ("electric_current", "A"),
    "MagneticDipole": ("magnetic_current_moment", "V m"),
    "TransmissionLine": ("generator_voltage", "V"),
    "MagneticFrillSource": ("generator_voltage", "V"),
    "RationalNetworkTerminal": ("generator_voltage", "V"),
    "DiscretePlaneWave": ("incident_electric_field", "V/m"),
    "EigenmodeSource": ("modal_excitation_coefficient", "source-defined"),
}


EDGE_OFFSETS = {
    "Ex": np.asarray(((0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)), dtype=np.int32),
    "Ey": np.asarray(((0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)), dtype=np.int32),
    "Ez": np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), dtype=np.int32),
}


def edge_offsets_for_mode(mode: str) -> dict[str, npt.NDArray[np.int32]]:
    """Return active electric components and their cell-centre offsets.

    The three-dimensional four-edge formula is retained.  In TE mode the
    invariant-axis offset is collapsed to zero, so the four entries contain
    two duplicated pairs and their mean is exactly the arithmetic mean of the
    two genuine tangential edges on the live plane.  TM's only electric
    component is parallel to the invariant axis and its existing four offsets
    already lie entirely in the transverse cross-section.
    """

    geometry = mode2d_geometry(mode)
    if geometry is None:
        return {component: offsets.copy() for component, offsets in EDGE_OFFSETS.items()}
    selected = {}
    for component in geometry.active_electric:
        offsets = EDGE_OFFSETS[component].copy()
        if geometry.polarisation == "TE":
            offsets[:, geometry.invariant_axis] = 0
        selected[component] = offsets
    return selected


def _pml_cell_mask(grid: "FDTDGrid") -> npt.NDArray[np.bool_]:
    """Return cells occupied by boundary or internal PML coordinate stretching."""

    mask = np.zeros((grid.nx, grid.ny, grid.nz), dtype=bool)
    thickness = grid.pmls["thickness"]
    if thickness["x0"]:
        mask[: thickness["x0"], :, :] = True
    if thickness["xmax"]:
        mask[grid.nx - thickness["xmax"] :, :, :] = True
    if thickness["y0"]:
        mask[:, : thickness["y0"], :] = True
    if thickness["ymax"]:
        mask[:, grid.ny - thickness["ymax"] :, :] = True
    if thickness["z0"]:
        mask[:, :, : thickness["z0"]] = True
    if thickness["zmax"]:
        mask[:, :, grid.nz - thickness["zmax"] :] = True
    for spec in grid.pmls["internal_specs"]:
        lower = np.asarray((spec.xs, spec.ys, spec.zs), dtype=np.int64)
        upper = np.asarray((spec.xf, spec.yf, spec.zf), dtype=np.int64)
        if hasattr(grid, "lower_extent"):
            lower -= np.asarray(grid.lower_extent, dtype=np.int64)
            upper -= np.asarray(grid.lower_extent, dtype=np.int64)
        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, np.asarray(mask.shape, dtype=np.int64))
        if np.all(lower < upper):
            mask[
                lower[0] : upper[0],
                lower[1] : upper[1],
                lower[2] : upper[2],
            ] = True
    return mask


def _mpi_owned_edge_mask(grid, global_coordinates) -> npt.NDArray[np.bool_]:
    """Return which global Yee-edge coordinates are owned by one MPI rank."""

    global_coordinates = np.asarray(global_coordinates, dtype=np.int32)
    owned_lower = np.asarray(
        grid.lower_extent + grid.negative_halo_offset.astype(np.int32), dtype=np.int32
    )
    owned_upper = np.asarray(grid.upper_extent, dtype=np.int32)
    global_shape = np.asarray(grid.global_size, dtype=np.int32)
    owned = np.all(global_coordinates >= owned_lower, axis=1)
    for dimension in range(3):
        if owned_upper[dimension] == global_shape[dimension]:
            owned &= global_coordinates[:, dimension] <= owned_upper[dimension]
        else:
            owned &= global_coordinates[:, dimension] < owned_upper[dimension]
    return owned


@dataclass(frozen=True)
class SARSpec:
    """Deferred SAR request compiled after Yee material IDs are finalised."""

    output_id: str
    frequencies: tuple[float, ...]
    tags: tuple[str, ...]
    waveform_id: str | None
    target_amplitude: float
    spectrum_limit: float | str
    source_floor_db: float
    window: str
    averaging_masses: tuple[float, ...]
    normalisation: str
    port_id: str | None
    target_power: float | None
    target_flux: float | None
    owner: Any = None


@dataclass(frozen=True)
class SARResult:
    """Final frequency-domain SAR data for selected tagged cells.

    ``frequency`` is a vector in Hz; frequency-dependent cell data have shape
    ``(nfrequencies, ncells)``. ``cell_indices`` has shape ``(ncells, 3)`` in
    x/y/z index order, while tags, materials and density have shape
    ``(ncells,)``. The monitor's cell-index frame and origin distinguish
    main-grid indices from subgrid-local indices in the output metadata.
    Density is in kg/m3, absorbed power density in W/m3, and SAR in W/kg.
    Invalid frequency rows of the power-density and SAR arrays contain NaN.
    """

    frequency: npt.NDArray[np.floating]
    cell_indices: npt.NDArray[np.integer]
    tag_id: npt.NDArray[np.integer]
    material_id: npt.NDArray[np.integer]
    density: npt.NDArray[np.floating]
    source_spectrum: npt.NDArray[np.complexfloating]
    source_relative_db: npt.NDArray[np.floating]
    source_valid: npt.NDArray[np.bool_]
    incident_power: npt.NDArray[np.floating]
    incident_flux: npt.NDArray[np.floating]
    mesh_valid: npt.NDArray[np.bool_]
    valid: npt.NDArray[np.bool_]
    cells_per_wavelength: npt.NDArray[np.floating]
    limiting_material: npt.NDArray[np.str_]
    absorbed_power_density: npt.NDArray[np.floating]
    sar: npt.NDArray[np.floating]
    spatial_averages: tuple["SARSpatialAverageResult", ...]
    normalisation_scale: npt.NDArray[np.complexfloating]
    normalising_power: npt.NDArray[np.floating]


@dataclass(frozen=True)
class SARSpatialAverageResult:
    """Mass-based spatial-average SAR sampled at selected tagged cells."""

    target_mass: float
    sar: npt.NDArray[np.floating]
    status: npt.NDArray[np.uint8]
    averaging_mass: npt.NDArray[np.floating]
    averaging_volume: npt.NDArray[np.floating]
    orientation: npt.NDArray[np.int8]
    peak_sar: npt.NDArray[np.floating]
    peak_cell: npt.NDArray[np.integer]


def mass_group_label(target_mass):
    """Shift the round-trip decimal kg value to grams without rounding the group name."""
    sign, digits, exponent = Decimal(repr(float(target_mass))).as_tuple()
    grams = Decimal((sign, digits, exponent + 3))
    return f"{grams:f}g"


def average_tagged_cells(plan, density_volume, cell_indices, sar, valid):
    """Apply a single FDTD cube plan to every usable frequency on a sparse grid."""
    grid_shape = density_volume.shape
    averaged_sar = np.full(sar.shape, np.nan, dtype=sar.dtype)
    status = np.zeros(sar.shape, dtype=np.uint8)
    averaging_mass = np.full(sar.shape, np.nan, dtype=sar.dtype)
    averaging_volume = np.full(sar.shape, np.nan, dtype=sar.dtype)
    orientation = np.zeros(sar.shape, dtype=np.int8)
    peak_sar = np.full((len(sar),), np.nan, dtype=sar.dtype)
    peak_cell = np.full((len(sar), 3), -1, dtype=np.int32)
    for frequency_index in np.flatnonzero(valid):
        local_volume = np.zeros(grid_shape, dtype=np.float64)
        local_volume[tuple(cell_indices.T)] = sar[frequency_index]
        averaged = apply_spatial_average_plan(plan, local_volume, density_volume)
        selection = tuple(cell_indices.T)
        averaged_sar[frequency_index] = averaged.sar[selection]
        status[frequency_index] = averaged.status[selection]
        averaging_mass[frequency_index] = averaged.averaging_mass[selection]
        averaging_volume[frequency_index] = averaged.averaging_volume[selection]
        orientation[frequency_index] = averaged.orientation[selection]
        peak_sar[frequency_index] = averaged.peak_sar
        if averaged.peak_cell is not None:
            peak_cell[frequency_index] = averaged.peak_cell
    return SARSpatialAverageResult(
        target_mass=plan.target_mass,
        sar=averaged_sar,
        status=status,
        averaging_mass=averaging_mass,
        averaging_volume=averaging_volume,
        orientation=orientation,
        peak_sar=peak_sar,
        peak_cell=peak_cell,
    )


@dataclass(frozen=True)
class SARLocalPayload:
    """Selected-cell data before normalisation.

    Serial payloads already contain absorbed power density. MPI payloads instead
    carry uniquely owned electric-edge DFTs and global cell indices; their
    power-density array remains zero until the gathered edges are collocated
    on the coordinator. Each component's edge coordinates have shape
    ``(nedges, 3)`` and its DFT has shape ``(nfrequencies, nedges)``.
    """

    cell_indices: npt.NDArray[np.integer]
    tag_id: npt.NDArray[np.integer]
    material_id: npt.NDArray[np.integer]
    density: npt.NDArray[np.floating]
    absorbed_power_density: npt.NDArray[np.floating]
    excluded_pml_cell_count: int
    edge_coordinates: dict[str, npt.NDArray[np.integer]] | None = None
    edge_dft: dict[str, npt.NDArray[np.complexfloating]] | None = None
    material_definitions: dict[int, Any] | None = None


@dataclass(frozen=True)
class RadiometrySpec:
    """Deferred radiometric absorption request compiled with SAR outputs."""

    output_id: str
    frequencies: tuple[float, ...]
    tags: tuple[str, ...]
    waveform_id: str | None
    target_amplitude: float
    spectrum_limit: float | str
    source_floor_db: float
    window: str
    normalisation: str
    port_id: str | None
    target_power: float | None
    target_flux: float | None
    owner: Any = None


@dataclass(frozen=True)
class RadiometryResult:
    """Frequency-domain absorbed-power and radiometric weighting data."""

    frequency: npt.NDArray[np.floating]
    cell_indices: npt.NDArray[np.integer]
    tag_id: npt.NDArray[np.integer]
    material_id: npt.NDArray[np.integer]
    source_spectrum: npt.NDArray[np.complexfloating]
    source_relative_db: npt.NDArray[np.floating]
    source_valid: npt.NDArray[np.bool_]
    incident_power: npt.NDArray[np.floating]
    incident_flux: npt.NDArray[np.floating]
    mesh_valid: npt.NDArray[np.bool_]
    valid: npt.NDArray[np.bool_]
    cells_per_wavelength: npt.NDArray[np.floating]
    limiting_material: npt.NDArray[np.str_]
    absorbed_power_density: npt.NDArray[np.floating]
    normalised_absorption_density: npt.NDArray[np.floating]
    normalisation_scale: npt.NDArray[np.complexfloating]
    normalising_power: npt.NDArray[np.floating]


def _material_relative_permittivity(material, frequencies: npt.NDArray[np.floating]):
    values = np.empty(frequencies.shape, dtype=np.complex128)
    if hasattr(material, "poles"):
        values[:] = np.asarray(
            [material.calculate_er(float(frequency)) for frequency in frequencies],
            dtype=np.complex128,
        )
    else:
        omega = 2 * np.pi * frequencies
        values[:] = material.er + material.se / (1j * omega * config.sim_config.em_consts["e0"])
    return values


def _material_loss_conductivity(
    grid: "FDTDGrid", numeric_ids, frequencies, *, material_by_id=None
):
    """Return electric loss in S/m for selected physical cell materials.

    Isotropic selections retain shape ``(nfrequencies, nmaterial_ids)``.
    If any cell is directional, a leading x/y/z axis is added. Scalar
    materials broadcast the same loss to each direction, including in 2-D.

    With the ``exp(+j omega t)`` convention, loss is obtained from the
    negative imaginary part of relative permittivity. Repeated material IDs
    retain their input ordering so the result aligns with selected cells.
    """

    numeric_ids = np.asarray(numeric_ids, dtype=np.int64)
    if material_by_id is None:
        material_by_id = {int(material.numID): material for material in grid.materials}
    directional = any(
        getattr(material_by_id[int(item)], "directional_materials", None) is not None
        for item in np.unique(numeric_ids)
    )
    shape = (frequencies.size, numeric_ids.size)
    sigma = np.empty((3, *shape) if directional else shape, dtype=np.float64)
    omega = 2 * np.pi * np.asarray(frequencies, dtype=np.float64)
    epsilon_0 = float(config.sim_config.em_consts["e0"])

    def loss(material):
        # An ideal PEC has no finite volume in which Joule heating can be
        # defined. Its loss is represented by a surface current, not by
        # ``sigma * |E|**2`` in the cell volume. Evaluating that expression
        # with se=+inf would otherwise create the indeterminate product
        # inf * 0 and contaminate a valid SAR result with NaNs.
        if material.is_pec:
            effective = np.zeros(frequencies.shape, dtype=np.float64)
        else:
            epsilon_r = _material_relative_permittivity(material, frequencies)
            effective = -omega * epsilon_0 * np.imag(epsilon_r)
            if not np.all(np.isfinite(effective)):
                raise ValueError(f"SAR material {material.ID!r} has non-finite electric loss")
        tolerance = 128 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(effective))
        if np.any(effective < -tolerance):
            raise ValueError(
                f"SAR does not support active electric material {material.ID!r} with negative loss"
            )
        effective = np.maximum(effective, 0.0)
        return effective

    for material_id in np.unique(numeric_ids):
        material = material_by_id[int(material_id)]
        selection = numeric_ids == material_id
        if directional:
            axes = getattr(material, "directional_materials", None) or (material,) * 3
            for axis, constituent in enumerate(axes):
                sigma[axis][:, selection] = loss(constituent)[:, np.newaxis]
        else:
            sigma[:, selection] = loss(material)[:, np.newaxis]
    return sigma


def _warn_magnetic_absorption(grid, numeric_ids, *, output_kind, output_id):
    """Identify omitted magnetic loss in the selected, non-PML cell materials.

    Directional constituents are inspected individually. MPI numeric IDs are
    rank-local, so exchange names rather than IDs, including from ranks with
    no selected cells. The existing MPI logger controls which ranks print.
    Ideal PMC constraints are not finite-conductivity magnetic absorbers.
    """

    material_by_id = {int(material.numID): material for material in grid.materials}
    magnetic, lossy = set(), set()
    for material_id in np.unique(numeric_ids):
        material = material_by_id[int(material_id)]
        for constituent in material.directional_materials or (material,):
            if constituent.is_pmc:
                continue
            if constituent.mr != 1 or constituent.sm != 0:
                magnetic.add(constituent.ID)
            if constituent.sm != 0:
                lossy.add(constituent.ID)
    if hasattr(grid, "comm") and hasattr(grid, "lower_extent"):
        records = grid.comm.allgather((tuple(sorted(magnetic)), tuple(sorted(lossy))))
        magnetic = {name for names, _ in records for name in names}
        lossy = {name for _, names in records for name in names}
    if not magnetic:
        return
    detail = (
        "Nonzero magnetic conductivity is present in "
        + ", ".join(repr(name) for name in sorted(lossy))
        + "; do not interpret these results as total absorption or total SAR. "
        "Radiometric weights also omit this magnetic loss."
        if lossy
        else "The selected magnetic materials have zero magnetic conductivity; "
        "lossless permeability alone adds no magnetic heating."
    )
    logger.warning(
        "%s %r selects magnetic material(s): %s. SAR and radiometry compute "
        "electric absorption only; magnetic absorption is not included. "
        "Magnetic properties still affect the FDTD fields. %s",
        output_kind,
        output_id,
        ", ".join(repr(name) for name in sorted(magnetic)),
        detail,
    )


class AbsorptionReference:
    """Source, port and frequency conventions shared by Yee and DG absorption."""

    def _configure_reference(
        self, *, output_id, frequencies, tags, waveform_id, target_amplitude,
        spectrum_limit, source_floor_db, window, normalisation, port_id, target_power,
        target_flux, waveform_ids, dt, iterations, planar, averaging_masses=(),
    ):
        self.output_id = str(output_id)
        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        if self.frequencies.ndim != 1 or self.frequencies.size == 0:
            raise ValueError("SAR frequencies must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(self.frequencies)) or np.any(self.frequencies <= 0):
            raise ValueError("SAR frequencies must be finite and greater than zero")
        if np.unique(self.frequencies).size != self.frequencies.size:
            raise ValueError("SAR frequencies must not contain duplicates")
        if np.any(np.diff(self.frequencies) <= 0):
            raise ValueError("SAR frequencies must be strictly increasing")
        validate_nyquist_frequencies(self.frequencies, dt)
        self.spectrum_limit = validate_spectrum_limit(spectrum_limit)
        self.minimum_wavelength_cells = (
            DEFAULT_MINIMUM_WAVELENGTH_CELLS
            if self.spectrum_limit == "nyquist"
            else float(self.spectrum_limit)
        )
        self.spectrum_limit_mode = (
            "nyquist" if self.spectrum_limit == "nyquist" else "minimum_wavelength_cells"
        )
        self.waveform_id = None if waveform_id is None else str(waveform_id)
        self.target_amplitude = float(target_amplitude)
        if not np.isfinite(self.target_amplitude) or self.target_amplitude <= 0:
            raise ValueError("SAR target_amplitude must be finite and greater than zero")
        self.source_floor_db = float(source_floor_db)
        if not np.isfinite(self.source_floor_db) or self.source_floor_db >= 0:
            raise ValueError("SAR source_floor_db must be finite and less than zero")
        self.window_name = str(window).lower().replace("-", "_")
        self.window = _window(self.window_name, iterations, np.dtype(np.float64))
        masses = np.asarray(averaging_masses, dtype=np.float64)
        if masses.ndim != 1 or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("SAR averaging_masses must contain finite positive masses in kg")
        if np.unique(masses).size != masses.size:
            raise ValueError("SAR averaging_masses must not contain duplicates")
        self.averaging_masses = tuple(float(value) for value in masses)
        self.normalisation = str(normalisation).lower()
        if self.normalisation not in (
            "waveform",
            "current_moment",
            "incident_flux",
            "incident_power",
            "accepted_power",
        ):
            raise ValueError(
                "SAR normalisation must be 'waveform', 'current_moment', "
                "'incident_flux', 'incident_power', or 'accepted_power'"
            )
        self.port_id = None if port_id is None else str(port_id)
        self.target_power = None if target_power is None else float(target_power)
        self.target_flux = None if target_flux is None else float(target_flux)
        if self.normalisation in ("waveform", "current_moment", "incident_flux"):
            if self.port_id is not None or self.target_power is not None:
                raise ValueError("SAR source normalisation does not accept port_id or target_power")
            if not self.waveform_id:
                raise ValueError(f"SAR {self.normalisation} normalisation requires waveform_id")
            if self.waveform_id not in waveform_ids:
                raise ValueError(f"SAR references unknown waveform {self.waveform_id!r}")
            if self.normalisation == "current_moment" and planar:
                raise ValueError("SAR current_moment normalisation is available only in 3-D")
            if self.normalisation == "incident_flux":
                if (
                    self.target_flux is None
                    or not np.isfinite(self.target_flux)
                    or self.target_flux <= 0
                ):
                    raise ValueError(
                        "SAR incident_flux normalisation requires finite positive target_flux"
                    )
            elif self.target_flux is not None:
                raise ValueError(
                    "SAR waveform/current_moment normalisation does not use target_flux"
                )
        else:
            # Port spectra deliberately have no temporal taper. Reject this
            # mismatch before solving, not during power normalisation at the end.
            if self.window_name != "rectangular":
                raise ValueError(
                    "SAR/radiometry port-power normalisation requires a rectangular transform window"
                )
            if self.target_flux is not None:
                raise ValueError("power-normalised SAR does not use target_flux")
            if not self.port_id:
                raise ValueError("power-normalised SAR requires port_id")
            if (
                self.target_power is None
                or not np.isfinite(self.target_power)
                or self.target_power <= 0
            ):
                raise ValueError("power-normalised SAR requires finite positive target_power")

        names = tuple(str(tag) for tag in tags)
        if not names or len(set(names)) != len(names):
            raise ValueError("SAR tags must be a non-empty collection without duplicates")
        self.tag_names = names

    def _model_grids(self):
        if self.model is None:
            return (self.grid,)
        return (self.model.G, *self.model.subgrids)

    def _yee_bindings(self):
        bindings = []
        for source_grid in self._model_grids():
            source_groups = (
                source_grid.voltagesources,
                source_grid.hertziandipoles,
                source_grid.magneticdipoles,
                source_grid.transmissionlines,
                source_grid.magneticfrillsources,
                source_grid.networkterminals,
                source_grid.discreteplanewaves,
                source_grid.eigenmodesources,
            )
            bindings.extend(
                (source, source_grid)
                for group in source_groups
                for source in group
                if source.waveformID == self.waveform_id
            )
            for guide in getattr(source_grid, "virtual_waveguides", ()):
                guide_sources = getattr(guide, "aux_sources", None)
                if guide_sources is None:
                    source = getattr(guide, "aux_source", None)
                    guide_sources = () if source is None else (source,)
                bindings.extend(
                    (source, source_grid)
                    for source in guide_sources
                    if source.waveformID == self.waveform_id
                )
        return bindings

    def _prepare_yee_reference(self):
        """Use the generator clock for both the DFT phase and the taper."""
        samples, self._source_dt = self._build_source_samples()
        if self._source_time_offset:
            # N field records span N-1 physical current intervals. Evaluate
            # the field window at the midpoint of each interval.
            self._source_samples = samples[:-1]
            self._source_window = _window(self.window_name, 2 * samples.size - 1, np.float64)[1::2]
        else:
            self._source_samples = samples
            self._source_window = _window(self.window_name, samples.size, np.float64)

    def _build_source_samples(self):
        bindings = self._yee_bindings()
        if not bindings:
            raise ValueError(
                f"SAR waveform {self.waveform_id!r} is not associated with an active source"
            )
        active_bindings = [
            binding for binding in bindings if getattr(binding[0], "study_scale", 1.0) != 0
        ]
        if len(active_bindings) != 1:
            raise ValueError(
                f"SAR waveform {self.waveform_id!r} must identify exactly one active "
                f"source across the model; found {len(active_bindings)}"
            )
        source, source_grid = active_bindings[0]
        self._source = source
        self._source_grid = source_grid
        if self.normalisation == "current_moment":
            if source not in source_grid.hertziandipoles:
                raise ValueError(
                    "SAR current_moment normalisation requires exactly one active "
                    "3-D Hertzian dipole using waveform_id"
                )
            source_length = float(source.dl)
            if not np.isfinite(source_length) or source_length <= 0:
                raise ValueError("SAR Hertzian-dipole source length must be finite and positive")
            self._source_length = source_length
        elif self.normalisation == "incident_flux":
            if type(source).__name__ != "DiscretePlaneWave":
                raise ValueError(
                    "SAR incident_flux normalisation requires exactly one active "
                    "discrete plane wave using waveform_id"
                )
            self._source_length = None
        else:
            self._source_length = None
        self._source_type = type(source).__name__
        self._source_quantity, self._source_units = SOURCE_NORMALISATION_METADATA.get(
            self._source_type, ("source_waveform_amplitude", "source-defined")
        )
        start, stop = float(source.start), float(source.stop)
        waveforms = [item for item in source_grid.waveforms if item.ID == self.waveform_id]
        if len(waveforms) != 1:
            raise ValueError(
                f"SAR waveform {self.waveform_id!r} is not uniquely defined on its source grid"
            )
        waveform = waveforms[0]
        source_scale = float(getattr(source, "study_scale", 1.0))

        # Prefer the exact sequence used by the source update. This preserves
        # the source's own whole/half-step convention and any Study scaling,
        # rather than reconstructing a nominal waveform on a different time
        # lattice. Plane waves have position-dependent 3-D waveform tables,
        # so their incident reference remains the undelayed scalar waveform.
        source_type = self._source_type
        half_step = source_type in ("HertzianDipole", "RationalNetworkTerminal") or (
            source_type == "VoltageSource" and source.resistance != 0
        )
        self._source_time_offset = 0.5 * source_grid.dt if half_step else 0.0
        prepared = None
        if source_type == "RationalNetworkTerminal":
            prepared = getattr(source, "waveform_half", None)
        elif half_step:
            prepared = source.waveformvalues_halfdt
        elif source_type in ("VoltageSource", "MagneticDipole", "TransmissionLine", "MagneticFrillSource"):
            prepared = source.waveformvalues_wholedt
        elif source_type == "EigenmodeSource":
            prepared = getattr(source, "broadband_input_waveform", None)
        if prepared is not None:
            prepared = np.asarray(prepared)
            if prepared.ndim == 1 and prepared.size >= source_grid.iterations:
                return np.asarray(
                    prepared[: source_grid.iterations], dtype=self.real_dtype
                ).copy(), float(source_grid.dt)

        samples = np.zeros(source_grid.iterations, dtype=self.real_dtype)
        sample_drive(waveform, samples, source_grid.dt, start, stop, half=half_step, scale=source_scale)
        return samples, float(source_grid.dt)

    def _incident_admittance(self):
        material = self._source.material
        epsilon_r = _material_relative_permittivity(material, self.frequencies)
        omega = 2 * np.pi * self.frequencies
        mu_r = material.mr + material.sm / (1j * omega * config.sim_config.em_consts["m0"])
        impedance = np.sqrt(
            config.sim_config.em_consts["m0"]
            * mu_r
            / (config.sim_config.em_consts["e0"] * epsilon_r)
        )
        return np.real(1 / impedance)

    def _normalisation_data(self):
        """Return source/port spectra, validity masks, and field scaling."""

        source_spectrum = np.full(
            self.frequencies.shape, np.nan + 1j * np.nan, dtype=self.complex_dtype
        )
        relative_db = np.full(self.frequencies.shape, -np.inf, dtype=self.real_dtype)
        source_valid = np.zeros(self.frequencies.shape, dtype=bool)
        valid = np.asarray(self.mesh_valid, dtype=bool).copy()
        scale = np.full(self.frequencies.shape, np.nan + 1j * np.nan, dtype=self.complex_dtype)
        normalising_power = np.full(self.frequencies.shape, np.nan, dtype=self.real_dtype)
        incident_power = np.full(self.frequencies.shape, np.nan, dtype=self.real_dtype)
        incident_flux = np.full(self.frequencies.shape, np.nan, dtype=self.real_dtype)
        if self.normalisation in ("waveform", "current_moment", "incident_flux"):
            source_dt = getattr(self, "_source_dt", self.grid_dt)
            source_window = getattr(self, "_source_window", self.window)
            source_spectrum = np.asarray(
                engineering_dft(
                    self._source_samples,
                    self.frequencies,
                    source_dt,
                    time_offset=getattr(self, "_source_time_offset", 0.0),
                    window=source_window,
                ),
                dtype=self.complex_dtype,
            )
            magnitude = np.abs(source_spectrum)
            peak = float(np.max(magnitude, initial=0.0))
            if peak > 0:
                nonzero = magnitude > 0
                relative_db[nonzero] = np.asarray(
                    20 * np.log10(magnitude[nonzero] / peak), dtype=self.real_dtype
                )
            source_valid = relative_db >= self.source_floor_db
            defined = magnitude > np.finfo(self.real_dtype).eps * peak
            valid &= source_valid & defined
            denominator = source_spectrum
            if self.normalisation == "current_moment":
                denominator = source_spectrum * self._source_length
            if self.normalisation == "incident_flux":
                wave_admittance = self._incident_admittance()
                incident_flux = np.asarray(
                    0.5 * magnitude**2 * wave_admittance, dtype=self.real_dtype
                )
                flux_peak = float(np.max(incident_flux, initial=0.0))
                flux_defined = (
                    defined
                    & np.isfinite(incident_flux)
                    & (wave_admittance > 0)
                    & (incident_flux > np.finfo(self.real_dtype).eps * flux_peak)
                )
                valid &= flux_defined
                scale[flux_defined] = np.sqrt(
                    self.target_flux / incident_flux[flux_defined]
                ).astype(self.complex_dtype)
            else:
                np.divide(
                    self.target_amplitude,
                    denominator,
                    out=scale,
                    where=defined,
                )
        else:
            spectrum = self._port_spectrum()
            incident_power = np.asarray(spectrum.incident_power, dtype=self.real_dtype)
            normalising_power = np.asarray(
                incident_power
                if self.normalisation == "incident_power"
                else spectrum.accepted_power,
                dtype=self.real_dtype,
            )
            positive_incident = np.isfinite(incident_power) & (incident_power > 0)
            incident_peak = max(
                spectrum.incident_power_peak,
                float(np.max(incident_power[positive_incident], initial=0.0)),
            )
            if incident_peak > 0:
                relative_db[positive_incident] = np.asarray(
                    10 * np.log10(incident_power[positive_incident] / incident_peak),
                    dtype=self.real_dtype,
                )
            source_valid = (
                np.asarray(spectrum.terminal_valid, dtype=bool)
                & positive_incident
                & (relative_db >= self.source_floor_db)
            )
            # A nearly reactive port can have roundoff-sized accepted
            # power in every bin, even when its incident wave is strong.
            finite = np.isfinite(normalising_power)
            power_peak = max(incident_peak, np.max(np.abs(normalising_power[finite]), initial=0.0))
            power_defined = (
                spectrum.terminal_valid
                & spectrum.mesh_valid
                & finite
                & (normalising_power > 64 * np.finfo(self.real_dtype).eps * power_peak)
            )
            valid &= source_valid & power_defined
            scale[power_defined] = np.sqrt(
                self.target_power / normalising_power[power_defined]
            ).astype(self.complex_dtype)
        return (
            source_spectrum,
            relative_db,
            source_valid,
            valid,
            scale,
            normalising_power,
            incident_power,
            incident_flux,
        )


class SARMonitor(AbsorptionReference):
    """Sparse on-the-fly electric-field DFT over selected tagged cells.

    Boundary and internal PML cells are excluded. Each active electric
    component has a deduplicated edge list and an inverse map back to the
    four entries of each cell's collocation stencil. DFT arrays are frequency
    first; their second axis enumerates that component's unique edges.
    CPU and device collectors share the same sampling multiplier sequence.
    """

    schema_version = 1

    def __init__(
        self,
        grid: "FDTDGrid",
        *,
        output_id: str,
        frequencies,
        tags,
        waveform_id: str | None,
        target_amplitude: float,
        spectrum_limit=DEFAULT_MINIMUM_WAVELENGTH_CELLS,
        source_floor_db: float = DEFAULT_INCIDENT_FLOOR_DB,
        window: str = "rectangular",
        averaging_masses=(),
        normalisation: str = "waveform",
        port_id: str | None = None,
        target_power: float | None = None,
        target_flux: float | None = None,
        model: "Model | None" = None,
        require_density: bool = True,
    ) -> None:
        if grid.geometry_tag_map is None or grid.geometry_tag_registry is None:
            raise ValueError("SAR requires at least one tagged volumetric geometry object")
        waveform_grids = (grid,) if model is None else (model.G, *model.subgrids)
        self._configure_reference(
            output_id=output_id,
            frequencies=frequencies,
            tags=tags,
            waveform_id=waveform_id,
            target_amplitude=target_amplitude,
            spectrum_limit=spectrum_limit,
            source_floor_db=source_floor_db,
            window=window,
            averaging_masses=averaging_masses,
            normalisation=normalisation,
            port_id=port_id,
            target_power=target_power,
            target_flux=target_flux,
            waveform_ids=(w.ID for g in waveform_grids for w in g.waveforms),
            dt=grid.dt,
            iterations=grid.iterations,
            planar=mode2d_geometry(config.get_model_config().mode) is not None,
        )
        names = self.tag_names
        unknown = [name for name in names if name not in grid.geometry_tag_registry.names]
        if unknown:
            raise ValueError(f"SAR references unknown geometry tag(s): {unknown}")
        self.tag_ids = np.asarray(
            [grid.geometry_tag_registry.id_for(name) for name in names], dtype=np.uint32
        )
        self.model_mode = config.get_model_config().mode
        self.mode2d = mode2d_geometry(self.model_mode)
        self.edge_offsets = edge_offsets_for_mode(self.model_mode)
        tag_data = grid.geometry_tag_map.data
        tagged_mask = np.isin(tag_data, self.tag_ids)
        if self.mode2d is not None:
            live_plane = np.zeros(tagged_mask.shape, dtype=bool)
            live_slice = [slice(None)] * 3
            live_slice[self.mode2d.invariant_axis] = self.mode2d.live_index
            live_plane[tuple(live_slice)] = True
            tagged_mask &= live_plane
        owned_mask = np.ones(tag_data.shape, dtype=bool)
        self._mpi_distributed = hasattr(grid, "comm") and hasattr(grid, "lower_extent")
        if self._mpi_distributed:
            halo = np.asarray(grid.negative_halo_offset, dtype=np.int32)
            if halo[0]:
                owned_mask[: halo[0], :, :] = False
            if halo[1]:
                owned_mask[:, : halo[1], :] = False
            if halo[2]:
                owned_mask[:, :, : halo[2]] = False
        pml_mask = _pml_cell_mask(grid)
        self.excluded_pml_cell_count = int(np.count_nonzero(tagged_mask & pml_mask & owned_mask))
        sampling_mask = tagged_mask & ~pml_mask
        mask = sampling_mask & owned_mask
        self.cells = np.asarray(np.argwhere(mask), dtype=np.int32)
        self.sampling_cells = (
            np.asarray(np.argwhere(sampling_mask), dtype=np.int32)
            if self._mpi_distributed
            else self.cells
        )
        local_cell_count = int(self.cells.shape[0])
        global_cell_count = (
            int(grid.comm.allreduce(local_cell_count))
            if self._mpi_distributed
            else local_cell_count
        )
        if global_cell_count == 0:
            raise ValueError(
                "SAR selected geometry tags contain no physical cells outside PML regions"
            )
        self.cell_tag_ids = np.asarray(tag_data[mask], dtype=tag_data.dtype)
        self.cell_material_ids = np.asarray(grid.solid[mask], dtype=np.uint32)

        material_by_id = {int(material.numID): material for material in grid.materials}
        self.require_density = bool(require_density)
        missing_density = (
            sorted(
                {
                    material_by_id[int(material_id)].ID
                    for material_id in np.unique(self.cell_material_ids)
                    if material_by_id[int(material_id)].mass_density is None
                }
            )
            if self.require_density
            else []
        )
        if self._mpi_distributed:
            missing_density = sorted(
                {
                    name
                    for rank_names in grid.comm.allgather(tuple(missing_density))
                    for name in rank_names
                }
            )
        if missing_density:
            raise ValueError(
                "SAR requires finite positive mass density for selected material(s): "
                + ", ".join(missing_density)
                + ". Directional materials require the same density on all three "
                "constituent definitions; missing or conflicting densities are not averaged."
            )
        if self.require_density:
            self.density = np.asarray(
                [material_by_id[int(item)].mass_density for item in self.cell_material_ids],
                dtype=np.float64,
            )
        else:
            self.density = np.empty(0, dtype=np.float64)

        _warn_magnetic_absorption(
            grid,
            self.cell_material_ids,
            output_kind="SAR" if self.require_density else "Radiometry",
            output_id=self.output_id,
        )

        # Adjacent cells share Yee edges. The inverse map restores each
        # cell's four stencil entries, including repeated entries in TE mode.
        self.edge_flat_indices = {}
        self.cell_edge_indices = {}
        self.edge_coordinates = {}
        shape = (grid.nx + 1, grid.ny + 1, grid.nz + 1)
        stride = np.prod(shape)
        origins = np.ravel_multi_index(self.sampling_cells.T, shape)
        system = getattr(grid, "impedance_surfaces", None)
        for component, offsets in self.edge_offsets.items():
            addresses = origins[:, np.newaxis] + np.ravel_multi_index(offsets.T, shape)
            # Two cells may share a coordinate but see opposite sides of a
            # sheet. Resolve their traces before deduplicating samples.
            if getattr(system, "split", None) is not None:
                from gprMax.impedance_outputs import resolve_absorption_edges

                resolve_absorption_edges(system, component, offsets, addresses, shape)
            unique, inverse = np.unique(addresses, return_inverse=True)
            unique = np.asarray(unique, dtype=np.int64)
            count = np.searchsorted(unique, stride)
            primary = unique[:count]
            self.edge_coordinates[component] = np.asarray(
                np.unravel_index(primary, shape), dtype=np.int32
            ).T
            self.edge_flat_indices[component] = primary
            if count < unique.size:
                unique[count:] -= stride
                self.edge_flat_indices[component + "_extra"] = unique[count:]
            self.cell_edge_indices[component] = inverse.reshape(self.sampling_cells.shape[0], 4)
        self.cell_material_loss = _material_loss_conductivity(
            grid, self.cell_material_ids, self.frequencies
        )

        cells_per_wavelength, limiting_material = minimum_wavelength_sampling(
            grid, self.frequencies
        )
        self.cells_per_wavelength = np.asarray(cells_per_wavelength, dtype=np.float64)
        self.limiting_material = np.asarray(limiting_material, dtype=str)
        if self._mpi_distributed:
            rank_sampling = grid.comm.allgather((self.cells_per_wavelength, self.limiting_material))
            values = np.stack([item[0] for item in rank_sampling], axis=0)
            limiting_ranks = np.argmin(values, axis=0)
            self.cells_per_wavelength = values[limiting_ranks, np.arange(self.frequencies.size)]
            self.limiting_material = np.asarray(
                [
                    rank_sampling[int(rank)][1][frequency_index]
                    for frequency_index, rank in enumerate(limiting_ranks)
                ],
                dtype=str,
            )
        self.mesh_valid = self.cells_per_wavelength >= self.minimum_wavelength_cells
        if self.spectrum_limit != "nyquist" and not np.all(self.mesh_valid):
            first = int(np.flatnonzero(~self.mesh_valid)[0])
            raise ValueError(
                f"SAR frequency {self.frequencies[first]:g} Hz has only "
                f"{self.cells_per_wavelength[first]:g} cells per shortest wavelength in "
                f"material {self.limiting_material[first]!r}; requires at least "
                f"lambda/{self.minimum_wavelength_cells:g}. Use spectrum_limit='nyquist' "
                "only for explicit research output beyond the mesh-valid range."
            )

        self.real_dtype = np.dtype(config.sim_config.dtypes["float_or_double"])
        self.complex_dtype = np.dtype(config.sim_config.dtypes["complex"])
        self.accumulators = {
            component: np.zeros((self.frequencies.size, indices.size), dtype=self.complex_dtype)
            for component, indices in self.edge_flat_indices.items()
        }
        self._phase_step = np.exp(-2j * np.pi * self.frequencies * grid.dt).astype(
            self.complex_dtype
        )
        self._phase = np.ones(self.frequencies.size, dtype=self.complex_dtype)
        self._next_iteration = 0
        self.result = None
        self.nthreads = int(config.get_model_config().ompthreads)
        self.collection_backend = (
            "cython_openmp" if _accumulate_sparse_dft is not None else "numpy_fallback"
        )
        self.grid_dt = float(grid.dt)
        self.grid_iterations = int(grid.iterations)
        self.grid_shape = (int(grid.nx), int(grid.ny), int(grid.nz))
        self.grid_spacing = (float(grid.dx), float(grid.dy), float(grid.dz))
        self.cell_volume = float(grid.dx * grid.dy * grid.dz)
        self.cell_measure = (
            self.cell_volume
            if self.mode2d is None
            else float(
                np.prod(
                    [
                        self.grid_spacing[axis]
                        for axis in range(3)
                        if axis != self.mode2d.invariant_axis
                    ]
                )
            )
        )
        if self._mpi_distributed:
            self.cell_index_frame = "main-grid"
            self.cell_index_origin = np.zeros(3, dtype=np.float64)
        elif hasattr(grid, "local_to_global"):
            self.cell_index_frame = "subgrid-local"
            self.cell_index_origin = np.asarray(grid.local_to_global((0, 0, 0)), dtype=np.float64)
        else:
            self.cell_index_frame = "main-grid"
            self.cell_index_origin = np.zeros(3, dtype=np.float64)
        self.grid = grid
        self.model = model
        self._source_samples = np.empty(0, dtype=self.real_dtype)
        self._source_dt = float(grid.dt)
        self._source_window = np.empty(0, dtype=self.real_dtype)
        self._source_type = None
        self._source_quantity = None
        self._source_units = None
        self._source_length = None
        self._source = None
        self._source_grid = None
        self._spatial_average_plans = None

    def prepare_run(self) -> None:
        """Refresh source normalisation after geometry-fixed study changes."""

        # MPI sources are partitioned between ranks. Their complete state is
        # available only on the coordinator inside gathered_output_state().
        if self.normalisation in ("incident_power", "accepted_power"):
            self._source_samples = np.empty(0, dtype=self.real_dtype)
            self._source_window = np.empty(0, dtype=self.real_dtype)
            return
        if self._mpi_distributed:
            self._source_samples = np.empty(0, dtype=self.real_dtype)
            self._source_window = np.empty(0, dtype=self.real_dtype)
            return
        self._prepare_yee_reference()

    @property
    def nbytes(self) -> int:
        return int(
            sum(array.nbytes for array in self.accumulators.values())
            + sum(array.nbytes for array in self.edge_flat_indices.values())
            + sum(array.nbytes for array in self.cell_edge_indices.values())
            + sum(array.nbytes for array in self.edge_coordinates.values())
            + self.cell_material_loss.nbytes
            + self.cells.nbytes
            + (0 if self.sampling_cells is self.cells else self.sampling_cells.nbytes)
            + self.cell_tag_ids.nbytes
            + self.cell_material_ids.nbytes
            + self.density.nbytes
            + self.window.nbytes
            + self._source_samples.nbytes
            + self._source_window.nbytes
            + sum(plan.nbytes for plan in (self._spatial_average_plans or ()))
        )

    def reset_run_state(self) -> None:
        for accumulator in self.accumulators.values():
            accumulator.fill(0)
        self._phase.fill(1)
        self._next_iteration = 0
        self.result = None

    def observe_electric(self, iteration: int, Ex, Ey, Ez) -> None:
        """Collect E at ``iteration * dt`` from CPU Yee field arrays.

        Arrays use x/y/z order and shape ``(nx + 1, ny + 1, nz + 1)``;
        component-specific sparse indices refer to their C-order flattening.
        """

        multiplier = self.device_sampling_multiplier(iteration)
        fields = {"Ex": Ex, "Ey": Ey, "Ez": Ez}
        for component, indices in self.edge_flat_indices.items():
            field = (
                self.grid.impedance_surfaces.split.extra_e
                if component.endswith("_extra")
                else fields[component]
            )
            flat = np.ascontiguousarray(field, dtype=self.real_dtype).ravel()
            if _accumulate_sparse_dft is not None:
                _accumulate_sparse_dft(
                    self.nthreads,
                    indices,
                    flat,
                    multiplier,
                    self.accumulators[component],
                )
            else:
                samples = np.take(flat, indices)
                self.accumulators[component] += multiplier[:, np.newaxis] * samples[np.newaxis, :]

    def device_sampling_multiplier(self, iteration: int):
        """Return ``dt * window * exp(-j omega t)`` for the next E sample.

        This advances shared state once per monitor, not once per component.
        Samples must arrive in iteration order, starting at time zero. The
        recursive phase is recomputed every 1024 samples to limit drift.
        """

        if iteration != self._next_iteration:
            raise RuntimeError(
                f"SAR monitor expected iteration {self._next_iteration}, received {iteration}"
            )
        multiplier = np.asarray(
            self.grid_dt * self.window[iteration] * self._phase,
            dtype=self.complex_dtype,
        )
        self._next_iteration += 1
        self._phase *= self._phase_step
        if self._next_iteration % 1024 == 0:
            time = self._next_iteration * self.grid_dt
            self._phase = np.exp(-2j * np.pi * self.frequencies * time).astype(self.complex_dtype)
        return multiplier

    def load_device_component_dfts(self, component: str, values) -> None:
        """Load one component DFT downloaded from an accelerator."""

        if component not in self.accumulators:
            raise ValueError(f"unknown SAR electric-field component {component!r}")
        data = np.asarray(values, dtype=self.complex_dtype)
        if data.shape != self.accumulators[component].shape:
            raise ValueError(
                f"SAR {component} device DFT has shape {data.shape}, expected "
                f"{self.accumulators[component].shape}"
            )
        self.accumulators[component][...] = data

    def local_payload(self) -> SARLocalPayload:
        """Return pre-normalisation cell data, or owned edge DFTs under MPI.

        Collocation averages complex edge fields before taking their squared
        magnitude. Averaging edge powers instead would discard the relative
        phases within the stencil and would not implement this calculation.
        """

        if self._next_iteration != self.grid_iterations:
            raise RuntimeError("SAR monitor cannot be finalised before every timestep is observed")
        absorbed = np.zeros((self.frequencies.size, self.cells.shape[0]), dtype=self.real_dtype)
        edge_coordinates = None
        edge_dft = None
        if getattr(self, "_mpi_distributed", False):
            edge_coordinates = {}
            edge_dft = {}
            for component, local_coordinates in self.edge_coordinates.items():
                global_coordinates = local_coordinates + np.asarray(
                    self.grid.lower_extent, dtype=np.int32
                )
                owned = _mpi_owned_edge_mask(self.grid, global_coordinates)
                edge_coordinates[component] = global_coordinates[owned]
                edge_dft[component] = self.accumulators[component][:, owned].copy()
        else:
            for component in getattr(self, "edge_offsets", EDGE_OFFSETS):
                edge_indices = self.cell_edge_indices[component]
                dft = self.accumulators[component]
                extra = self.accumulators.get(component + "_extra")
                if extra is not None:
                    dft = np.concatenate((dft, extra), axis=1)
                cell_field = np.mean(dft[:, edge_indices], axis=2)
                loss = self.cell_material_loss
                if loss.ndim == 3:
                    loss = loss["xyz".index(component[1])]
                absorbed += np.asarray(
                    0.5 * loss * np.abs(cell_field) ** 2,
                    dtype=self.real_dtype,
                )

        cells = self.cells.copy()
        material_definitions = None
        if getattr(self, "_mpi_distributed", False):
            cells += np.asarray(self.grid.lower_extent, dtype=np.int32)
            selected_ids = set(map(int, self.cell_material_ids))
            material_definitions = {
                int(material.numID): material
                for material in self.grid.materials
                if material.numID in selected_ids
            }
        return SARLocalPayload(
            cell_indices=cells,
            tag_id=self.cell_tag_ids.copy(),
            material_id=self.cell_material_ids.copy(),
            density=np.asarray(self.density, dtype=self.real_dtype),
            absorbed_power_density=absorbed,
            excluded_pml_cell_count=getattr(self, "excluded_pml_cell_count", 0),
            edge_coordinates=edge_coordinates,
            edge_dft=edge_dft,
            material_definitions=material_definitions,
        )

    @staticmethod
    def merge_local_payloads(payloads: list[SARLocalPayload]) -> SARLocalPayload:
        """Merge rank payloads into deterministic global-cell order."""

        if not payloads:
            raise ValueError("cannot merge an empty collection of MPI SAR payloads")
        if payloads[0].absorbed_power_density.ndim != 2:
            raise RuntimeError("MPI SAR payloads contain inconsistent cell metadata shapes")
        frequency_count = payloads[0].absorbed_power_density.shape[0]
        has_density = any(payload.density.size for payload in payloads)
        for payload in payloads:
            if payload.cell_indices.ndim != 2:
                raise RuntimeError("MPI SAR payloads contain inconsistent cell metadata shapes")
            count = payload.cell_indices.shape[0]
            if (
                payload.cell_indices.shape != (count, 3)
                or payload.tag_id.shape != (count,)
                or payload.material_id.shape != (count,)
                or payload.density.shape != ((count,) if has_density else (0,))
                or payload.absorbed_power_density.shape != (frequency_count, count)
            ):
                raise RuntimeError("MPI SAR payloads contain inconsistent cell metadata shapes")
        cell_indices = np.concatenate([payload.cell_indices for payload in payloads], axis=0)
        tag_id = np.concatenate([payload.tag_id for payload in payloads])
        material_definitions = None
        if any(payload.material_definitions is not None for payload in payloads):
            if any(payload.material_definitions is None for payload in payloads):
                raise RuntimeError("MPI SAR payloads contain inconsistent material catalogues")
            # Generated cell materials need not exist on the coordinator and
            # their numeric IDs can denote different tensors on other ranks.
            # Use a payload-local catalogue without mutating live grid IDs.
            by_name = {
                material.ID: material
                for payload in payloads
                for material in payload.material_definitions.values()
            }
            names = sorted(by_name)
            index_by_name = {name: index for index, name in enumerate(names)}
            material_definitions = {index: by_name[name] for index, name in enumerate(names)}
            material_id = np.concatenate(
                [
                    np.asarray(
                        [
                            index_by_name[payload.material_definitions[int(item)].ID]
                            for item in payload.material_id
                        ],
                        dtype=payload.material_id.dtype,
                    )
                    for payload in payloads
                ]
            )
        else:
            material_id = np.concatenate([payload.material_id for payload in payloads])
        density = np.concatenate([payload.density for payload in payloads])
        absorbed = np.concatenate([payload.absorbed_power_density for payload in payloads], axis=1)
        if cell_indices.shape[0] == 0:
            raise ValueError("MPI SAR selected no physical cells outside PML regions")
        order = np.lexsort((cell_indices[:, 2], cell_indices[:, 1], cell_indices[:, 0]))
        cell_indices = cell_indices[order]
        if cell_indices.shape[0] > 1 and np.any(
            np.all(cell_indices[1:] == cell_indices[:-1], axis=1)
        ):
            raise RuntimeError("MPI SAR aggregation found duplicate owned global cells")
        sorted_density = density[order] if density.size else density
        merged_edge_coordinates = None
        merged_edge_dft = None
        if any(
            payload.edge_coordinates is not None or payload.edge_dft is not None
            for payload in payloads
        ):
            if any(
                payload.edge_coordinates is None or payload.edge_dft is None for payload in payloads
            ):
                raise RuntimeError("MPI SAR payloads contain inconsistent edge DFT data")
            components = set(payloads[0].edge_coordinates)
            if not components or not components.issubset(EDGE_OFFSETS):
                raise RuntimeError("MPI SAR payloads contain invalid electric components")
            for payload in payloads:
                if (
                    set(payload.edge_coordinates) != components
                    or set(payload.edge_dft) != components
                ):
                    raise RuntimeError("MPI SAR payloads contain inconsistent electric components")
                for component in components:
                    coordinates = payload.edge_coordinates[component]
                    if (
                        coordinates.ndim != 2
                        or coordinates.shape[1] != 3
                        or payload.edge_dft[component].shape
                        != (frequency_count, coordinates.shape[0])
                    ):
                        raise RuntimeError("MPI SAR payloads contain inconsistent edge DFT shapes")
            merged_edge_coordinates = {}
            merged_edge_dft = {}
            # Reduced modes carry only their validated active electric fields:
            # one component for TM, two for TE, and all three in 3-D.
            for component in (name for name in EDGE_OFFSETS if name in components):
                coordinates = np.concatenate(
                    [payload.edge_coordinates[component] for payload in payloads], axis=0
                )
                dft = np.concatenate([payload.edge_dft[component] for payload in payloads], axis=1)
                edge_order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0]))
                coordinates = coordinates[edge_order]
                if coordinates.shape[0] > 1 and np.any(
                    np.all(coordinates[1:] == coordinates[:-1], axis=1)
                ):
                    raise RuntimeError(
                        f"MPI SAR aggregation found duplicate owned {component} edges"
                    )
                merged_edge_coordinates[component] = coordinates
                merged_edge_dft[component] = dft[:, edge_order]
        return SARLocalPayload(
            cell_indices=cell_indices,
            tag_id=tag_id[order],
            material_id=material_id[order],
            density=sorted_density,
            absorbed_power_density=absorbed[:, order],
            excluded_pml_cell_count=sum(payload.excluded_pml_cell_count for payload in payloads),
            edge_coordinates=merged_edge_coordinates,
            edge_dft=merged_edge_dft,
            material_definitions=material_definitions,
        )

    def _collocate_mpi_payload(self, payload: SARLocalPayload, global_shape) -> SARLocalPayload:
        """Collocate gathered global Yee-edge DFTs at gathered cell centres.

        A cell stencil can cross rank boundaries. Gathered, uniquely owned
        edges supply the complete stencil without treating halo copies as
        additional contributions. The merged coordinates are in C-order
        global-index order, as required by the search below.
        """

        if payload.edge_coordinates is None or payload.edge_dft is None:
            raise RuntimeError("MPI SAR payload does not contain electric-edge DFTs")
        components = set(getattr(self, "edge_offsets", EDGE_OFFSETS))
        if set(payload.edge_coordinates) != components or set(payload.edge_dft) != components:
            raise RuntimeError("MPI SAR payload electric components do not match the monitor mode")
        if getattr(self, "require_density", False) and payload.density.shape != (
            len(payload.cell_indices),
        ):
            raise RuntimeError("MPI SAR payload is missing selected-cell mass density")
        field_shape = tuple(int(value) + 1 for value in global_shape)
        material_loss = _material_loss_conductivity(
            self.grid,
            payload.material_id,
            self.frequencies,
            material_by_id=payload.material_definitions,
        )
        absorbed = np.zeros(
            (self.frequencies.size, payload.cell_indices.shape[0]), dtype=self.real_dtype
        )
        for component, offsets in getattr(self, "edge_offsets", EDGE_OFFSETS).items():
            coordinates = payload.edge_coordinates[component]
            available = np.ravel_multi_index(coordinates.T, field_shape)
            required_coordinates = (
                payload.cell_indices[:, np.newaxis, :] + offsets[np.newaxis, :, :]
            ).reshape(-1, 3)
            required = np.ravel_multi_index(required_coordinates.T, field_shape)
            positions = np.searchsorted(available, required)
            if np.any(positions >= available.size) or np.any(available[positions] != required):
                raise RuntimeError(
                    f"MPI SAR aggregation is missing required global {component} edges"
                )
            cell_field = np.mean(
                payload.edge_dft[component][:, positions].reshape(
                    self.frequencies.size, payload.cell_indices.shape[0], 4
                ),
                axis=2,
            )
            absorbed += np.asarray(
                0.5
                * (
                    material_loss["xyz".index(component[1])]
                    if material_loss.ndim == 3
                    else material_loss
                )
                * np.abs(cell_field) ** 2,
                dtype=self.real_dtype,
            )
        return SARLocalPayload(
            cell_indices=payload.cell_indices,
            tag_id=payload.tag_id,
            material_id=payload.material_id,
            density=payload.density,
            absorbed_power_density=absorbed,
            excluded_pml_cell_count=payload.excluded_pml_cell_count,
            material_definitions=payload.material_definitions,
        )

    def mpi_signature(self):
        """Identify the complete shared output contract before MPI gathering."""

        return (
            type(self).__name__,
            self.output_id,
            tuple(float(value) for value in self.frequencies),
            self.model_mode,
            str(self.real_dtype),
            tuple(
                (name, tuple(map(tuple, offsets))) for name, offsets in self.edge_offsets.items()
            ),
            self.tag_names,
            tuple(int(value) for value in self.tag_ids),
            self.require_density,
            self.averaging_masses,
            self.normalisation,
            self.waveform_id,
            self.port_id,
            self.target_amplitude,
            self.target_power,
            self.target_flux,
            self.window_name,
            self.source_floor_db,
            self.spectrum_limit_mode,
            self.minimum_wavelength_cells,
            self.grid_iterations,
            self.grid_dt,
            tuple(float(value) for value in self.grid_spacing),
        )

    def _port_spectrum(self):
        if getattr(self, "model", None) is None:
            registry = port_output_registry(self.grid)
            if self.port_id not in registry:
                raise ValueError(f"SAR references unknown model port {self.port_id!r}")
            output = registry[self.port_id]
            port_grid = self.grid
        else:
            registry = model_port_output_registry(self.model)
            if self.port_id not in registry:
                raise ValueError(f"SAR references unknown model port {self.port_id!r}")
            binding = registry[self.port_id]
            output = binding.output
            port_grid = binding.grid
        return evaluate_port_power_spectrum(
            output, port_grid, self.frequencies, window=self.window_name
        )

    def _finalise_payload(
        self, payload: SARLocalPayload, grid_shape: tuple[int, int, int]
    ) -> SARResult:
        (
            source_spectrum,
            relative_db,
            source_valid,
            valid,
            scale,
            normalising_power,
            incident_power,
            incident_flux,
        ) = self._normalisation_data()
        absorbed = np.asarray(
            payload.absorbed_power_density * np.abs(scale[:, np.newaxis]) ** 2,
            dtype=self.real_dtype,
        )
        sar = np.asarray(absorbed / payload.density[np.newaxis, :], dtype=self.real_dtype)
        absorbed[~valid, :] = np.nan
        sar[~valid, :] = np.nan
        spatial_results = []
        if self.averaging_masses:
            density_volume = np.full(grid_shape, np.nan, dtype=np.float64)
            density_volume[tuple(payload.cell_indices.T)] = payload.density
            if self._spatial_average_plans is None:
                self._spatial_average_plans = tuple(
                    build_spatial_average_plan(
                        density_volume,
                        self.grid_spacing,
                        target_mass,
                        nthreads=self.nthreads,
                    )
                    for target_mass in self.averaging_masses
                )
        for plan in getattr(self, "_spatial_average_plans", None) or ():
            spatial_results.append(
                average_tagged_cells(plan, density_volume, payload.cell_indices, sar, valid)
            )
        self.result = SARResult(
            frequency=np.asarray(self.frequencies, dtype=self.real_dtype),
            cell_indices=payload.cell_indices.copy(),
            tag_id=payload.tag_id.copy(),
            material_id=payload.material_id.copy(),
            density=np.asarray(payload.density, dtype=self.real_dtype),
            source_spectrum=source_spectrum,
            source_relative_db=relative_db,
            source_valid=np.asarray(source_valid, dtype=bool),
            incident_power=incident_power,
            incident_flux=incident_flux,
            mesh_valid=np.asarray(self.mesh_valid, dtype=bool),
            valid=valid,
            cells_per_wavelength=np.asarray(self.cells_per_wavelength, dtype=self.real_dtype),
            limiting_material=self.limiting_material.copy(),
            absorbed_power_density=absorbed,
            sar=sar,
            spatial_averages=tuple(spatial_results),
            normalisation_scale=scale,
            normalising_power=normalising_power,
        )
        return self.result

    def finalise(self) -> SARResult:
        payload = self.local_payload()
        grid_shape = getattr(
            self,
            "grid_shape",
            tuple(int(value) for value in np.max(payload.cell_indices, axis=0) + 1),
        )
        return self._finalise_payload(payload, grid_shape)

    def finalise_mpi(self, payloads: list[SARLocalPayload], global_shape) -> SARResult:
        """Finalise gathered rank payloads on the MPI coordinator."""

        if not self._mpi_distributed:
            raise RuntimeError("finalise_mpi requires an MPI SAR monitor")
        if self.normalisation in ("waveform", "current_moment", "incident_flux"):
            self._prepare_yee_reference()
        payload = self.merge_local_payloads(payloads)
        payload = self._collocate_mpi_payload(payload, global_shape)
        self._mpi_material_definitions = payload.material_definitions
        self.excluded_pml_cell_count = payload.excluded_pml_cell_count
        self.grid_shape = tuple(int(value) for value in global_shape)
        self.cell_index_frame = "main-grid"
        self.cell_index_origin = np.zeros(3, dtype=np.float64)
        return self._finalise_payload(payload, self.grid_shape)

    def _write_material_catalogue(self, group):
        """Describe MPI output-local IDs without renumbering the reusable grid."""

        materials = getattr(self, "_mpi_material_definitions", None)
        if materials is not None:
            group["materials/id"] = np.asarray(list(materials), dtype=np.uint32)
            group.create_dataset(
                "materials/name",
                data=np.asarray([m.ID for m in materials.values()], dtype=object),
                dtype=h5py.string_dtype("utf-8"),
            )
            group["material_id"].attrs["Catalogue"] = "materials"

    def write_hdf5(self, basegrp) -> None:
        if self.result is None:
            self.finalise()
        result = self.result
        group = basegrp.create_group(f"sar/{self.output_id}")
        group.attrs["SchemaVersion"] = self.schema_version
        group.attrs["Quantity"] = "frequency-domain specific absorption rate"
        group.attrs["Units"] = "W/kg"
        group.attrs["AbsorbedPowerDensityUnits"] = "W/m3"
        group.attrs["DensityUnits"] = "kg/m3"
        group.attrs["Dimensionality"] = 2 if self.mode2d is not None else 3
        group.attrs["ModelMode"] = self.model_mode
        if self.mode2d is not None:
            group.attrs["Polarisation"] = self.mode2d.polarisation
            group.attrs["InvariantAxis"] = self.mode2d.invariant_axis_name
            group.attrs["LiveInvariantIndex"] = self.mode2d.live_index
            group.attrs["IntegrationMeasure"] = "per_unit_invariant_length"
        else:
            group.attrs["IntegrationMeasure"] = "volume"
        if self.waveform_id is not None:
            group.attrs["WaveformID"] = self.waveform_id
        group.attrs["TargetAmplitude"] = self.target_amplitude
        group.attrs["Normalisation"] = self.normalisation
        if self.normalisation == "waveform":
            group.attrs["NormalisationDefinition"] = "field_dft / waveform_dft * target_amplitude"
            group.attrs["SourceType"] = self._source_type
            group.attrs["SourceQuantity"] = self._source_quantity
            group.attrs["TargetAmplitudeUnits"] = self._source_units
        elif self.normalisation == "current_moment":
            group.attrs[
                "NormalisationDefinition"
            ] = "field_dft / (waveform_dft * source_length) * target_current_moment"
            group.attrs["SourceType"] = self._source_type
            group.attrs["SourceLength"] = self._source_length
            group.attrs["SourceLengthUnits"] = "m"
            group.attrs["TargetAmplitudeUnits"] = "A m"
        elif self.normalisation == "incident_flux":
            group.attrs[
                "NormalisationDefinition"
            ] = "field_dft * sqrt(target_flux / incident_plane_wave_flux)"
            group.attrs["SourceType"] = self._source_type
            group.attrs["TargetFlux"] = self.target_flux
            group.attrs["TargetFluxUnits"] = "W/m2"
        else:
            group.attrs[
                "NormalisationDefinition"
            ] = f"field_dft * sqrt(target_power / {self.normalisation})"
            group.attrs["PortID"] = self.port_id
            group.attrs["TargetPower"] = self.target_power
            group.attrs["TargetPowerUnits"] = "W/m" if self.mode2d is not None else "W"
        group.attrs["PhasorAmplitude"] = "peak"
        group.attrs["PhasorTimeDependence"] = PHASOR_TIME_DEPENDENCE
        group.attrs["ForwardTransformKernel"] = FORWARD_TRANSFORM_KERNEL
        group.attrs["Window"] = self.window_name
        if self.window_name == "hann_end":
            group.attrs["WindowTaperFraction"] = HANN_END_FRACTION
        group.attrs["CollectionBackend"] = self.collection_backend
        group.attrs["PMLCellPolicy"] = "excluded"
        group.attrs["ExcludedPMLCellCount"] = self.excluded_pml_cell_count
        group.attrs["CellIndexFrame"] = self.cell_index_frame
        group.attrs["CellIndexOrigin"] = self.cell_index_origin
        group.attrs["CellIndexOriginUnits"] = "m"
        centre_offset = np.asarray(self.grid_spacing) / 2
        if self.mode2d is not None and self.mode2d.polarisation == "TE":
            centre_offset[self.mode2d.invariant_axis] = 0
        group.attrs["CellCentreOffset"] = centre_offset
        group.attrs["CellCentreOffsetUnits"] = "m"
        group.attrs["SourceFloorDB"] = self.source_floor_db
        group.attrs["SpectrumLimitMode"] = self.spectrum_limit_mode
        group.attrs["MinimumWavelengthCells"] = self.minimum_wavelength_cells
        group.attrs["ActiveElectricComponents"] = np.asarray(tuple(self.edge_offsets), dtype="S")
        group.attrs["FieldCollocation"] = (
            "complex arithmetic mean of four parallel Yee edges per component"
            if self.mode2d is None or self.mode2d.polarisation == "TM"
            else "complex arithmetic mean of two tangential Yee edges per active component"
        )
        group.attrs["TagNames"] = np.asarray(self.tag_names, dtype="S")
        group["frequency"] = result.frequency
        group["cell_indices"] = result.cell_indices
        group["tag_id"] = result.tag_id
        group["material_id"] = result.material_id
        self._write_material_catalogue(group)
        group["density"] = result.density
        group["source_spectrum"] = result.source_spectrum
        group["source_relative_db"] = result.source_relative_db
        group["source_valid"] = result.source_valid.astype(np.uint8)
        group["incident_power"] = result.incident_power
        group["incident_flux"] = result.incident_flux
        group.attrs["IncidentPowerUnits"] = "W/m" if self.mode2d is not None else "W"
        group.attrs["IncidentFluxUnits"] = "W/m2"
        group.attrs["NormalisingPowerUnits"] = "W/m" if self.mode2d is not None else "W"
        group["normalisation_scale"] = result.normalisation_scale
        group["normalising_power"] = result.normalising_power
        group["mesh_valid"] = result.mesh_valid.astype(np.uint8)
        group["valid"] = result.valid.astype(np.uint8)
        group["cells_per_wavelength"] = result.cells_per_wavelength
        string_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(
            "limiting_material",
            data=np.asarray(result.limiting_material, dtype=object),
            dtype=string_dtype,
        )
        group["absorbed_power_density"] = result.absorbed_power_density
        group["sar"] = result.sar

        if result.spatial_averages:
            spatial_group = group.create_group("spatial_average")
            spatial_group.attrs["Algorithm"] = "IEC/IEEE 62704-1 two-step cubical averaging"
            spatial_group.attrs["DensityModel"] = "constant within each tagged FDTD cell"
            spatial_group.attrs["BackgroundPolicy"] = "cells outside selected tags are background"
            for averaged in result.spatial_averages:
                averaged_group = spatial_group.create_group(mass_group_label(averaged.target_mass))
                averaged_group.attrs["TargetMass"] = averaged.target_mass
                averaged_group.attrs["TargetMassUnits"] = "kg"
                averaged_group["sar"] = averaged.sar
                averaged_group["status"] = averaged.status
                averaged_group["averaging_mass"] = averaged.averaging_mass
                averaged_group["averaging_volume"] = averaged.averaging_volume
                averaged_group["orientation"] = averaged.orientation
                averaged_group["peak_sar"] = averaged.peak_sar
                averaged_group["peak_cell"] = averaged.peak_cell

        summaries = group.create_group("tags")
        for name, tag_id in zip(self.tag_names, self.tag_ids):
            selection = result.tag_id == tag_id
            mass = float(np.sum(result.density[selection]) * self.cell_measure)
            absorbed_power = np.asarray(
                np.nansum(result.absorbed_power_density[:, selection], axis=1) * self.cell_measure,
                dtype=self.real_dtype,
            )
            # An all-NaN invalid row must not become a reported zero after
            # nansum. Valid zero-loss and empty-tag sums remain zero.
            absorbed_power[~result.valid] = np.nan
            tag_group = summaries.create_group(name)
            tag_group.attrs["TagID"] = int(tag_id)
            tag_group.attrs["CellCount"] = int(np.count_nonzero(selection))
            if self.mode2d is None:
                tag_group.attrs["Mass"] = mass
                tag_group.attrs["MassUnits"] = "kg"
                tag_group["absorbed_power"] = absorbed_power
                tag_group.attrs["AbsorbedPowerUnits"] = "W"
            else:
                tag_group.attrs["MassPerLength"] = mass
                tag_group.attrs["MassPerLengthUnits"] = "kg/m"
                tag_group["absorbed_power_per_length"] = absorbed_power
                tag_group.attrs["AbsorbedPowerPerLengthUnits"] = "W/m"
            tag_group["mass_average_sar"] = (
                np.full_like(absorbed_power, np.nan) if mass == 0 else absorbed_power / mass
            )
            peak_sar = np.full(result.frequency.shape, np.nan, dtype=self.real_dtype)
            for frequency_index in np.flatnonzero(result.valid):
                peak_sar[frequency_index] = np.max(
                    result.sar[frequency_index, selection], initial=0.0
                )
            tag_group["peak_voxel_sar"] = peak_sar


class RadiometryMonitor(SARMonitor):
    """Sparse frequency-domain absorbed-power and radiometric weighting output."""

    schema_version = 1

    def __init__(self, grid: "FDTDGrid", **kwargs) -> None:
        super().__init__(
            grid,
            averaging_masses=(),
            require_density=False,
            **kwargs,
        )

    def _finalise_payload(
        self, payload: SARLocalPayload, grid_shape: tuple[int, int, int]
    ) -> RadiometryResult:
        del grid_shape
        (
            source_spectrum,
            relative_db,
            source_valid,
            valid,
            scale,
            normalising_power,
            incident_power,
            incident_flux,
        ) = self._normalisation_data()
        absorbed = np.asarray(
            payload.absorbed_power_density * np.abs(scale[:, np.newaxis]) ** 2,
            dtype=self.real_dtype,
        )
        if self.normalisation in ("incident_power", "accepted_power"):
            reference = float(self.target_power)
        elif self.normalisation == "incident_flux":
            reference = float(self.target_flux)
        else:
            reference = float(self.target_amplitude) ** 2
        normalised = np.asarray(absorbed / reference, dtype=self.real_dtype)
        absorbed[~valid, :] = np.nan
        normalised[~valid, :] = np.nan
        self.result = RadiometryResult(
            frequency=np.asarray(self.frequencies, dtype=self.real_dtype),
            cell_indices=payload.cell_indices.copy(),
            tag_id=payload.tag_id.copy(),
            material_id=payload.material_id.copy(),
            source_spectrum=source_spectrum,
            source_relative_db=relative_db,
            source_valid=np.asarray(source_valid, dtype=bool),
            incident_power=incident_power,
            incident_flux=incident_flux,
            mesh_valid=np.asarray(self.mesh_valid, dtype=bool),
            valid=valid,
            cells_per_wavelength=np.asarray(self.cells_per_wavelength, dtype=self.real_dtype),
            limiting_material=self.limiting_material.copy(),
            absorbed_power_density=absorbed,
            normalised_absorption_density=normalised,
            normalisation_scale=scale,
            normalising_power=normalising_power,
        )
        return self.result

    def write_hdf5(self, basegrp) -> None:
        if self.result is None:
            self.finalise()
        result = self.result
        group = basegrp.create_group(f"radiometry/{self.output_id}")
        group.attrs["SchemaVersion"] = self.schema_version
        group.attrs["Quantity"] = "frequency-domain radiometric absorption weighting"
        group.attrs["AbsorbedPowerDensityUnits"] = "W/m3"
        group.attrs["Dimensionality"] = 2 if self.mode2d is not None else 3
        group.attrs["ModelMode"] = self.model_mode
        if self.mode2d is not None:
            group.attrs["Polarisation"] = self.mode2d.polarisation
            group.attrs["InvariantAxis"] = self.mode2d.invariant_axis_name
            group.attrs["LiveInvariantIndex"] = self.mode2d.live_index
            group.attrs["IntegrationMeasure"] = "per_unit_invariant_length"
        else:
            group.attrs["IntegrationMeasure"] = "volume"
        if self.waveform_id is not None:
            group.attrs["WaveformID"] = self.waveform_id
        group.attrs["TargetAmplitude"] = self.target_amplitude
        group.attrs["Normalisation"] = self.normalisation
        if self.normalisation == "waveform":
            group.attrs["NormalisationDefinition"] = "field_dft / waveform_dft * target_amplitude"
            group.attrs["SourceType"] = self._source_type
            group.attrs["SourceQuantity"] = self._source_quantity
            group.attrs["TargetAmplitudeUnits"] = self._source_units
            group.attrs[
                "NormalisedAbsorptionMeaning"
            ] = "absorbed power per squared source-native amplitude"
        elif self.normalisation == "current_moment":
            group.attrs[
                "NormalisationDefinition"
            ] = "field_dft / (waveform_dft * source_length) * target_current_moment"
            group.attrs["SourceType"] = self._source_type
            group.attrs["SourceLength"] = self._source_length
            group.attrs["SourceLengthUnits"] = "m"
            group.attrs["TargetAmplitudeUnits"] = "A m"
            group.attrs[
                "NormalisedAbsorptionMeaning"
            ] = "absorbed power per squared electric-current moment"
        elif self.normalisation == "incident_flux":
            group.attrs[
                "NormalisationDefinition"
            ] = "field_dft * sqrt(target_flux / incident_plane_wave_flux)"
            group.attrs["SourceType"] = self._source_type
            group.attrs["TargetFlux"] = self.target_flux
            group.attrs["TargetFluxUnits"] = "W/m2"
            group.attrs["NormalisedAbsorptionMeaning"] = "absorption cross-section density"
        else:
            group.attrs[
                "NormalisationDefinition"
            ] = f"field_dft * sqrt(target_power / {self.normalisation})"
            group.attrs["PortID"] = self.port_id
            group.attrs["TargetPower"] = self.target_power
            group.attrs["TargetPowerUnits"] = "W/m" if self.mode2d is not None else "W"
            group.attrs["NormalisedAbsorptionMeaning"] = "absorbed-power fraction density"
        if self.normalisation in ("incident_power", "accepted_power"):
            normalised_units = "1/m2" if self.mode2d is not None else "1/m3"
            integrated_units = "1"
        elif self.normalisation == "incident_flux":
            normalised_units = "1/m"
            integrated_units = "m" if self.mode2d is not None else "m2"
        else:
            invariant = "/m" if self.mode2d is not None else ""
            amplitude_units = (
                "A m" if self.normalisation == "current_moment" else self._source_units
            )
            normalised_units = f"W/m3/({amplitude_units})2"
            integrated_units = f"W{invariant}/({amplitude_units})2"
        group.attrs["NormalisedAbsorptionDensityUnits"] = normalised_units
        group.attrs["IntegratedNormalisedAbsorptionUnits"] = integrated_units
        group.attrs["PhasorAmplitude"] = "peak"
        group.attrs["PhasorTimeDependence"] = PHASOR_TIME_DEPENDENCE
        group.attrs["ForwardTransformKernel"] = FORWARD_TRANSFORM_KERNEL
        group.attrs["Window"] = self.window_name
        if self.window_name == "hann_end":
            group.attrs["WindowTaperFraction"] = HANN_END_FRACTION
        group.attrs["CollectionBackend"] = self.collection_backend
        group.attrs["PMLCellPolicy"] = "excluded"
        group.attrs["ExcludedPMLCellCount"] = self.excluded_pml_cell_count
        group.attrs["CellIndexFrame"] = self.cell_index_frame
        group.attrs["CellIndexOrigin"] = self.cell_index_origin
        group.attrs["CellIndexOriginUnits"] = "m"
        centre_offset = np.asarray(self.grid_spacing) / 2
        if self.mode2d is not None and self.mode2d.polarisation == "TE":
            centre_offset[self.mode2d.invariant_axis] = 0
        group.attrs["CellCentreOffset"] = centre_offset
        group.attrs["CellCentreOffsetUnits"] = "m"
        group.attrs["SourceFloorDB"] = self.source_floor_db
        group.attrs["SpectrumLimitMode"] = self.spectrum_limit_mode
        group.attrs["MinimumWavelengthCells"] = self.minimum_wavelength_cells
        group.attrs["ActiveElectricComponents"] = np.asarray(tuple(self.edge_offsets), dtype="S")
        group.attrs["TagNames"] = np.asarray(self.tag_names, dtype="S")
        group["frequency"] = result.frequency
        group["cell_indices"] = result.cell_indices
        group["tag_id"] = result.tag_id
        group["material_id"] = result.material_id
        group["source_spectrum"] = result.source_spectrum
        self._write_material_catalogue(group)
        group["source_relative_db"] = result.source_relative_db
        group["source_valid"] = result.source_valid.astype(np.uint8)
        group["incident_power"] = result.incident_power
        group["incident_flux"] = result.incident_flux
        group.attrs["IncidentPowerUnits"] = "W/m" if self.mode2d is not None else "W"
        group.attrs["IncidentFluxUnits"] = "W/m2"
        group.attrs["NormalisingPowerUnits"] = "W/m" if self.mode2d is not None else "W"
        group["normalisation_scale"] = result.normalisation_scale
        group["normalising_power"] = result.normalising_power
        group["mesh_valid"] = result.mesh_valid.astype(np.uint8)
        group["valid"] = result.valid.astype(np.uint8)
        group["cells_per_wavelength"] = result.cells_per_wavelength
        string_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(
            "limiting_material",
            data=np.asarray(result.limiting_material, dtype=object),
            dtype=string_dtype,
        )
        group["absorbed_power_density"] = result.absorbed_power_density
        group["normalised_absorption_density"] = result.normalised_absorption_density

        summaries = group.create_group("tags")
        for name, tag_id in zip(self.tag_names, self.tag_ids):
            selection = result.tag_id == tag_id
            absorbed_power = np.asarray(
                np.nansum(result.absorbed_power_density[:, selection], axis=1) * self.cell_measure,
                dtype=self.real_dtype,
            )
            integrated = np.asarray(
                np.nansum(result.normalised_absorption_density[:, selection], axis=1)
                * self.cell_measure,
                dtype=self.real_dtype,
            )
            absorbed_power[~result.valid] = np.nan
            integrated[~result.valid] = np.nan
            tag_group = summaries.create_group(name)
            tag_group.attrs["TagID"] = int(tag_id)
            tag_group.attrs["CellCount"] = int(np.count_nonzero(selection))
            if self.mode2d is None:
                tag_group["absorbed_power"] = absorbed_power
                tag_group.attrs["AbsorbedPowerUnits"] = "W"
            else:
                tag_group["absorbed_power_per_length"] = absorbed_power
                tag_group.attrs["AbsorbedPowerPerLengthUnits"] = "W/m"
            tag_group["normalised_absorption"] = integrated
            tag_group.attrs["NormalisedAbsorptionUnits"] = integrated_units


def compile_sar_outputs(grid: "FDTDGrid", *, model: "Model | None" = None) -> None:
    """Compile deferred SAR requests after material IDs are available."""

    if grid.sar_monitors:
        return
    for spec in grid.sar_specs:
        monitor = SARMonitor(
            grid,
            output_id=spec.output_id,
            frequencies=spec.frequencies,
            tags=spec.tags,
            waveform_id=spec.waveform_id,
            target_amplitude=spec.target_amplitude,
            spectrum_limit=spec.spectrum_limit,
            source_floor_db=spec.source_floor_db,
            window=spec.window,
            averaging_masses=spec.averaging_masses,
            normalisation=spec.normalisation,
            port_id=spec.port_id,
            target_power=spec.target_power,
            target_flux=spec.target_flux,
            model=model,
        )
        grid.sar_monitors.append(monitor)
        if spec.owner is not None:
            spec.owner._monitor = monitor
    for spec in getattr(grid, "radiometry_specs", ()):
        monitor = RadiometryMonitor(
            grid,
            output_id=spec.output_id,
            frequencies=spec.frequencies,
            tags=spec.tags,
            waveform_id=spec.waveform_id,
            target_amplitude=spec.target_amplitude,
            spectrum_limit=spec.spectrum_limit,
            source_floor_db=spec.source_floor_db,
            window=spec.window,
            normalisation=spec.normalisation,
            port_id=spec.port_id,
            target_power=spec.target_power,
            target_flux=spec.target_flux,
            model=model,
        )
        grid.sar_monitors.append(monitor)
        if spec.owner is not None:
            spec.owner._monitor = monitor
