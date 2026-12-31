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

from __future__ import annotations

import logging
import math
from bisect import bisect_left, bisect_right
from copy import copy, deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

import gprMax.config as config

if TYPE_CHECKING:
    from gprMax.grid.fdtd_grid import FDTDGrid

from gprMax.cuda_opencl.terminal import pack_volume_edges
from gprMax.eigenmode_plotting import plot_eigenmode_excitation, plot_eigenmode_port_fields
from gprMax.fdfd_eigenmode_solver.fdfd_1d_mode_solver import FDFD_1D_mode_solver
from gprMax.fdfd_eigenmode_solver.fdfd_2d_mode_solver import FDFD_2D_mode_solver
from gprMax.fdfd_eigenmode_solver.numerical_dispersion import (
    discrete_angular_frequency,
    modal_propagation,
)
from gprMax.fdfd_eigenmode_solver.surface_impedance_operator import (
    BoundaryAmpereRow,
    BoundaryMagneticTerm,
    FDFDSurfaceBoundary,
    boundary_edge_relative_permittivity,
    evaluate_surface_ade,
)
from gprMax.modal_window import pec_electric_masks, pmc_symmetry_window_edges, release_pmc_edges
from gprMax.terminal_geometry import device_axis, edge_view, prescribe_voltage, terminal_edges
from gprMax.waveforms import Waveform, sample_drive

from .cython.eigenmode_source import update_eigenmode_electric as updateEigenmode_electric
from .cython.eigenmode_source import update_eigenmode_magnetic as updateEigenmode_magnetic
from .cython.plane_wave import (
    calculate1DWaveformValues,
    getSource,
    updatePlaneWave_electric,
    updatePlaneWave_electric_axial,
    updatePlaneWave_electric_dispersive,
    updatePlaneWave_electric_dispersive_axial,
    updatePlaneWave_magnetic,
    updatePlaneWave_magnetic_axial,
)
from .utilities.tfsf_background import validate_plane_wave_tfsf_background
from .utilities.utilities import round_value

logger = logging.getLogger(__name__)


class Source:
    """Super-class which describes a generic source."""

    def __init__(self):
        self.ID: str
        self.polarisation = None
        self.span = 1
        self.coord = np.zeros(3, dtype=np.int32)
        self.coordorigin = np.zeros(3, dtype=np.int32)
        self.start = 0.0
        self.stop = 0.0
        self.waveformID = None
        # Waveform values for sources that need to be calculated on whole timesteps
        self.waveformvalues_wholedt = None
        # Waveform values for sources that need to be calculated on half timesteps
        self.waveformvalues_halfdt = None

    def _waveform_cache_key(self, G):
        """Identify the sampled drive, including its window and grid timing."""
        waveform = next(w for w in G.waveforms if w.ID == self.waveformID)
        return (
            id(waveform),
            self.waveformID,
            tuple(getattr(waveform, name, None) for name in ("type", "amp", "freq", "userfunc")),
            self.start,
            self.stop,
            G.dt,
            G.iterations,
            np.dtype(config.sim_config.dtypes["float_or_double"]),
        )

    def _reuse_waveform_values(self, G, sources, names):
        """Reuse only an unchanged donor sampled with this exact configuration."""
        key = self._waveform_cache_key(G)
        for source in sources:
            cache = getattr(source, "_waveform_cache", None)
            if source is self or cache is None or cache[0] != key or cache[1] != names:
                continue
            # Study resampling replaces arrays; those scaled/case-specific
            # histories must not become construction-time cache donors.
            if not all(getattr(source, name) is values for name, values in zip(names, cache[2])):
                continue
            for name, values in zip(names, cache[2]):
                setattr(self, name, values)
            self._waveform_cache = cache
            return True
        return False

    def _cache_waveform_values(self, G, names):
        self._waveform_cache = (
            self._waveform_cache_key(G),
            names,
            tuple(getattr(self, name) for name in names),
        )

    @property
    def xcoord(self) -> int:
        return self.coord[0]

    @xcoord.setter
    def xcoord(self, value: int):
        self.coord[0] = value

    @property
    def ycoord(self) -> int:
        return self.coord[1]

    @ycoord.setter
    def ycoord(self, value: int):
        self.coord[1] = value

    @property
    def zcoord(self) -> int:
        return self.coord[2]

    @zcoord.setter
    def zcoord(self, value: int):
        self.coord[2] = value

    @property
    def xcoordorigin(self) -> int:
        return self.coordorigin[0]

    @xcoordorigin.setter
    def xcoordorigin(self, value: int):
        self.coordorigin[0] = value

    @property
    def ycoordorigin(self) -> int:
        return self.coordorigin[1]

    @ycoordorigin.setter
    def ycoordorigin(self, value: int):
        self.coordorigin[1] = value

    @property
    def zcoordorigin(self) -> int:
        return self.coordorigin[2]

    @zcoordorigin.setter
    def zcoordorigin(self, value: int):
        self.coordorigin[2] = value


class EigenmodeAnchorMismatchError(ValueError):
    """Raised when the same modal branch cannot be tracked between anchors."""

    def __init__(
        self,
        message,
        *,
        first_frequency=None,
        second_frequency=None,
        mode_index=None,
        overlap=None,
        context=None,
    ):
        self.detail = message
        self.first_frequency = first_frequency
        self.second_frequency = second_frequency
        self.mode_index = mode_index
        self.overlap = overlap
        self.context = context
        super().__init__(
            message
            + " This may indicate a degenerate mode or mode crossing. Use a single "
            + "explicit frequency anchor for this port if a constant modal basis "
            + "across the band is acceptable."
        )


def _trim_failed_guard_anchors(frequencies, mismatch, fmin, fmax):
    """Trim an untrackable spectral guard while retaining its inner anchor."""

    first = mismatch.first_frequency
    second = mismatch.second_frequency
    if first is None or second is None:
        return None
    frequencies = tuple(float(value) for value in frequencies)
    tolerance = 1e-12 * max(abs(float(fmin)), abs(float(fmax)), 1.0)
    if second <= fmin + tolerance:
        trimmed = tuple(value for value in frequencies if value >= second - tolerance)
        return ("lower", second, trimmed) if len(trimmed) > 1 else None
    if first >= fmax - tolerance:
        trimmed = tuple(value for value in frequencies if value <= first + tolerance)
        return ("upper", first, trimmed) if len(trimmed) > 1 else None
    return None


def initialise_eigenmode_ports(grid):
    """Initialise each port without allowing passive ports to rebuild a source."""

    ports = [*grid.eigenmodesources, *grid.eigenmodereceivers]
    if not ports:
        return
    from gprMax.dgtd.port_modes import solver_context

    with solver_context(getattr(port, "aperture_solver", "cpu") for port in ports):
        _initialise_port_banks(grid, ports)


def _initialise_port_banks(grid, ports):
    grid.eigenmodeports.clear()
    band = grid.eigenmodeband
    for port in ports:
        requested = getattr(port, "requested_anchor_policy", port.anchor_policy)
        candidates = tuple(float(value) for value in (port.frequencies or (port.frequency,)))
        guard_trimmed = False
        single_fallback = False

        while True:
            port.frequency = candidates[0]
            port.frequencies = candidates
            # Suppress the legacy recursive fallback so this outer loop can
            # distinguish a guard-local mismatch from an in-band mismatch.
            port.anchor_policy = "coordinated_auto" if requested == "auto" else requested
            port.port_monitor = None
            try:
                port.grid_init(grid)
            except EigenmodeAnchorMismatchError as mismatch:
                port.anchor_policy = requested
                if requested != "auto":
                    raise

                guard_result = _trim_failed_guard_anchors(
                    candidates,
                    mismatch,
                    band.fmin,
                    band.fmax,
                )
                if guard_result is not None:
                    side, retained_frequency, trimmed = guard_result
                    if trimmed != candidates:
                        detail = mismatch.detail.rstrip(" .")
                        logger.warning(
                            f"{detail}, within the {side} spectral guard "
                            f"outside the requested {band.fmin:g} to "
                            f"{band.fmax:g} Hz band. Automatic eigenmode port "
                            f"{port.port_index} will retain broadband tracking "
                            f"from {retained_frequency:g} Hz and use that "
                            "endpoint modal profile across the trimmed "
                            "significant-spectrum tail."
                        )
                        candidates = trimmed
                        guard_trimmed = True
                        if port in grid.eigenmodesources:
                            port.spectrum_coverage_policy = "allow"
                        continue

                fallback = float(port.fallback_frequency)
                detail = mismatch.detail.rstrip(" .")
                logger.warning(
                    f"{detail}. Automatic eigenmode port {port.port_index} will "
                    f"therefore use the single modal anchor at {fallback:g} Hz. "
                    "Its modal decomposition and S-parameters may be inaccurate "
                    "toward frequencies far from this anchor. Inspect the failed "
                    "mode for cutoff, degeneracy, or an artificial port-boundary "
                    "mode."
                )
                candidates = (fallback,)
                guard_trimmed = False
                single_fallback = True
                continue

            port.anchor_policy = requested
            current_policy = getattr(port, "resolved_anchor_policy", requested)
            if requested != "auto":
                port.resolved_anchor_policy = "explicit"
            elif current_policy in {"auto", "auto_broadband", "explicit"}:
                if single_fallback:
                    port.resolved_anchor_policy = "auto_single_fallback"
                elif guard_trimmed:
                    port.resolved_anchor_policy = "auto_broadband_guard_trimmed"
                else:
                    port.resolved_anchor_policy = "auto_broadband"
            break

    # Additional drives on an already-solved physical port reuse its modal
    # anchor bank. They are independent timestep sources but deliberately do
    # not own another monitor or repeat the FDFD solve.
    additional_sources = []
    for owner in tuple(grid.eigenmodesources):
        for drive in tuple(getattr(owner, "drive_specs", ()))[1:]:
            source = copy(owner)
            source.port_monitor = None
            source.drive_specs = (drive,)
            source.set_drive_parameters(drive)
            source.configure_cached_excitation(grid, drive.mode_index, drive.waveform)
            source.port_monitor = owner.port_monitor
            source._plot_eigenmode_excitation(grid)
            source.port_monitor = None
            additional_sources.append(source)
        if owner.port_monitor is not None:
            owner.port_monitor.set_drive_metadata(getattr(owner, "drive_specs", ()))
    grid.eigenmodesources.extend(additional_sources)


def matched_component_plane(normal_axis, plane, direction, component):
    """Return the Yee material plane for a component of a matched aperture.

    Tangential E and normal H live on the aperture. Normal E and tangential
    H live half a step into the device, in the cell below a minus port.
    """
    cell_centred = component == normal_axis or (component >= 3 and component != normal_axis + 3)
    return plane - 1 if direction == "-" and cell_centred else plane


class EigenmodeSource(Source):
    """Holds data for an eigenmode source and prepares material slices.

    `grid_init()` runs after geometry has been converted to Yee component
    material IDs, so it is the right place to extract material data from
    `G.ID`, solve the transverse mode, and prepare modal fields for TF/SF
    injection.
    """

    FDFD_PEC_PROPERTY = np.inf + 0j
    FDFD_PMC_PROPERTY = np.inf + 0j
    COMPLEX_PROFILE_TOLERANCE = 1e-8
    ANCHOR_OVERLAP_WARNING_THRESHOLD = 0.9
    ANCHOR_OVERLAP_ERROR_THRESHOLD = 0.6

    def __init__(self, G):
        super().__init__()
        self.normal = None
        self.direction = None
        self.normal_axis = None
        self.transverse_axes = None
        self.invariant_axis = None
        self.physical_transverse_axis = None
        self.domain_polarization = None
        self.transverse_start = None
        self.transverse_stop = None
        self.global_transverse_start = None
        self.global_transverse_stop = None
        self.mode_index = None
        self.mode_count = None
        self.mode_indices = ()
        from gprMax.eigenmode_config import EigenmodeTrackingConfig

        self.tracking = "legacy"
        self.aperture_solver = "cpu"
        self.verification = "fast"
        self.tracking_config = EigenmodeTrackingConfig()
        self.tracking_diagnostics = None
        self.anchor_quality_diagnostics = []
        self._auto_numerical_valid = None
        self._auto_tracking_mode_count = None
        self.degenerate = ()
        self.symmetry_diagnostics = []
        self.separation_diagnostics = []
        self.separation_attempts = []
        self.transport_diagnostics = []
        self.transport_attempts = []
        self.symmetry_detection = None
        self.mode_polarizations = {}
        self.degenerate_diagnostics = []
        self._degenerate_masks = {}
        self.frequency = None
        self.frequencies = None
        self.anchor_policy = "explicit"
        self.requested_anchor_policy = "explicit"
        self.resolved_anchor_policy = "explicit"
        self.fallback_frequency = None
        self.spectral_threshold = 1e-3
        self.spectrum_coverage_policy = "error"
        self.plane_index = None
        self.global_plane_index = None
        self.tfsf_owned_lower = np.zeros(3, dtype=np.int32)
        self.tfsf_owned_upper = np.zeros(3, dtype=np.int32)
        self.mpi_coordinator = True
        self.complex_eps_r_uu = None
        self.complex_eps_r_vv = None
        self.complex_eps_r_ww = None
        self.complex_mu_r_uu = None
        self.complex_mu_r_vv = None
        self.complex_mu_r_ww = None
        self.surface_impedance_fdfd_edges = 0
        self._reported_surface_pec_rows = None
        self.fdfd_surface_boundary = None
        self.modal_e = None
        self.modal_h = None
        self.modal_e_real = None
        self.modal_h_real = None
        self.neff = None
        self.complex_neff = None
        self.mode_solver = None
        self.mode_solvers = None
        self.anchor_modal_e = None
        self.anchor_modal_h = None
        self.anchor_complex_neff = None
        self.anchor_operator_neff = None
        self.anchor_overlaps = None
        # Rectangular candidate-anchor bank used by the modal monitor.  The
        # excitation fields above may be a per-mode subset of this bank.
        self.port_anchor_frequencies = None
        self.port_anchor_e = None
        self.port_anchor_h = None
        self.port_anchor_neff = None
        self.port_anchor_operator_neff = None
        self.port_anchor_mode_valid = None
        self.port_anchor_mode_reference_valid = None
        self.port_anchor_mode_propagating = None
        self.port_anchor_balanced_power = None
        self.port_mode_anchor_policies = None
        self.port_mode_solvers = None
        self.broadband_e_envelopes = None
        self.broadband_h_envelopes = None
        self.broadband_modal_e_real = None
        self.broadband_modal_e_imag = None
        self.broadband_modal_h_real = None
        self.broadband_modal_h_imag = None
        self.broadband_input_waveform = None
        self.broadband_reconstructed_waveform = None
        self.broadband_waveform_error = None
        self.representative_frequency = None
        self.complex_profile_phase = None
        self.complex_profile_residual = None
        self.uses_quadrature = False
        self.single_frequency_iq_reasons = ()
        # None selects the default policy: write modal-field plots for a
        # geometry-only build, but not for a normal simulation. True and False
        # explicitly override that policy.
        self.plot_fields = None
        # The excitation waveform/DFT figure has an independent control with
        # the same geometry-only default policy as modal-field figures.
        self.plot_waveform = None
        self.port_index = None
        self.port_id = None
        self.dft_start = None
        self.dft_stop = None
        self.dft_points = None
        self.dft_frequencies = None
        self.port_monitor = None
        self.drive_specs = ()
        self.drive_amplitude = 1.0
        self.drive_power = 1.0
        self.drive_phase_deg = 0.0
        self.drive_delay_s = 0.0

    def set_drive_parameters(self, drive):
        """Attach the scalar and spectral controls for one modal drive."""

        self.drive_amplitude = float(drive.amplitude)
        self.drive_power = float(drive.power)
        self.drive_phase_deg = float(drive.phase_deg)
        self.drive_delay_s = float(drive.delay_s)
        self.plot_waveform = drive.plot_waveform

    def _drive_spectral_factor(self, frequencies):
        phase = np.deg2rad(self.drive_phase_deg)
        frequencies = np.asarray(frequencies, dtype=np.float64)
        return self.drive_amplitude * np.exp(
            1j * phase - 1j * 2 * np.pi * frequencies * self.drive_delay_s
        )

    def _drive_requires_quadrature(self):
        phase = math.remainder(self.drive_phase_deg, 360.0)
        return abs(phase) > 1e-12 or self.drive_delay_s != 0.0

    def grid_init(self, G):
        """Prepare source data that depends on the final built Yee grid."""
        if self.degenerate or self.tracking == "auto":
            self._tracking_grid = SimpleNamespace(dl=np.array(G.dl, copy=True))
            self._tracking_impedance = config.sim_config.em_consts["z0"]
        if self.plane_index is None:
            self.plane_index = self._select_plane_index(G)
        frequencies = tuple(self.frequencies or (self.frequency,))
        if len(frequencies) > 1:
            try:
                self._solve_broadband_eigenmode(G, frequencies)
            except EigenmodeAnchorMismatchError as exc:
                if self.anchor_policy != "auto":
                    raise
                self._fallback_to_single_anchor(G, exc)
        else:
            self.frequency = frequencies[0]
            self._extract_frequency_dependent_materials(G)
            self._solve_eigenmode(G)
            if self.tracking == "auto":
                from gprMax.eigenmode_tracking import track_solver_bank

                track_solver_bank(self, frequencies, (self.mode_solver,), self.mode_count)
            self._require_forward_power(
                self.mode_solver,
                self.mode_index,
                self.frequency,
                centre=(self.anchor_policy == "auto"),
            )
            self._prepare_port_anchor_bank(
                frequencies,
                (self.mode_solver,),
                tuple(self.mode_indices or range(1, self.mode_count + 1)),
            )
            if self.degenerate:
                position = self.mode_indices.index(self.mode_index)
                self.modal_e = self.port_anchor_e[0][position]
                self.modal_h = self.port_anchor_h[0][position]
            self._prepare_single_frequency_injection(G)
        if self.tracking == "auto":
            from gprMax.eigenmode_tracking import assess_anchor_quality

            assess_anchor_quality(
                self,
                G,
                tuple(self.port_anchor_frequencies),
                tuple(self.port_mode_solvers),
                tuple(self.mode_indices or range(1, self.mode_count + 1)),
            )
        self._register_port_monitor(G)

    def _solve_padding_verification(self, G, frequency, padding_fraction):
        """Solve the same port on a larger in-model window, without PML cells."""
        if hasattr(G, "global_size"):
            return None, None, "mpi_padding_verification_unavailable"
        original_start = tuple(int(value) for value in self.transverse_start)
        original_stop = tuple(int(value) for value in self.transverse_stop)
        desired = tuple(
            max(1, int(math.ceil((stop - start) * float(padding_fraction))))
            for start, stop in zip(original_start, original_stop)
        )
        lower_limit, upper_limit = [], []
        for axis in self.transverse_axes:
            axis_name = "xyz"[axis]
            lower_limit.append(int(G.pmls["thickness"][f"{axis_name}0"]))
            upper_limit.append(int(G.size[axis] - G.pmls["thickness"][f"{axis_name}max"]))
        new_start = tuple(start - pad for start, pad in zip(original_start, desired))
        new_stop = tuple(stop + pad for stop, pad in zip(original_stop, desired))
        if any(start < limit for start, limit in zip(new_start, lower_limit)) or any(
            stop > limit for stop, limit in zip(new_stop, upper_limit)
        ):
            return None, None, "insufficient_non_pml_exterior_geometry"

        saved_names = (
            "frequency",
            "transverse_start",
            "transverse_stop",
            "complex_eps_r_uu",
            "complex_eps_r_vv",
            "complex_eps_r_ww",
            "complex_mu_r_uu",
            "complex_mu_r_vv",
            "complex_mu_r_ww",
            "fdfd_surface_boundary",
            "surface_impedance_fdfd_edges",
            "mode_solver",
            "modal_e",
            "modal_h",
            "complex_neff",
            "neff",
            "modal_e_real",
            "modal_h_real",
        )
        missing = object()
        saved = {name: getattr(self, name, missing) for name in saved_names}
        try:
            self.frequency = float(frequency)
            self.transverse_start = new_start
            self.transverse_stop = new_stop
            self._extract_frequency_dependent_materials(G)
            self._solve_eigenmode(G)
            return self.mode_solver, desired, None
        except Exception as exc:
            return None, None, f"padding_verification_failed:{type(exc).__name__}"
        finally:
            for name, value in saved.items():
                if value is missing:
                    if hasattr(self, name):
                        delattr(self, name)
                else:
                    setattr(self, name, value)

    def configure_cached_excitation(self, G, mode_index, waveform):
        """Prepare one excitation from this port's cached modal anchor bank.

        The transverse FDFD problems are deliberately not solved here.  This
        method is used by reusable eigenmode studies after the first geometry
        build, when every declared port already owns a phase-aligned anchor
        bank prepared by :meth:`grid_init`.
        """

        mode_index = int(mode_index)
        mode_indices = tuple(int(value) for value in self.mode_indices)
        if mode_index not in mode_indices:
            raise ValueError(
                f"Eigenmode port {self.port_index} does not monitor mode "
                f"{mode_index}; available modes are {mode_indices}."
            )
        if self.port_anchor_frequencies is None or self.port_anchor_mode_valid is None:
            raise RuntimeError(
                f"Eigenmode port {self.port_index} has no reusable modal anchor bank."
            )

        mode_position = mode_indices.index(mode_index)
        used = np.flatnonzero(self.port_anchor_mode_valid[:, mode_position])
        if used.size == 0:
            raise ValueError(
                f"Eigenmode port {self.port_index} mode {mode_index} has no "
                "propagating anchor suitable for excitation."
            )

        self.mode_index = mode_index
        self.waveform = waveform
        self.waveformID = waveform.ID
        self.start = 0
        self.stop = G.timewindow
        self.uses_quadrature = False
        self.single_frequency_iq_reasons = ()
        self.broadband_e_envelopes = None
        self.broadband_h_envelopes = None
        self.broadband_modal_e_real = None
        self.broadband_modal_e_imag = None
        self.broadband_modal_h_real = None
        self.broadband_modal_h_imag = None
        self.broadband_input_waveform = None
        self.broadband_reconstructed_waveform = None
        self.broadband_waveform_error = None
        self.complex_profile_phase = None
        self.complex_profile_residual = None
        self.representative_frequency = None

        frequencies = tuple(float(self.port_anchor_frequencies[index]) for index in used)
        self.frequencies = frequencies
        self.anchor_modal_e = [
            [
                np.array(field, dtype=np.complex128, copy=True)
                for field in self.port_anchor_e[index][mode_position]
            ]
            for index in used
        ]
        self.anchor_modal_h = [
            [
                np.array(field, dtype=np.complex128, copy=True)
                for field in self.port_anchor_h[index][mode_position]
            ]
            for index in used
        ]
        self.anchor_complex_neff = np.asarray(
            [self.port_anchor_neff[index, mode_position] for index in used],
            dtype=np.complex128,
        )
        self.anchor_operator_neff = (
            None
            if self.port_anchor_operator_neff is None
            else self.port_anchor_operator_neff[used, mode_position].copy()
        )
        self.mode_solvers = [self.port_mode_solvers[index] for index in used]

        policy = self.port_mode_anchor_policies[mode_position]
        # This value may have been relaxed for a different mode in the
        # preceding reusable case.  Start from the normal source policy and
        # relax it only when this selected mode's resolved anchor policy
        # explicitly permits trimmed waveform coverage.
        self.spectrum_coverage_policy = "error"
        if "nonpropagating_trimmed" in policy or (
            self._automatic_anchor_policy()
            and ("guard_trimmed" in policy or policy == "auto_single_fallback")
        ):
            self.spectrum_coverage_policy = "allow"

        if len(frequencies) == 1 or policy == "auto_single_fallback":
            representative = 0
            self.frequency = frequencies[representative]
            self.modal_e = [field.copy() for field in self.anchor_modal_e[representative]]
            self.modal_h = [field.copy() for field in self.anchor_modal_h[representative]]
            self.mode_solver = self.mode_solvers[representative]
            self.complex_neff = self.anchor_complex_neff[representative]
            self.neff = float(np.real(self.complex_neff))
            self._prepare_single_frequency_injection(G)
            return

        self._prepare_broadband_time_traces(G, frequencies)
        representative = (
            len(frequencies) // 2
            if self.representative_frequency is None
            else min(
                range(len(frequencies)),
                key=lambda index: abs(frequencies[index] - self.representative_frequency),
            )
        )
        self.frequency = frequencies[representative]
        self.modal_e = [field.copy() for field in self.anchor_modal_e[representative]]
        self.modal_h = [field.copy() for field in self.anchor_modal_h[representative]]
        self.mode_solver = self.mode_solvers[representative]
        self.complex_neff = self.anchor_complex_neff[representative]
        self.neff = float(np.real(self.complex_neff))
        self._store_real_modal_fields()

    def _fallback_to_single_anchor(self, G, mismatch):
        frequency = float(self.fallback_frequency)
        tracking_state = self.tracking_diagnostics or {}
        requested_tracking_frequencies = tracking_state.get(
            "requested_frequencies", np.asarray(self.frequencies or (), dtype=float)
        )
        adaptive_frequencies = tracking_state.get("adaptive_frequencies", np.empty(0, dtype=float))
        if self.mpi_coordinator:
            logger.warning(
                f"{mismatch} Automatic anchors for eigenmode port {self.port_index} "
                f"will therefore use a single modal anchor at {frequency:g} Hz. The "
                "modal field and S-parameters may be inaccurate toward frequencies "
                "far from this anchor."
            )
        self.frequency = frequency
        self.frequencies = (frequency,)
        self.mode_solvers = None
        self.anchor_modal_e = None
        self.anchor_modal_h = None
        self.anchor_complex_neff = None
        self.anchor_operator_neff = None
        self.anchor_overlaps = None
        self._extract_frequency_dependent_materials(G)
        self._solve_eigenmode(G)
        if self.tracking == "auto":
            from gprMax.eigenmode_tracking import track_solver_bank

            track_solver_bank(self, (frequency,), (self.mode_solver,), self.mode_count)
            self.tracking_diagnostics["requested_frequencies"] = np.asarray(
                requested_tracking_frequencies, dtype=float
            )
            self.tracking_diagnostics["adaptive_frequencies"] = np.asarray(
                adaptive_frequencies, dtype=float
            )
            self.tracking_diagnostics["unresolved_intervals"] = (
                (mismatch.first_frequency, mismatch.second_frequency, mismatch.mode_index),
            )
            self._tracking_extra_solves = len(adaptive_frequencies)
        self._require_forward_power(
            self.mode_solver,
            self.mode_index,
            self.frequency,
            centre=True,
        )
        mode_indices = tuple(self.mode_indices)
        if self.mode_solver is None or not mode_indices:
            raise RuntimeError(
                "Eigenmode fallback requires a solved mode and monitored mode indices."
            )
        self._prepare_port_anchor_bank(
            (frequency,),
            (self.mode_solver,),
            mode_indices,
            forced_policies=("auto_single_fallback",) * len(mode_indices),
        )
        self.resolved_anchor_policy = "auto_single_fallback"
        self._prepare_single_frequency_injection(G)

    def _register_port_monitor(self, G):
        """Register the automatic modal monitor owned by this source."""
        from gprMax.eigenmode_ports import EigenmodePortMonitor

        mode_indices = tuple(self.mode_indices or range(1, self.mode_count + 1))
        if self.port_anchor_frequencies is None:
            self._prepare_port_anchor_bank(
                tuple(self.frequencies or (self.frequency,)),
                tuple(self.mode_solvers or (self.mode_solver,)),
                mode_indices,
            )

        monitor = EigenmodePortMonitor(
            owner=self,
            port_index=self.port_index,
            port_id=self.port_id,
            is_source=True,
            excitation_mode_index=self.mode_index,
            mode_indices=mode_indices,
            anchor_frequencies=self.port_anchor_frequencies,
            anchor_e=self.port_anchor_e,
            anchor_h=self.port_anchor_h,
            anchor_neff=self.port_anchor_neff,
            anchor_operator_neff=self.port_anchor_operator_neff,
            dft_start=self.dft_start,
            dft_stop=self.dft_stop,
            dft_points=self.dft_points,
            dft_frequencies=self.dft_frequencies,
            anchor_mode_valid=self.port_anchor_mode_valid,
            anchor_mode_reference_valid=self.port_anchor_mode_reference_valid,
            anchor_mode_propagating=self.port_anchor_mode_propagating,
            anchor_balanced_power=self.port_anchor_balanced_power,
            mode_anchor_policies=self.port_mode_anchor_policies,
        )
        monitor.prepare(G)
        self.port_monitor = monitor
        G.eigenmodeports.append(monitor)
        self._plot_eigenmode_fields()
        self._plot_eigenmode_excitation(G)

    def _store_real_modal_fields(self):
        """Store contiguous real modal arrays in the configured CPU precision."""
        dtype = config.sim_config.dtypes["float_or_double"]
        self.modal_e_real = [
            np.ascontiguousarray(np.real(field), dtype=dtype) for field in self.modal_e
        ]
        self.modal_h_real = [
            np.ascontiguousarray(np.real(field), dtype=dtype) for field in self.modal_h
        ]

    def _align_tangential_mode_for_real_injection(self):
        """Optimally phase-align injected fields and return their imaginary residual.

        Only components tangential to the source plane enter the TF/SF
        corrections. Normal modal components can be intrinsically in
        quadrature even when every injected component has a real profile, so
        they must not decide whether temporal quadrature is required.
        """
        impedance = float(config.sim_config.em_consts["z0"])
        total_energy = 0.0
        unconjugated_energy = 0.0j
        for axis in self.transverse_axes:
            electric = np.asarray(self.modal_e[axis], dtype=np.complex128)
            magnetic = impedance * np.asarray(self.modal_h[axis], dtype=np.complex128)
            total_energy += float(np.vdot(electric, electric).real)
            total_energy += float(np.vdot(magnetic, magnetic).real)
            unconjugated_energy += np.sum(electric * electric)
            unconjugated_energy += np.sum(magnetic * magnetic)

        if not np.isfinite(total_energy) or total_energy <= 1e-300:
            raise ValueError(
                "Cannot phase-align the eigenmode source because its tangential "
                "electric and magnetic fields have zero or invalid norm."
            )
        if not np.isfinite(unconjugated_energy):
            raise ValueError(
                "Cannot phase-align the eigenmode source because its tangential "
                "electric or magnetic fields contain non-finite values."
            )

        phase = -0.5 * np.angle(unconjugated_energy)
        if any(self.mode_index in group for group in self.degenerate):
            # The bank owns the channel phase, including coherent drives.
            phase = 0.0
        phase_factor = np.exp(1j * phase)
        self.modal_e = [field * phase_factor for field in self.modal_e]
        self.modal_h = [field * phase_factor for field in self.modal_h]

        # Computing the residual from the rotated fields avoids cancellation in
        # 1 - abs(sum(field**2)) / sum(abs(field)**2) for nearly real modes.
        imaginary_energy = 0.0
        for axis in self.transverse_axes:
            imaginary_electric = np.imag(self.modal_e[axis])
            imaginary_magnetic = impedance * np.imag(self.modal_h[axis])
            imaginary_energy += float(np.vdot(imaginary_electric, imaginary_electric).real)
            imaginary_energy += float(np.vdot(imaginary_magnetic, imaginary_magnetic).real)
        residual = float(np.sqrt(imaginary_energy / total_energy))
        self.complex_profile_phase = float(phase)
        self.complex_profile_residual = residual
        return residual

    def _prepare_single_frequency_injection(self, G):
        """Choose real-only or in-phase/quadrature single-mode injection."""
        residual = self._align_tangential_mode_for_real_injection()
        self._store_real_modal_fields()
        # Even real tangential profiles can have complex propagation. A time
        # shift alone cannot retain the half-cell attenuation or gain in H.
        omega = 2 * np.pi * self.frequency
        beta = omega * complex(self.complex_neff) / config.sim_config.em_consts["c"]
        half_cell_phase = 0.5 * beta * G.dl[self.normal_axis]
        stagger_tolerance = 64 * np.finfo(float).eps * max(1.0, abs(half_cell_phase))
        requires_complex_stagger = abs(half_cell_phase.imag) > stagger_tolerance
        reasons = []
        if residual > self.COMPLEX_PROFILE_TOLERANCE:
            reasons.append("complex modal profile")
        if self._drive_requires_quadrature():
            reasons.append("drive phase/delay")
        if requires_complex_stagger:
            reasons.append("complex longitudinal staggering")
        # A negative real beta is handled by the signed real-only time shift;
        # its sign is not itself a reason to require I/Q synthesis.
        self.single_frequency_iq_reasons = tuple(reasons)
        if not reasons:
            if self.mpi_coordinator:
                logger.info(
                    "Single-frequency eigenmode tangential complex-profile residual "
                    f"is {residual:.3e}; using real-only injection."
                )
            return

        self.uses_quadrature = True
        self.anchor_modal_e = [
            [np.array(field, dtype=np.complex128, copy=True) for field in self.modal_e]
        ]
        self.anchor_modal_h = [
            [np.array(field, dtype=np.complex128, copy=True) for field in self.modal_h]
        ]
        self.anchor_complex_neff = np.asarray([complex(self.complex_neff)], dtype=np.complex128)
        self.anchor_overlaps = np.empty(0, dtype=np.float64)
        self.mode_solvers = [self.mode_solver]
        if self.mpi_coordinator:
            logger.info(
                "Single-frequency eigenmode tangential complex-profile residual "
                f"is {residual:.3e}; using in-phase/quadrature injection "
                f"(reasons: {', '.join(self.single_frequency_iq_reasons)})."
            )
        self._prepare_broadband_time_traces(
            G,
            (self.frequency,),
            single_frequency_iq=True,
        )

    def _extract_frequency_dependent_materials(self, G):
        """Extract source-plane constitutive properties at the active frequency."""
        (
            self.complex_eps_r_uu,
            self.complex_eps_r_vv,
            self.complex_eps_r_ww,
        ) = self._extract_local_complex_property_tensors(G, electric=True)
        (
            self.complex_mu_r_uu,
            self.complex_mu_r_vv,
            self.complex_mu_r_ww,
        ) = self._extract_local_complex_property_tensors(G, electric=False)
        self.fdfd_surface_boundary = self._build_surface_impedance_fdfd_boundary(G)

    def _build_surface_impedance_fdfd_boundary(self, G):
        """Map compiled integral impedance rows onto the modal cross-section."""

        system = getattr(G, "impedance_surfaces", None)
        if system is None:
            self.surface_impedance_fdfd_edges = 0
            return None
        if hasattr(G, "global_size"):
            raise ValueError("surface-impedance FDFD modes do not yet support MPI grids")

        local_to_global = (*self.transverse_axes, self.normal_axis)
        global_to_local = {axis: local for local, axis in enumerate(local_to_global)}
        electric_retained = self._impedance_component_retained_masks(G, electric=True)
        magnetic_retained = self._impedance_component_retained_masks(G, electric=False)
        # Match the auxiliary Yee guide's PEC transverse termination. A
        # constrained row has no Ampere equation and needs no exterior H;
        # every unconstrained surface row still requires its entire stencil.
        window_pec = self._window_pec_electric_masks()
        pmc_edges = self.pmc_symmetry_edges(G)
        if pmc_edges:
            # The modal solver frees tangential E on a PMC symmetry edge, so a
            # surface row there keeps its equation. The compiled row already
            # holds the PMC image: only the physical quadrants are retained,
            # with half the dual area. A rim sample that is physically PEC
            # stays constrained in the solver and keeps no row.
            physical_pec = self._yee_pec_electric_component_masks(G, include_window=False)
            window_pec = tuple(
                released | (rim & pec)
                for rim, released, pec in zip(
                    window_pec, release_pmc_edges(window_pec, pmc_edges), physical_pec
                )
            )
        electric_shapes = tuple(mask.shape for mask in electric_retained)
        magnetic_shapes = tuple(mask.shape for mask in magnetic_retained)
        if not system.model_ids:
            raise RuntimeError("compiled impedance boundary has no surface models")
        responses = {}

        def response_for(model_index):
            model_index = int(model_index)
            if model_index not in responses:
                model_id = system.model_ids[model_index]
                model = G.surface_impedance_models[model_id]
                frequency = float(self.frequency)
                if frequency >= 0.5 / float(G.dt):
                    raise ValueError(
                        "surface-impedance eigenmode frequency must lie below temporal Nyquist"
                    )
                model.require_fit_frequency(
                    frequency,
                    purpose="surface-impedance eigenmode",
                )
                warped_frequency = np.tan(np.pi * frequency * G.dt) / (np.pi * G.dt)
                model.require_fit_frequency(
                    warped_frequency,
                    purpose="surface-impedance eigenmode",
                    frequency_kind="bilinear-warped",
                )
                discrete = model.discretise(G.dt)
                responses[model_index] = evaluate_surface_ade(
                    frequency_hz=frequency,
                    dt=G.dt,
                    F=discrete.F,
                    G=discrete.G,
                    L=discrete.L,
                    Z0=discrete.Z0,
                )
            return responses[model_index]

        rows = []
        clamped_rows = 0
        for edge_index, edge in enumerate(system.edge_info):
            component = int(edge[0])
            coordinate = np.asarray(edge[1:4], dtype=np.int32)
            if coordinate[self.normal_axis] != self._material_plane(G, self.plane_index, component):
                continue
            local_axis = global_to_local[component]
            local_index = self._surface_local_index(coordinate)
            if not self._index_in_shape(local_index, electric_shapes[local_axis]):
                continue
            if tuple(edge[:4]) in system.split_edges:
                raise ValueError(
                    "Keep impedance sheets and diagonal impedance contacts outside the modal window"
                )
            port_start = int(edge[6])
            port_stop = port_start + int(edge[7])
            if window_pec[local_axis][local_index]:
                # The host can have a physical end face on the rim of a
                # matched cut. Only a wall running along the guide can lose
                # its impedance to the modal window's PEC boundary.
                if self.port_index not in getattr(G, "_matched_apertures", ()) or np.any(
                    system.port_normal[port_start:port_stop, 0] != self.normal_axis
                ):
                    clamped_rows += 1
                continue

            if port_stop <= port_start:
                raise RuntimeError("compiled surface Ampere row has no current port")
            port_indices = tuple(range(port_start, port_stop))
            if any(int(system.port_normal[index, 0]) == self.normal_axis for index in port_indices):
                raise ValueError(
                    "surface-impedance eigenmodes require the volume boundary to be "
                    "propagation-invariant through the modal plane"
                )
            lengths = -np.asarray(system.port_g[port_start:port_stop], dtype=np.float64)
            port_responses = tuple(
                response_for(system.port_info[index, 0]) for index in port_indices
            )
            admittances = np.asarray(
                [response.admittance for response in port_responses],
                dtype=np.complex128,
            )

            transverse_dual_axes = [axis for axis in range(3) if axis != component]
            full_dual_area = float(np.prod(G.dl[transverse_dual_axes]))
            retained_dual_area = float(system.edge_fraction[edge_index]) * full_dual_area
            a_plus, a_minus = system.edge_params[edge_index]
            electric_mass = 0.5 * (float(a_plus) + float(a_minus)) * G.dt
            conductive_mass = float(a_plus) - float(a_minus)
            relative_permittivity = boundary_edge_relative_permittivity(
                response=port_responses[0],
                epsilon0=config.sim_config.em_consts["e0"],
                retained_dual_area=retained_dual_area,
                electric_mass=electric_mass,
                conductive_mass=conductive_mass,
                port_lengths=lengths,
                port_admittances=admittances,
                normalization_angular_frequency=port_responses[0].discrete_angular_frequency,
            )
            relative_permittivity += system.polarization_admittance(
                edge_index,
                port_responses[0].theta,
            ) / (
                1j
                * port_responses[0].discrete_angular_frequency
                * config.sim_config.em_consts["e0"]
                * retained_dual_area
            )
            magnetic_terms = self._surface_boundary_magnetic_terms(
                G,
                system,
                edge,
                local_axis,
                retained_dual_area,
                global_to_local,
                magnetic_shapes,
            )
            rows.append(
                BoundaryAmpereRow(
                    electric_axis=local_axis,
                    electric_index=local_index,
                    retained_dual_area=retained_dual_area,
                    relative_permittivity=relative_permittivity,
                    magnetic_terms=magnetic_terms,
                )
            )

        self.surface_impedance_fdfd_edges = len(rows)
        if clamped_rows and clamped_rows != self._reported_surface_pec_rows:
            logger.warning(
                "Eigenmode port %s uses a PEC window boundary, replacing %s "
                "SIBC electric rows on its rim. Extend the window into opaque "
                "padding to retain the impedance and loss of a wall on that rim. "
                "A matched port uses the same PEC boundary in its auxiliary guide.",
                self.port_index,
                clamped_rows,
            )
            self._reported_surface_pec_rows = clamped_rows
        return FDFDSurfaceBoundary.create(
            electric_retained=electric_retained,
            magnetic_retained=magnetic_retained,
            rows=rows,
        )

    def _surface_boundary_magnetic_terms(
        self,
        G,
        system,
        edge,
        electric_axis,
        retained_dual_area,
        global_to_local,
        magnetic_shapes,
    ):
        """Return clipped transverse-curl terms and validate beta invariance."""

        derivative_terms = []
        longitudinal_weights = {}
        handedness = self._modal_basis_handedness()
        h_start = int(edge[4])
        h_stop = h_start + int(edge[5])
        for h_index in range(h_start, h_stop):
            h_record = system.h_info[h_index]
            global_axis = int(h_record[0])
            local_axis = global_to_local[global_axis]
            coordinate = np.asarray(h_record[1:4], dtype=np.int32)
            weight = handedness * float(system.h_weight[h_index])
            if electric_axis < 2 and local_axis != 2:
                expected_axis = 1 - electric_axis
                if local_axis != expected_axis:
                    raise ValueError("surface boundary has an invalid longitudinal curl term")
                normal_index = int(coordinate[self.normal_axis])
                longitudinal_weights[normal_index] = (
                    longitudinal_weights.get(normal_index, 0.0) + weight
                )
                continue
            if electric_axis == 2 and local_axis == 2:
                raise ValueError("longitudinal surface E row cannot reference longitudinal H")
            local_index = self._surface_local_index(coordinate)
            if not self._index_in_shape(local_index, magnetic_shapes[local_axis]):
                raise ValueError(
                    "surface-impedance modal window does not contain a required magnetic DOF"
                )
            derivative_terms.append(BoundaryMagneticTerm(local_axis, local_index, weight))

        if electric_axis < 2:
            expected_weight = retained_dual_area / float(G.dl[self.normal_axis])
            values = np.asarray(tuple(longitudinal_weights.values()), dtype=np.float64)
            relative_tolerance = max(1e-10, 16 * np.finfo(system.h_weight.dtype).eps)
            tolerance = relative_tolerance * max(expected_weight, 1e-300)
            if (
                len(longitudinal_weights) != 2
                or abs(float(np.sum(values))) > tolerance
                or not np.allclose(
                    np.abs(values), expected_weight, rtol=relative_tolerance, atol=tolerance
                )
            ):
                raise ValueError(
                    "surface-impedance eigenmodes require a propagation-invariant "
                    "boundary through both cells adjacent to the modal plane"
                )
        if not derivative_terms:
            raise ValueError("surface boundary row has no transverse magnetic circulation")
        return tuple(derivative_terms)

    def _surface_local_index(self, coordinate):
        return (
            int(coordinate[self.transverse_axes[0]] - self.transverse_start[0]),
            int(coordinate[self.transverse_axes[1]] - self.transverse_start[1]),
        )

    @staticmethod
    def _index_in_shape(index, shape):
        return 0 <= index[0] < shape[0] and 0 <= index[1] < shape[1]

    def _automatic_anchor_policy(self):
        """Return whether this port was configured for automatic anchors."""

        return self.requested_anchor_policy == "auto" or self.anchor_policy in {
            "auto",
            "coordinated_auto",
        }

    @staticmethod
    def _solver_mode_power_valid(solver, mode_index):
        """Return the solver's scale-independent forward-power decision.

        Solvers supplied by older downstream integrations do not expose the
        new diagnostic arrays, so retain their historical behaviour rather
        than failing on a missing optional attribute.
        """

        values = getattr(solver, "power_valid", None)
        if values is None:
            return True
        position = int(mode_index) - 1
        return bool(np.asarray(values, dtype=bool)[position])

    @staticmethod
    def _solver_mode_power_diagnostics(solver, mode_index):
        position = int(mode_index) - 1

        def value(name, default):
            values = getattr(solver, name, None)
            if values is None:
                return default
            return np.asarray(values)[position]

        neff = value("complex_neff", complex(np.nan, np.nan))
        raw_power = value("raw_powers", complex(np.nan, np.nan))
        metric = value("forward_power_metrics", float("nan"))
        return complex(neff), complex(raw_power), float(metric)

    def _require_forward_power(self, solver, mode_index, frequency, *, centre=False):
        if self._solver_mode_power_valid(solver, mode_index):
            return
        neff, raw_power, metric = self._solver_mode_power_diagnostics(
            solver,
            mode_index,
        )
        anchor = "centre-frequency anchor" if centre else "anchor"
        raise ValueError(
            f"Eigenmode port {self.port_index} mode {mode_index} {anchor} at "
            f"{float(frequency):g} Hz is non-propagating: neff={neff!s}, "
            f"raw complex power={raw_power!s}, and signed forward-power "
            f"metric={metric:g}."
        )

    def _centre_anchor_index(self, frequencies):
        frequency = (
            float(self.fallback_frequency)
            if self.fallback_frequency is not None
            else 0.5 * (float(self.dft_start) + float(self.dft_stop))
        )
        frequencies = np.asarray(frequencies, dtype=np.float64)
        tolerance = 1e-12 * max(abs(frequency), 1.0)
        matches = np.flatnonzero(np.abs(frequencies - frequency) <= tolerance)
        if matches.size != 1:
            raise ValueError(
                f"Automatic eigenmode port {self.port_index} requires its "
                f"centre-frequency anchor at {frequency:g} Hz among the solved "
                "candidate anchors."
            )
        return int(matches[0])

    @staticmethod
    def _anchor_policy_name(*, automatic, guard_trimmed, nonpropagating_trimmed, fallback):
        if fallback:
            return "auto_single_fallback"
        policy = "auto_broadband" if automatic else "explicit"
        if guard_trimmed:
            policy += "_guard_trimmed"
        if nonpropagating_trimmed:
            policy += "_nonpropagating_trimmed"
        return policy

    def _prepare_port_anchor_bank(
        self,
        frequencies,
        solvers,
        mode_indices,
        *,
        forced_policies=None,
    ):
        """Build one rectangular field bank and resolve anchors per mode."""

        frequencies = tuple(float(value) for value in frequencies)
        solvers = tuple(solvers)
        requested_mode_indices = tuple(int(value) for value in mode_indices)
        mode_indices = (
            tuple(range(1, self._auto_tracking_mode_count + 1))
            if self.tracking == "auto"
            else requested_mode_indices
        )
        anchor_e = []
        anchor_h = []
        anchor_neff = []
        propagating = np.empty((len(frequencies), len(mode_indices)), dtype=bool)
        balanced_power = np.empty((len(frequencies), len(mode_indices)), dtype=np.float64)
        for frequency_position, solver in enumerate(solvers):
            frequency_e = []
            frequency_h = []
            frequency_neff = []
            for mode_position, mode_index in enumerate(mode_indices):
                electric, magnetic, neff = self._fields_from_solver_mode(
                    solver,
                    mode_index,
                )
                frequency_e.append(
                    [np.array(field, dtype=np.complex128, copy=True) for field in electric]
                )
                frequency_h.append(
                    [np.array(field, dtype=np.complex128, copy=True) for field in magnetic]
                )
                frequency_neff.append(complex(neff))
                propagating[frequency_position, mode_position] = self._solver_mode_power_valid(
                    solver, mode_index
                )
                balanced_power_method = getattr(
                    solver,
                    "_calculate_mode_balanced_power",
                    None,
                )
                if callable(balanced_power_method):
                    balanced_power[frequency_position, mode_position] = float(
                        balanced_power_method(mode_index - 1)
                    )
                else:
                    # Compatibility fallback for older/downstream solvers.
                    # This omits the common spatial measure, which cancels
                    # when every candidate profile uses the same grid.
                    em_consts = getattr(
                        config.sim_config,
                        "em_consts",
                        config.SimulationConfig.em_consts,
                    )
                    impedance = float(em_consts["z0"])
                    norm = 0.0
                    reference_axes = (
                        self.transverse_axes
                        if self.transverse_axes is not None
                        else range(len(electric))
                    )
                    for axis in reference_axes:
                        field = electric[axis]
                        norm += float(np.vdot(field, field).real)
                    for axis in reference_axes:
                        field = magnetic[axis]
                        scaled = impedance * field
                        norm += float(np.vdot(scaled, scaled).real)
                    balanced_power[frequency_position, mode_position] = norm
            anchor_e.append(frequency_e)
            anchor_h.append(frequency_h)
            anchor_neff.append(frequency_neff)

        if self.degenerate:
            from gprMax.eigenmode_tracking import align_groups
            from gprMax.eigenmode_tracking import balanced_power as group_balanced_power

            align_groups(
                self,
                self._tracking_grid,
                frequencies,
                solvers,
                mode_indices,
                anchor_e,
                anchor_h,
                propagating,
            )
            for position in self._degenerate_masks:
                for k in range(len(frequencies)):
                    balanced_power[k, position] = group_balanced_power(
                        self, self._tracking_grid, anchor_e[k][position], anchor_h[k][position]
                    )

        valid, reference_valid, policies, overlaps = self._resolve_mode_anchor_masks(
            frequencies,
            solvers,
            mode_indices,
            anchor_e,
            anchor_h,
            propagating,
        )
        if self.tracking == "auto":
            numerical_valid = np.asarray(self._auto_numerical_valid, dtype=bool)
            if numerical_valid.shape[1] < len(mode_indices):
                raise RuntimeError("Automatic mode-tracking validity data are incomplete.")
            invalid = ~numerical_valid[:, : len(mode_indices)]
            valid[invalid] = False
            reference_valid[invalid] = False
            propagating[invalid] = False
            requested_positions = [mode_indices.index(mode) for mode in requested_mode_indices]
            anchor_e = [[row[position] for position in requested_positions] for row in anchor_e]
            anchor_h = [[row[position] for position in requested_positions] for row in anchor_h]
            anchor_neff = np.asarray(anchor_neff, dtype=np.complex128)[:, requested_positions]
            propagating = propagating[:, requested_positions]
            balanced_power = balanced_power[:, requested_positions]
            valid = valid[:, requested_positions]
            reference_valid = reference_valid[:, requested_positions]
            overlaps = overlaps[:, requested_positions]
            policies = tuple(policies[position] for position in requested_positions)
            mode_indices = requested_mode_indices
        if forced_policies is not None:
            policies = tuple(str(value) for value in forced_policies)

        self.port_anchor_frequencies = frequencies
        self.port_anchor_e = anchor_e
        self.port_anchor_h = anchor_h
        self.port_anchor_neff = np.asarray(anchor_neff, dtype=np.complex128)
        # A downstream solver without operator metadata retains the complete
        # legacy interpolation path; physical indices cannot identify which
        # temporal/spatial convention that solver used.
        self.port_anchor_operator_neff = (
            np.asarray(
                [
                    [solver.operator_neff[mode_index - 1] for mode_index in requested_mode_indices]
                    for solver in solvers
                ],
                dtype=np.complex128,
            )
            if all(getattr(solver, "operator_neff", None) is not None for solver in solvers)
            else None
        )
        self.port_anchor_mode_valid = valid
        self.port_anchor_mode_reference_valid = reference_valid
        self.port_anchor_mode_propagating = propagating
        self.port_anchor_balanced_power = balanced_power
        self.port_mode_anchor_policies = policies
        self.port_mode_solvers = solvers
        self.anchor_overlaps = overlaps

        if len(set(policies)) == 1:
            self.resolved_anchor_policy = policies[0]
        elif self.mode_index in mode_indices and not isinstance(self, EigenmodeReceiver):
            self.resolved_anchor_policy = policies[mode_indices.index(self.mode_index)]
        else:
            self.resolved_anchor_policy = (
                "auto_mixed_mode_policies"
                if self._automatic_anchor_policy()
                else "explicit_mixed_mode_policies"
            )
        return valid, policies

    def _resolve_mode_anchor_masks(
        self,
        frequencies,
        solvers,
        mode_indices,
        anchor_e,
        anchor_h,
        propagating,
    ):
        """Track raw modes first, then retain only forward-power anchors."""

        automatic = self._automatic_anchor_policy()
        anchor_count = len(frequencies)
        valid = np.zeros_like(propagating, dtype=bool)
        reference_valid = np.zeros_like(propagating, dtype=bool)
        overlaps = np.full(
            (max(anchor_count - 1, 0), len(mode_indices)),
            np.nan,
            dtype=np.float64,
        )
        policies = []
        band_low = float(self.dft_start) if self.dft_start is not None else -np.inf
        band_high = float(self.dft_stop) if self.dft_stop is not None else np.inf

        for mode_position, mode_index in enumerate(mode_indices):
            retained = list(range(anchor_count))
            if mode_position in self._degenerate_masks:
                active = self._degenerate_masks[mode_position]
                valid[:, mode_position] = active
                reference_valid[:, mode_position] = active
                overlaps[:, mode_position] = self._degenerate_overlaps[mode_position]
                policies.append(
                    self._anchor_policy_name(
                        automatic=automatic,
                        guard_trimmed=self._degenerate_guard_trimmed[mode_position],
                        nonpropagating_trimmed=not np.all(propagating[:, mode_position]),
                        fallback=False,
                    )
                )
                continue
            guard_trimmed = False
            fallback = False
            while len(retained) > 1:
                mismatch = None
                for pair_position in range(1, len(retained)):
                    first = retained[pair_position - 1]
                    second = retained[pair_position]
                    overlap = self._modal_overlap(
                        anchor_e[first][mode_position],
                        anchor_h[first][mode_position],
                        anchor_e[second][mode_position],
                        anchor_h[second][mode_position],
                    )
                    magnitude = float(abs(overlap))
                    try:
                        self._check_anchor_overlap(
                            magnitude,
                            frequencies[first],
                            frequencies[second],
                            mode_index,
                            f"Eigenmode port {self.port_index}",
                            coordinator=self.mpi_coordinator,
                        )
                    except EigenmodeAnchorMismatchError as exc:
                        mismatch = exc
                        break
                if mismatch is None:
                    break
                if not automatic:
                    raise mismatch

                guard = _trim_failed_guard_anchors(
                    tuple(frequencies[index] for index in retained),
                    mismatch,
                    band_low,
                    band_high,
                )
                if guard is not None:
                    side, endpoint, trimmed_frequencies = guard
                    tolerance = 1e-12 * max(
                        max((abs(value) for value in frequencies), default=1.0),
                        1.0,
                    )
                    trimmed = [
                        index
                        for index in retained
                        if any(
                            abs(frequencies[index] - value) <= tolerance
                            for value in trimmed_frequencies
                        )
                    ]
                    if trimmed != retained:
                        detail = mismatch.detail.rstrip(" .")
                        if self.mpi_coordinator:
                            logger.warning(
                                f"{detail}, within the {side} spectral guard outside "
                                f"the requested {band_low:g} to {band_high:g} Hz "
                                f"band. Automatic eigenmode port {self.port_index} "
                                f"mode {mode_index} will retain broadband tracking "
                                f"from {endpoint:g} Hz and use that endpoint modal "
                                "profile across the trimmed significant-spectrum tail."
                            )
                        retained = trimmed
                        guard_trimmed = True
                        continue

                centre = self._centre_anchor_index(frequencies)
                self._require_forward_power(
                    solvers[centre],
                    mode_index,
                    frequencies[centre],
                    centre=True,
                )
                detail = mismatch.detail.rstrip(" .")
                if self.mpi_coordinator:
                    logger.warning(
                        f"{detail}. Automatic eigenmode port {self.port_index} mode "
                        f"{mode_index} will therefore use only the centre-frequency "
                        f"anchor at {frequencies[centre]:g} Hz. Its modal "
                        "decomposition and S-parameters may be inaccurate toward "
                        "frequencies far from this anchor."
                    )
                retained = [centre]
                fallback = True
                break

            # Phase is transported through every successfully tracked raw mode,
            # including an evanescent anchor, before physical filtering.
            for pair_position in range(1, len(retained)):
                first = retained[pair_position - 1]
                second = retained[pair_position]
                overlap = self._modal_overlap(
                    anchor_e[first][mode_position],
                    anchor_h[first][mode_position],
                    anchor_e[second][mode_position],
                    anchor_h[second][mode_position],
                )
                magnitude = float(abs(overlap))
                if second == first + 1 and first < overlaps.shape[0]:
                    overlaps[first, mode_position] = magnitude
                if np.isfinite(magnitude) and magnitude > 1e-300:
                    factor = np.exp(-1j * np.angle(overlap))
                    anchor_e[second][mode_position] = [
                        field * factor for field in anchor_e[second][mode_position]
                    ]
                    anchor_h[second][mode_position] = [
                        field * factor for field in anchor_h[second][mode_position]
                    ]

            usable = [index for index in retained if propagating[index, mode_position]]
            rejected = [index for index in retained if not propagating[index, mode_position]]
            nonpropagating_trimmed = bool(rejected)
            if rejected:
                details = []
                for index in rejected:
                    neff, raw_power, metric = self._solver_mode_power_diagnostics(
                        solvers[index],
                        mode_index,
                    )
                    details.append(
                        f"{frequencies[index]:g} Hz (neff={neff!s}, "
                        f"raw power={raw_power!s}, metric={metric:g})"
                    )
                if self.mpi_coordinator:
                    logger.warning(
                        f"Eigenmode port {self.port_index} mode {mode_index} has "
                        "non-propagating anchor(s) that carry no forward real power: "
                        + "; ".join(details)
                        + ". They will be excluded from source synthesis and one-watt "
                        "power interpolation, but successfully tracked profiles will be "
                        "retained as monitor-only generalized references. The corresponding "
                        "bins will remain invalid as physical power waves."
                    )

            if not usable:
                if automatic:
                    centre = self._centre_anchor_index(frequencies)
                    self._require_forward_power(
                        solvers[centre],
                        mode_index,
                        frequencies[centre],
                        centre=True,
                    )
                raise ValueError(
                    f"Eigenmode port {self.port_index} mode {mode_index} has no "
                    "propagating anchor with forward real power."
                )

            if len(usable) > 1 and np.any(np.diff(usable) > 1):
                if not automatic:
                    raise ValueError(
                        f"Eigenmode port {self.port_index} mode {mode_index} has "
                        "disconnected propagating anchor ranges. Use separate "
                        "bands or a single explicit anchor; interpolation across "
                        "a non-propagating gap is not valid."
                    )
                centre = self._centre_anchor_index(frequencies)
                self._require_forward_power(
                    solvers[centre],
                    mode_index,
                    frequencies[centre],
                    centre=True,
                )
                if self.mpi_coordinator:
                    logger.warning(
                        f"Eigenmode port {self.port_index} mode {mode_index} has "
                        "disconnected propagating anchor ranges. It will use only "
                        f"the centre-frequency anchor at {frequencies[centre]:g} Hz "
                        "instead of interpolating across a non-propagating gap."
                    )
                usable = [centre]
                fallback = True

            valid[usable, mode_position] = True
            # The modal monitor may use every successfully tracked raw mode,
            # including finite-normalized evanescent modes. Source synthesis
            # remains restricted to ``valid`` (forward-power) anchors. A
            # centre-only fallback must also collapse this reference bank so
            # a mode rejected by the tracking guard cannot leak back into the
            # monitor interpolation.
            reference_indices = usable if fallback else retained
            reference_valid[reference_indices, mode_position] = True
            policies.append(
                self._anchor_policy_name(
                    automatic=automatic,
                    guard_trimmed=guard_trimmed,
                    nonpropagating_trimmed=nonpropagating_trimmed,
                    fallback=fallback,
                )
            )

        return valid, reference_valid, tuple(policies), overlaps

    def _midpoint_discrepancies(self, G, frequencies):
        """Evaluate the staggered equations on each interpolated power basis."""
        roots = self.port_anchor_operator_neff
        errors = np.full(max(0, len(frequencies) - 1), np.nan)
        if roots is None or not errors.size:
            return errors
        valid = self.port_anchor_mode_valid
        axes = (*self.transverse_axes, self.normal_axis)
        saved_frequency = self.frequency
        material_names = (
            "complex_eps_r_uu",
            "complex_eps_r_vv",
            "complex_eps_r_ww",
            "complex_mu_r_uu",
            "complex_mu_r_vv",
            "complex_mu_r_ww",
            "fdfd_surface_boundary",
            "surface_impedance_fdfd_edges",
        )
        saved_materials = {
            name: getattr(self, name) for name in material_names if hasattr(self, name)
        }
        try:
            for k, (left, right) in enumerate(zip(frequencies, frequencies[1:])):
                modes = np.flatnonzero(valid[k] & valid[k + 1])
                if not len(modes):
                    continue
                self.frequency = (left + right) / 2
                self._extract_frequency_dependent_materials(G)

                def stack(bank, axis):
                    return np.stack(
                        [(bank[k][mode][axis] + bank[k + 1][mode][axis]) / 2 for mode in modes],
                        axis=-1,
                    )

                if self.invariant_axis is None:
                    handedness = self._modal_basis_handedness()
                    fields = tuple(stack(self.port_anchor_e, axis) for axis in axes) + tuple(
                        handedness * stack(self.port_anchor_h, axis) for axis in axes
                    )
                    solver = self._create_3d_mode_solver(G)
                else:
                    handedness = self._one_dimensional_mapping_handedness()
                    t, a, z = self.physical_transverse_axis, self.invariant_axis, self.normal_axis
                    e, h = self.port_anchor_e, self.port_anchor_h
                    if self.domain_polarization == "TM":
                        fields = (stack(e, a), handedness * stack(h, t), handedness * stack(h, z))
                    else:
                        fields = (handedness * stack(h, a), stack(e, t), stack(e, z))
                    fields = tuple(self._sample_1d_component(field) for field in fields)
                    solver = self._create_2d_mode_solver(G)
                neff = (roots[k, modes] + roots[k + 1, modes]) / 2
                residuals = solver.trial_field_residuals(fields, neff)
                errors[k] = np.max(residuals) if np.all(np.isfinite(residuals)) else np.inf
        finally:
            self.frequency = saved_frequency
            for name, value in saved_materials.items():
                setattr(self, name, value)
        return errors

    def _midpoint_tolerances(self, frequencies):
        """Keep the tighter residual target wherever an interval covers the DFT band."""
        from gprMax.eigenmode_config import midpoint_limits

        return midpoint_limits(
            frequencies, self.tracking_config.midpoint_tolerance, self.dft_start, self.dft_stop
        )

    def _cutoff_intervals(self, frequencies):
        """Bisect a tracked propagation change only while it brackets a measured bin."""
        reference = self.port_anchor_mode_reference_valid
        if reference is None or self.dft_frequencies is None or not self._automatic_anchor_policy():
            return np.empty(0, dtype=int)
        # A Maxwell residual needs two power-normalized endpoints. Across
        # cutoff only the raw reference fields exist on both sides. Never
        # infer a cutoff from an invalid or discarded branch.
        propagating = self.port_anchor_mode_propagating
        crossing = reference[:-1] & reference[1:] & (propagating[:-1] != propagating[1:])
        bins = np.asarray(self.dft_frequencies)
        return np.asarray(
            [
                i
                for i in np.flatnonzero(crossing.any(axis=1))
                if np.any((frequencies[i] < bins) & (bins < frequencies[i + 1]))
            ],
            dtype=int,
        )

    def _solve_and_prepare_anchor_bank(self, G, requested, mode_indices):
        """Build and validate the aligned bank with one refinement budget."""
        frequencies = list(requested)
        solvers = []

        def solve_anchor(frequency):
            self.frequency = frequency
            self._extract_frequency_dependent_materials(G)
            self._solve_eigenmode(G)
            return self.mode_solver

        for frequency in frequencies:
            solvers.append(solve_anchor(frequency))

        if self.tracking != "auto":
            self._prepare_port_anchor_bank(tuple(frequencies), solvers, mode_indices)
            return tuple(frequencies), solvers

        from gprMax.eigenmode_tracking import track_solver_bank

        adaptive = []
        config = self.tracking_config
        declared_groups, declared_polarizations = self.degenerate, self.mode_polarizations
        for depth in range(config.max_depth + 1):
            self.degenerate, self.mode_polarizations = declared_groups, declared_polarizations
            tracked = [copy(solver) for solver in solvers]
            try:
                track_solver_bank(self, frequencies, tracked, self.mode_count)
            except EigenmodeAnchorMismatchError as exc:
                failure = exc
                intervals = [(exc.first_frequency, exc.second_frequency)]
            else:
                failure = None
                self._prepare_port_anchor_bank(tuple(frequencies), tracked, mode_indices)
                errors = self._midpoint_discrepancies(G, frequencies)
                self.tracking_diagnostics["midpoint_residuals"] = errors
                limits = self._midpoint_tolerances(frequencies)
                self.tracking_diagnostics["midpoint_tolerances"] = limits
                failed = np.flatnonzero(errors > limits)
                if not config.midpoint_refinement:
                    break
                refine = np.union1d(failed, self._cutoff_intervals(frequencies))
                if not refine.size:
                    break
                intervals = [(frequencies[i], frequencies[i + 1]) for i in refine]
            if depth == config.max_depth or len(adaptive) + len(intervals) > config.max_solves:
                break
            midpoints = []
            for low, high in intervals:
                if low is None or high is None:
                    break
                midpoint = (low + high) / 2
                if (high - low) / max(abs(midpoint), 1.0) <= config.min_relative_step:
                    break
                midpoints.append(midpoint)
            if len(midpoints) != len(intervals):
                break
            for midpoint in midpoints:
                index = bisect_left(frequencies, midpoint)
                frequencies.insert(index, midpoint)
                solvers.insert(index, solve_anchor(midpoint))
                adaptive.append(midpoint)

        if failure is None and failed.size:
            # A finite interpolation error can persist near cutoff even when
            # every mode has been identified. Replacing the entire bank with a
            # centre-frequency profile can lose modes that propagate only at
            # the upper end of the band.
            worst = failed[np.argmax(errors[failed] / limits[failed])]
            low, high = frequencies[worst : worst + 2]
            detail = (
                f"midpoint Maxwell residual {errors[worst]:.4g} at {(low + high) / 2:g} Hz "
                f"exceeds {limits[worst]:g}"
            )
            if config.midpoint_refinement and (
                not np.isfinite(errors[worst]) or not self._automatic_anchor_policy()
            ):
                failure = EigenmodeAnchorMismatchError(
                    f"Eigenmode interpolation for port {self.port_index} is unresolved between "
                    f"{low:g} and {high:g} Hz. The {detail}.",
                    first_frequency=low,
                    second_frequency=high,
                    mode_index=mode_indices,
                    context=f"Eigenmode port {self.port_index} interpolation",
                )
            elif self.mpi_coordinator:
                advice = (
                    "Refinement limit reached. Inspect the flagged intervals or add anchors."
                    if config.midpoint_refinement
                    else "Set midpoint_refinement=true to refine flagged intervals."
                )
                logger.warning(
                    f"Eigenmode port {self.port_index}: {detail}. Keeping the tracked anchors "
                    f"with {failed.size} interval(s) above tolerance. {advice}"
                )

        if failure is not None:
            self.degenerate, self.mode_polarizations = declared_groups, declared_polarizations
            self.tracking_diagnostics = {}
        self.tracking_diagnostics["requested_frequencies"] = np.asarray(requested, dtype=float)
        self.tracking_diagnostics["adaptive_frequencies"] = np.asarray(adaptive, dtype=float)
        self._tracking_extra_solves = len(adaptive)
        if failure is not None:
            raise failure
        return tuple(frequencies), tracked

    def _solve_broadband_eigenmode(self, G, frequencies):
        """Solve candidate anchors, resolve each mode, and synthesize the source."""
        mode_indices = tuple(self.mode_indices or range(1, self.mode_count + 1))
        frequencies, solvers = self._solve_and_prepare_anchor_bank(G, frequencies, mode_indices)
        valid, policies = self.port_anchor_mode_valid, self.port_mode_anchor_policies
        excitation_position = mode_indices.index(self.mode_index)
        used = np.flatnonzero(valid[:, excitation_position])
        excitation_frequencies = tuple(float(frequencies[index]) for index in used)
        self.frequencies = excitation_frequencies
        self.anchor_modal_e = [self.port_anchor_e[index][excitation_position] for index in used]
        self.anchor_modal_h = [self.port_anchor_h[index][excitation_position] for index in used]
        self.anchor_complex_neff = np.asarray(
            [self.port_anchor_neff[index, excitation_position] for index in used],
            dtype=np.complex128,
        )
        self.anchor_operator_neff = (
            None
            if self.port_anchor_operator_neff is None
            else self.port_anchor_operator_neff[used, excitation_position].copy()
        )
        self.mode_solvers = [solvers[index] for index in used]
        excitation_policy = policies[excitation_position]
        if "nonpropagating_trimmed" in excitation_policy or (
            self._automatic_anchor_policy()
            and (
                "guard_trimmed" in excitation_policy or excitation_policy == "auto_single_fallback"
            )
        ):
            # The physical filtering warning supersedes the generic spectrum
            # coverage error; endpoint extrapolation keeps the time trace finite.
            self.spectrum_coverage_policy = "allow"

        if excitation_policy == "auto_single_fallback":
            self.frequency = excitation_frequencies[0]
            self.modal_e = self.anchor_modal_e[0]
            self.modal_h = self.anchor_modal_h[0]
            self.mode_solver = self.mode_solvers[0]
            self.complex_neff = self.anchor_complex_neff[0]
            self.neff = float(np.real(self.complex_neff))
            self._prepare_single_frequency_injection(G)
            return
        else:
            self._prepare_broadband_time_traces(G, excitation_frequencies)

        # Keep representative modal data available to diagnostics and callers.
        representative = (
            len(excitation_frequencies) // 2
            if self.representative_frequency is None
            else min(
                range(len(excitation_frequencies)),
                key=lambda index: abs(
                    excitation_frequencies[index] - self.representative_frequency
                ),
            )
        )
        self.frequency = excitation_frequencies[representative]
        self.modal_e = self.anchor_modal_e[representative]
        self.modal_h = self.anchor_modal_h[representative]
        self.mode_solver = self.mode_solvers[representative]
        self.complex_neff = self.anchor_complex_neff[representative]
        self.neff = float(np.real(self.complex_neff))
        dtype = config.sim_config.dtypes["float_or_double"]
        self.modal_e_real = [
            np.ascontiguousarray(np.real(field), dtype=dtype) for field in self.modal_e
        ]
        self.modal_h_real = [
            np.ascontiguousarray(np.real(field), dtype=dtype) for field in self.modal_h
        ]

    def _validate_solver_mode_tracking(self, solvers, frequencies):
        mode_indices = tuple(self.mode_indices or (self.mode_index,))
        for mode_index in mode_indices:
            previous_e = None
            previous_h = None
            for frequency_index, solver in enumerate(solvers):
                electric, magnetic, _ = self._fields_from_solver_mode(solver, mode_index)
                if previous_e is not None:
                    overlap = self._modal_overlap(previous_e, previous_h, electric, magnetic)
                    self._check_anchor_overlap(
                        float(abs(overlap)),
                        frequencies[frequency_index - 1],
                        frequencies[frequency_index],
                        mode_index,
                        f"Eigenmode port {self.port_index}",
                        coordinator=self.mpi_coordinator,
                    )
                previous_e = electric
                previous_h = magnetic

    def _solve_eigenmode(self, G):
        if self.invariant_axis is not None:
            return self._solve_eigenmode_2d(G)
        return self._solve_eigenmode_3d(G)

    def _create_3d_mode_solver(self, G):
        """Construct the local 2D port operator at the active frequency."""
        pec_u_mask, pec_v_mask, pec_w_mask = self._yee_pec_electric_component_masks(
            G, include_window=False
        )
        pmc_u_mask, pmc_v_mask, pmc_w_mask = self._yee_pmc_magnetic_component_masks(G)
        solver = FDFD_2D_mode_solver(
            frequency=self.frequency,
            du=G.dl[self.transverse_axes[0]],
            dv=G.dl[self.transverse_axes[1]],
            mode_index=(self.mode_count or self.mode_index) - 1,
            eps_r_uu=self.complex_eps_r_uu,
            eps_r_vv=self.complex_eps_r_vv,
            eps_r_ww=self.complex_eps_r_ww,
            mu_r_uu=self.complex_mu_r_uu,
            mu_r_vv=self.complex_mu_r_vv,
            mu_r_ww=self.complex_mu_r_ww,
            artificial_pec_masks=self._window_pec_electric_masks(),
            pec_u_mask=pec_u_mask,
            pec_v_mask=pec_v_mask,
            pec_w_mask=pec_w_mask,
            pmc_u_mask=pmc_u_mask,
            pmc_v_mask=pmc_v_mask,
            pmc_w_mask=pmc_w_mask,
            surface_boundary=self.fdfd_surface_boundary,
            fdtd_dt=G.dt,
            propagation_spacing=G.dl[self.normal_axis],
            pmc_edges=self.pmc_symmetry_edges(G),
            mode_solver=self.aperture_solver,
        )
        solver.symmetry_origin = tuple(
            start * G.dl[axis] for start, axis in zip(self.transverse_start, self.transverse_axes)
        )
        solver.retain_tracking_operator = bool(self.degenerate or self.tracking == "auto")
        solver.calculate_diagnostics = self.tracking == "auto"
        if self.tracking == "auto":
            available = np.count_nonzero(solver.free_euv_mask) - 1
            solver.num_modes = min(
                available,
                solver.num_modes + self.tracking_config.extra_candidates,
            )
        elif self.degenerate and np.count_nonzero(solver.free_euv_mask) > solver.num_modes + 1:
            # An extra candidate detects a missing partner at the requested
            # bank's upper edge; it does not become a public channel.
            solver.num_modes += 1
        return solver

    def _solve_eigenmode_3d(self, G):
        self._solve_and_map_fields(self._create_3d_mode_solver(G))

    def _create_2d_mode_solver(self, G):
        """Construct the true 1D port operator for a 2D TM/TE FDTD model."""
        from gprMax.fdfd_eigenmode_solver.surface_impedance_operator import (
            project_surface_boundary_1d,
        )

        solver_inputs = self._one_dimensional_solver_inputs(G)
        solver = FDFD_1D_mode_solver(
            frequency=self.frequency,
            dt=G.dl[self.physical_transverse_axis],
            mode_index=(self.mode_count or self.mode_index) - 1,
            polarization=self.domain_polarization,
            mode_solver=self.aperture_solver,
            fdtd_dt=G.dt,
            propagation_spacing=G.dl[self.normal_axis],
            surface_boundary=project_surface_boundary_1d(
                self.fdfd_surface_boundary,
                self.transverse_axes.index(self.invariant_axis),
                1 if self.domain_polarization == "TE" else 0,
            ),
            **solver_inputs,
        )
        solver.calculate_diagnostics = self.tracking == "auto"
        if self.tracking == "auto":
            available = (
                np.count_nonzero(
                    ~solver.pec_a_mask if solver.polarization == "TM" else ~solver.pmc_a_mask
                )
                - 1
            )
            solver.num_modes = min(
                available,
                solver.num_modes + self.tracking_config.extra_candidates,
            )
        return solver

    def _solve_eigenmode_2d(self, G):
        self._solve_and_map_fields(self._create_2d_mode_solver(G))

    def _solve_and_map_fields(self, solver):
        solver.solve()

        self.mode_solver = solver
        self.modal_e, self.modal_h, self.complex_neff = self._fields_from_solver_mode(
            solver, self.mode_index
        )
        self.neff = float(np.real(self.complex_neff))

        self._validate_modal_field_shapes()
        self._store_real_modal_fields()

    def _fields_from_solver_mode(self, solver, public_mode_index):
        """Map one solved, one-based mode onto global Yee components."""
        mode = public_mode_index - 1
        if mode < 0 or mode >= solver.num_modes:
            raise ValueError(
                f"Mode index {public_mode_index} is outside the solved 1-{solver.num_modes} range."
            )
        if isinstance(solver, FDFD_2D_mode_solver):
            local_e = (solver.Eu[:, :, mode], solver.Ev[:, :, mode], solver.Ew[:, :, mode])
            local_h = (solver.Hu[:, :, mode], solver.Hv[:, :, mode], solver.Hw[:, :, mode])
        else:
            t_local = self.transverse_axes.index(self.physical_transverse_axis)
            a_local = self.transverse_axes.index(self.invariant_axis)
            local_e = [
                np.zeros(shape, dtype=np.complex128)
                for shape in self._expected_local_field_shapes("E")
            ]
            local_h = [
                np.zeros(shape, dtype=np.complex128)
                for shape in self._expected_local_field_shapes("H")
            ]
            if self.domain_polarization == "TM":
                local_e[a_local] = self._embed_1d_profile(solver.Ea[:, mode], a_local, "E")
                local_h[t_local] = self._embed_1d_profile(solver.Ht[:, mode], t_local, "H")
                local_h[2] = self._embed_1d_profile(solver.Hw[:, mode], 2, "H")
            else:
                local_e[t_local] = self._embed_1d_profile(solver.Et[:, mode], t_local, "E")
                local_e[2] = self._embed_1d_profile(solver.Ew[:, mode], 2, "E")
                local_h[a_local] = self._embed_1d_profile(solver.Ha[:, mode], a_local, "H")

        local_to_global = (*self.transverse_axes, self.normal_axis)
        electric = [None, None, None]
        magnetic = [None, None, None]
        for local_axis, global_axis in enumerate(local_to_global):
            electric[global_axis] = np.array(local_e[local_axis], dtype=np.complex128, copy=True)
            magnetic[global_axis] = np.array(local_h[local_axis], dtype=np.complex128, copy=True)
        if isinstance(solver, FDFD_1D_mode_solver):
            handedness = self._one_dimensional_mapping_handedness()
        else:
            handedness = self._modal_basis_handedness()
        if handedness < 0:
            magnetic = [-field for field in magnetic]
        return electric, magnetic, complex(solver.complex_neff[mode])

    def _expected_local_field_shapes(self, field_kind):
        nu, nv = self._transverse_cell_shape()
        if field_kind == "E":
            return ((nu, nv + 1), (nu + 1, nv), (nu + 1, nv + 1))
        return ((nu + 1, nv), (nu, nv + 1), (nu, nv))

    def _sample_1d_component(self, values):
        """Collapse a local 2D Yee component onto the live invariant layer."""
        invariant_local = self.transverse_axes.index(self.invariant_axis)
        live_layer = 1 if self.domain_polarization == "TE" else 0
        # TE fields propagate on the shared interior plane at index 1. Some
        # inactive components are cell-sampled on the invariant axis and may
        # have no index 1 in TM, so clamp those unused samples to index 0.
        sample_index = min(live_layer, values.shape[invariant_local] - 1)
        return np.take(values, sample_index, axis=invariant_local).copy()

    def _one_dimensional_solver_inputs(self, G):
        """Return staggered 1D material arrays and constraint masks."""
        t_local = self.transverse_axes.index(self.physical_transverse_axis)
        a_local = self.transverse_axes.index(self.invariant_axis)
        eps = (
            self.complex_eps_r_uu,
            self.complex_eps_r_vv,
            self.complex_eps_r_ww,
        )
        mu = (
            self.complex_mu_r_uu,
            self.complex_mu_r_vv,
            self.complex_mu_r_ww,
        )
        pec = self._yee_pec_electric_component_masks(G, include_window=False)
        rim = self._window_pec_electric_masks()
        pmc = self._yee_pmc_magnetic_component_masks(G)
        return {
            "artificial_pec_masks": tuple(
                self._sample_1d_component(rim[axis]) for axis in (t_local, a_local, 2)
            ),
            "eps_r_t": self._sample_1d_component(eps[t_local]),
            "eps_r_a": self._sample_1d_component(eps[a_local]),
            "eps_r_w": self._sample_1d_component(eps[2]),
            "mu_r_t": self._sample_1d_component(mu[t_local]),
            "mu_r_a": self._sample_1d_component(mu[a_local]),
            "mu_r_w": self._sample_1d_component(mu[2]),
            "pec_t_mask": self._sample_1d_component(pec[t_local]),
            "pec_a_mask": self._sample_1d_component(pec[a_local]),
            "pec_w_mask": self._sample_1d_component(pec[2]),
            "pmc_t_mask": self._sample_1d_component(pmc[t_local]),
            "pmc_a_mask": self._sample_1d_component(pmc[a_local]),
            "pmc_w_mask": self._sample_1d_component(pmc[2]),
        }

    def _embed_1d_profile(self, profile, local_component, field_kind):
        """Expand one physical line profile into a thin 2D Yee component."""
        shape = self._expected_local_field_shapes(field_kind)[local_component]
        result = np.zeros(shape, dtype=np.complex128)
        invariant_local = self.transverse_axes.index(self.invariant_axis)
        layer = 1 if self.domain_polarization == "TE" else 0
        if invariant_local == 0:
            result[layer, :] = profile
        else:
            result[:, layer] = profile
        return result

    def _validate_modal_field_shapes(self):
        nu, nv = self._transverse_cell_shape()
        expected_e = ((nu, nv + 1), (nu + 1, nv), (nu + 1, nv + 1))
        expected_h = ((nu + 1, nv), (nu, nv + 1), (nu, nv))
        local_to_global = (self.transverse_axes[0], self.transverse_axes[1], self.normal_axis)
        for local_axis, global_axis in enumerate(local_to_global):
            actual = self.modal_e[global_axis].shape
            if actual != expected_e[local_axis]:
                raise ValueError(
                    f"Eigenmode E local component {local_axis} shape {actual} does not match {expected_e[local_axis]}."
                )
            actual = self.modal_h[global_axis].shape
            if actual != expected_h[local_axis]:
                raise ValueError(
                    f"Eigenmode H local component {local_axis} shape {actual} does not match {expected_h[local_axis]}."
                )

    def _modal_basis_handedness(self):
        basis = np.eye(3, dtype=np.int32)
        transverse_u = basis[self.transverse_axes[0]]
        transverse_v = basis[self.transverse_axes[1]]
        normal = basis[self.normal_axis]
        return int(np.dot(np.cross(transverse_u, transverse_v), normal))

    def _one_dimensional_mapping_handedness(self):
        basis = np.eye(3, dtype=np.int32)
        transverse = basis[self.physical_transverse_axis]
        invariant = basis[self.invariant_axis]
        normal = basis[self.normal_axis]
        return int(np.dot(np.cross(transverse, invariant), normal))

    def _modal_overlap(self, first_e, first_h, second_e, second_h):
        """Return the normalized complex overlap of two modal field sets."""
        numerator = 0.0j
        first_norm = 0.0
        second_norm = 0.0
        impedance = float(config.sim_config.em_consts["z0"])
        for first, second in zip(first_e, second_e):
            numerator += np.vdot(first, second)
            first_norm += float(np.vdot(first, first).real)
            second_norm += float(np.vdot(second, second).real)
        for first, second in zip(first_h, second_h):
            first_scaled = impedance * first
            second_scaled = impedance * second
            numerator += np.vdot(first_scaled, second_scaled)
            first_norm += float(np.vdot(first_scaled, first_scaled).real)
            second_norm += float(np.vdot(second_scaled, second_scaled).real)
        denominator = np.sqrt(first_norm * second_norm)
        if not np.isfinite(denominator) or denominator <= 1e-300:
            return 0.0j
        return numerator / denominator

    @classmethod
    def _check_anchor_overlap(
        cls,
        magnitude,
        first_frequency,
        second_frequency,
        mode_index,
        context,
        coordinator=True,
    ):
        """Apply the fixed warning and error limits for adjacent anchors."""
        description = (
            f"{context} anchor mode overlap between {first_frequency:g} Hz and "
            f"{second_frequency:g} Hz for mode index {mode_index} is "
            f"{magnitude:.6f}"
        )
        if not np.isfinite(magnitude) or magnitude < cls.ANCHOR_OVERLAP_ERROR_THRESHOLD:
            raise EigenmodeAnchorMismatchError(
                f"{description}, below the minimum "
                f"{cls.ANCHOR_OVERLAP_ERROR_THRESHOLD:.6f}. The broadband "
                "anchor modes cannot be tracked reliably. Use a "
                "single-frequency eigenmode solver instead.",
                first_frequency=float(first_frequency),
                second_frequency=float(second_frequency),
                mode_index=int(mode_index),
                overlap=float(magnitude),
                context=context,
            )
        if coordinator and magnitude < cls.ANCHOR_OVERLAP_WARNING_THRESHOLD:
            logger.warning(
                f"{description}, below the warning threshold "
                f"{cls.ANCHOR_OVERLAP_WARNING_THRESHOLD:.6f}. The run will "
                "continue, but inspect the mode ordering, cutoff, degeneracy, "
                "and anchor spacing."
            )

    def _align_and_validate_anchors(self, anchor_e, anchor_h, frequencies):
        """Phase-align consecutive anchors after enforcing overlap limits."""
        overlaps = []
        for index in range(1, len(frequencies)):
            overlap = self._modal_overlap(
                anchor_e[index - 1],
                anchor_h[index - 1],
                anchor_e[index],
                anchor_h[index],
            )
            magnitude = float(abs(overlap))
            self._check_anchor_overlap(
                magnitude,
                frequencies[index - 1],
                frequencies[index],
                self.mode_index,
                "Broadband eigenmode source",
                coordinator=self.mpi_coordinator,
            )

            phase_aligned = np.isfinite(magnitude) and magnitude > 1e-300
            phase_factor = np.exp(-1j * np.angle(overlap)) if phase_aligned else 1.0 + 0.0j
            anchor_e[index] = [field * phase_factor for field in anchor_e[index]]
            anchor_h[index] = [field * phase_factor for field in anchor_h[index]]
            overlaps.append(magnitude)
            if self.mpi_coordinator:
                logger.info(
                    f"Eigenmode anchor overlap {magnitude:.6f} between "
                    f"{frequencies[index - 1]:g} Hz and {frequencies[index]:g} Hz; "
                    + (
                        "the latter anchor was phase-aligned."
                        if phase_aligned
                        else "its phase was left unchanged."
                    )
                )
        return overlaps

    @staticmethod
    def _average_to_transverse_cells(field, component):
        if component in ("eu", "hv"):
            return 0.5 * (field[:, :-1] + field[:, 1:])
        if component in ("ev", "hu"):
            return 0.5 * (field[:-1, :] + field[1:, :])
        raise ValueError(f"Unknown transverse component {component!r}.")

    def _modal_cross_power(self, electric, magnetic, G):
        """Return complex power pairing for two global modal field sets."""
        if self.invariant_axis is not None:
            return self._modal_cross_power_2d(electric, magnetic, G)

        u_axis, v_axis = self.transverse_axes
        eu = self._average_to_transverse_cells(electric[u_axis], "eu")
        ev = self._average_to_transverse_cells(electric[v_axis], "ev")
        hu = self._average_to_transverse_cells(magnetic[u_axis], "hu")
        hv = self._average_to_transverse_cells(magnetic[v_axis], "hv")
        flux = eu * np.conj(hv) - ev * np.conj(hu)
        if self.invariant_axis is None:
            measure = G.dl[u_axis] * G.dl[v_axis]
        else:
            measure = G.dl[self.physical_transverse_axis]
        return 0.5 * self._modal_basis_handedness() * np.sum(flux) * measure

    def _modal_cross_power_2d(self, electric, magnetic, G):
        """Return modal power per metre from the live 2D field profiles.

        The invariant direction in a 2D grid is represented by a small
        synthetic Yee dimension. Its inactive layers must not be averaged
        into the physical profiles, particularly for TE where both power
        carrying components occupy the shared interior layer.
        """
        transverse_axis = self.physical_transverse_axis
        invariant_axis = self.invariant_axis
        invariant_local = self.transverse_axes.index(invariant_axis)
        layer = 1 if self.domain_polarization == "TE" else 0

        def live_profile(field):
            return np.take(field, layer, axis=invariant_local)

        if self.domain_polarization == "TE":
            electric_profile = live_profile(electric[transverse_axis])
            magnetic_profile = live_profile(magnetic[invariant_axis])
        else:
            electric_profile = live_profile(electric[invariant_axis])
            magnetic_profile = live_profile(magnetic[transverse_axis])
            electric_profile = 0.5 * (electric_profile[:-1] + electric_profile[1:])
            magnetic_profile = 0.5 * (magnetic_profile[:-1] + magnetic_profile[1:])

        basis = np.eye(3, dtype=np.int32)
        flux_sign = int(
            np.dot(
                np.cross(basis[transverse_axis], basis[invariant_axis]),
                basis[self.normal_axis],
            )
        )
        if self.domain_polarization == "TM":
            flux_sign *= -1
        return (
            0.5
            * flux_sign
            * np.sum(electric_profile * np.conj(magnetic_profile))
            * G.dl[transverse_axis]
        )

    @staticmethod
    def _linear_anchor_weights(bin_frequencies, anchor_frequencies):
        """Return partition-of-unity weights with endpoint extrapolation.

        Frequencies between anchors use ordinary piecewise-linear weights.
        Bins below or above the anchor range retain the nearest endpoint mode.
        The spectrum-coverage check warns when those extrapolated bins are
        significant; retaining them avoids a hard spectral truncation and its
        associated time-domain ringing.
        """
        anchor_frequencies = np.asarray(anchor_frequencies, dtype=np.float64)
        weights = np.zeros((anchor_frequencies.size, bin_frequencies.size), dtype=np.float64)
        weights[0, bin_frequencies < anchor_frequencies[0]] = 1.0
        weights[-1, bin_frequencies > anchor_frequencies[-1]] = 1.0
        inside = (bin_frequencies >= anchor_frequencies[0]) & (
            bin_frequencies <= anchor_frequencies[-1]
        )
        for bin_index in np.flatnonzero(inside):
            frequency = bin_frequencies[bin_index]
            if frequency == anchor_frequencies[-1]:
                weights[-1, bin_index] = 1.0
                continue
            lower = int(np.searchsorted(anchor_frequencies, frequency, side="right") - 1)
            lower = max(0, min(lower, anchor_frequencies.size - 2))
            span = anchor_frequencies[lower + 1] - anchor_frequencies[lower]
            upper_weight = (frequency - anchor_frequencies[lower]) / span
            weights[lower, bin_index] = 1.0 - upper_weight
            weights[lower + 1, bin_index] = upper_weight
        return weights

    @staticmethod
    def _magnetic_stagger_factor(omega, beta, dt, normal_spacing):
        """Return each frequency bin's own E/H time-and-space staggering."""
        return np.exp(1j * (0.5 * omega * dt + 0.5 * beta * normal_spacing))

    def _prepare_broadband_time_traces(
        self,
        G,
        frequencies,
        *,
        single_frequency_iq=False,
    ):
        """Build real temporal bases for complex, linearly interpolated modes."""
        self.uses_quadrature = True
        sample_count = int(G.iterations)
        times = np.arange(sample_count, dtype=np.float64) * G.dt
        waveform = np.asarray(
            [self.waveform.calculate_value(time - self.start, G.dt) for time in times],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(waveform)):
            raise ValueError("The broadband eigenmode source waveform contains non-finite samples.")
        padded_count = 1 << int(np.ceil(np.log2(max(2, 2 * sample_count))))
        spectrum = np.fft.rfft(waveform, n=padded_count)
        bin_frequencies = np.fft.rfftfreq(padded_count, d=G.dt)
        spectrum_magnitude = np.abs(spectrum)
        peak = float(np.max(spectrum_magnitude))
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError(
                "The broadband eigenmode source waveform has zero or non-finite " "spectral energy."
            )

        endpoint_significant = spectrum_magnitude[0] >= self.spectral_threshold * peak
        if padded_count % 2 == 0:
            endpoint_significant |= spectrum_magnitude[-1] >= self.spectral_threshold * peak
        if endpoint_significant:
            source_kind = (
                "single-frequency eigenmode source using I/Q injection"
                if single_frequency_iq
                else "broadband eigenmode source"
            )
            if self.mpi_coordinator:
                logger.warning(
                    f"The {source_kind} waveform has significant DC or Nyquist content. "
                    "Those bins cannot carry a general complex modal coefficient and will be "
                    "discarded. Use a band-limited waveform; for a finite frequency band, "
                    "EigenmodeExcitation(..., waveform='auto') can synthesize one automatically."
                )
        input_spectrum = np.array(spectrum, copy=True)
        spectrum = np.array(spectrum, copy=True)
        spectrum[0] = 0
        if padded_count % 2 == 0:
            spectrum[-1] = 0
        spectrum_magnitude = np.abs(spectrum)
        peak = float(np.max(spectrum_magnitude))
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError(
                "The eigenmode source waveform has no usable positive-frequency spectral "
                "energy after discarding DC and Nyquist."
            )
        positive = bin_frequencies > 0
        positive_magnitude = spectrum_magnitude[positive]
        if positive_magnitude.size and np.any(positive_magnitude > 0):
            peak_index = int(np.argmax(positive_magnitude))
            self.representative_frequency = float(bin_frequencies[positive][peak_index])
        else:
            self.representative_frequency = None

        significant = spectrum_magnitude >= self.spectral_threshold * peak
        significant_indices = np.flatnonzero(significant)
        if significant_indices.size == 0:
            raise RuntimeError(
                "Internal broadband eigenmode spectrum error: a finite non-zero "
                "waveform spectrum has no significant FFT bins."
            )
        significant_low = float(bin_frequencies[significant_indices[0]])
        significant_high = float(bin_frequencies[significant_indices[-1]])
        if (
            not single_frequency_iq
            and significant_indices.size
            and (significant_low < frequencies[0] or significant_high > frequencies[-1])
        ):
            if self.spectrum_coverage_policy == "error":
                raise ValueError(
                    "Eigenmode anchors do not cover the significant excitation "
                    f"spectrum: anchors span {frequencies[0]:g} to "
                    f"{frequencies[-1]:g} Hz, while significant bins span "
                    f"{significant_low:g} to {significant_high:g} Hz. Use "
                    "per-port anchors='auto', provide wider explicit anchors, or "
                    "use EigenmodeExcitation with waveform='auto' for a validated "
                    "bandpass spectrum."
                )
            if self.spectrum_coverage_policy == "warn" and self.mpi_coordinator:
                logger.warning(
                    "Broadband eigenmode anchor frequencies do not cover the significant waveform spectrum: "
                    f"anchors span {frequencies[0]:g} to {frequencies[-1]:g} Hz, while bins above "
                    f"{self.spectral_threshold:g} of the peak span {significant_low:g} to "
                    f"{significant_high:g} Hz. Add wider frequency anchors, narrow the waveform "
                    "bandwidth, or use the single-frequency eigenmode source. Continuing by "
                    "using the nearest endpoint mode outside the anchor range."
                )

        weights = self._linear_anchor_weights(bin_frequencies, frequencies)
        partition = np.sum(weights, axis=0)
        if not np.allclose(partition, 1.0, rtol=0.0, atol=1e-14):
            raise RuntimeError(
                "Internal broadband eigenmode interpolation error: anchor weights "
                "do not form a partition of unity."
            )
        anchor_count = len(frequencies)
        omega = 2 * np.pi * bin_frequencies
        normal_spacing = G.dl[self.normal_axis]
        interpolated_neff = np.einsum("kn,k->n", weights, self.anchor_complex_neff, optimize=True)
        operator_neff = None
        if not single_frequency_iq and anchor_count > 1 and self.anchor_operator_neff is not None:
            operator_neff = np.einsum("kn,k->n", weights, self.anchor_operator_neff, optimize=True)
        # Self-conjugate endpoints were discarded above. Invert the spatial
        # symbol only at the positive-frequency bins used for synthesis.
        usable_bins = (bin_frequencies > 0) & (bin_frequencies < 0.5 / G.dt)
        beta = np.zeros(bin_frequencies.shape, dtype=np.complex128)
        beta[usable_bins], resolved = modal_propagation(
            bin_frequencies[usable_bins],
            interpolated_neff[usable_bins],
            operator_neff=None if operator_neff is None else operator_neff[usable_bins],
            fdtd_dt=G.dt,
            propagation_spacing=normal_spacing,
            c=config.sim_config.em_consts["c"],
        )
        unresolved = np.zeros(bin_frequencies.shape, dtype=bool)
        unresolved[usable_bins] = ~resolved
        if np.any(unresolved & significant):
            bad_frequency = float(bin_frequencies[np.flatnonzero(unresolved & significant)[0]])
            raise ValueError(
                "Broadband eigenmode source has significant waveform energy in the "
                f"longitudinal spatial stop band at {bad_frequency:g} Hz. Refine the "
                "normal grid spacing or narrow the excitation bandwidth."
            )
        # FFT roundoff and sub-threshold tails may reach the grid stop band
        # during endpoint extrapolation. Preserve input_spectrum so the
        # reconstruction diagnostic includes the effect of discarding them.
        spectrum[unresolved] = 0
        spectrum_magnitude = np.abs(spectrum)
        power_matrix = np.empty((anchor_count, anchor_count), dtype=np.complex128)
        for e_index in range(anchor_count):
            for h_index in range(anchor_count):
                power_matrix[e_index, h_index] = self._modal_cross_power(
                    self.anchor_modal_e[e_index],
                    self.anchor_modal_h[h_index],
                    G,
                )
        interpolated_power = np.real(
            np.einsum("kn,kl,ln->n", weights, power_matrix, weights, optimize=True)
        )
        injected_bins = spectrum_magnitude > 0
        injected_bins[0] = False
        if padded_count % 2 == 0:
            injected_bins[-1] = False
        invalid_power = injected_bins & (
            ~np.isfinite(interpolated_power) | (interpolated_power <= 1e-12)
        )
        if np.any(invalid_power):
            invalid_indices = np.flatnonzero(invalid_power)
            bad_frequency = float(bin_frequencies[invalid_indices[0]])
            bad_power = float(interpolated_power[invalid_indices[0]])
            raise ValueError(
                "Cannot normalize the interpolated broadband eigenmode at "
                f"{bad_frequency:g} Hz: modal power is {bad_power:g}. Add an anchor near this "
                "frequency, narrow the bandwidth, or use the single-frequency eigenmode source. "
                f"Invalid modal power affects {invalid_indices.size} injected FFT bin(s)."
            )

        normalization = np.zeros_like(interpolated_power)
        normalization[injected_bins] = 1.0 / np.sqrt(interpolated_power[injected_bins])
        magnetic_phase = self._magnetic_stagger_factor(omega, beta, G.dt, normal_spacing)

        drive_factor = self._drive_spectral_factor(bin_frequencies)
        driven_input_spectrum = input_spectrum * drive_factor
        driven_spectrum = spectrum * drive_factor
        electric_weights = weights * (driven_spectrum * normalization)[np.newaxis, :]
        magnetic_weights = (
            weights * (driven_spectrum * normalization * magnetic_phase)[np.newaxis, :]
        )
        # DC and Nyquist are self-conjugate FFT bins and cannot carry a
        # general complex modal coefficient.
        electric_weights[:, 0] = 0
        magnetic_weights[:, 0] = 0
        if padded_count % 2 == 0:
            electric_weights[:, -1] = 0
            magnetic_weights[:, -1] = 0

        scalar_spectrum = driven_spectrum * partition
        scalar_spectrum[0] = 0
        if padded_count % 2 == 0:
            scalar_spectrum[-1] = 0
        reconstructed_waveform = np.fft.irfft(scalar_spectrum, n=padded_count)[:sample_count]
        driven_waveform = np.fft.irfft(driven_input_spectrum, n=padded_count)[:sample_count]
        waveform_peak = float(np.max(np.abs(driven_waveform)))
        reconstruction_error = (
            float(np.max(np.abs(reconstructed_waveform - driven_waveform)) / waveform_peak)
            if waveform_peak > 0
            else float(np.max(np.abs(reconstructed_waveform - driven_waveform)))
        )
        self.broadband_input_waveform = driven_waveform
        self.broadband_reconstructed_waveform = reconstructed_waveform
        self.broadband_waveform_error = reconstruction_error

        dtype = config.sim_config.dtypes["float_or_double"]
        self.broadband_e_envelopes = np.empty((anchor_count, 2, sample_count), dtype=dtype)
        self.broadband_h_envelopes = np.empty((anchor_count, 2, sample_count), dtype=dtype)
        for anchor in range(anchor_count):
            self.broadband_e_envelopes[anchor, 0] = np.fft.irfft(
                electric_weights[anchor], n=padded_count
            )[:sample_count]
            self.broadband_e_envelopes[anchor, 1] = np.fft.irfft(
                1j * electric_weights[anchor], n=padded_count
            )[:sample_count]
            self.broadband_h_envelopes[anchor, 0] = np.fft.irfft(
                magnetic_weights[anchor], n=padded_count
            )[:sample_count]
            self.broadband_h_envelopes[anchor, 1] = np.fft.irfft(
                1j * magnetic_weights[anchor], n=padded_count
            )[:sample_count]

        def split_fields(anchor_fields):
            real_fields = []
            imag_fields = []
            for fields in anchor_fields:
                real_fields.append(
                    [np.ascontiguousarray(np.real(field), dtype=dtype) for field in fields]
                )
                imag_fields.append(
                    [np.ascontiguousarray(np.imag(field), dtype=dtype) for field in fields]
                )
            return real_fields, imag_fields

        (
            self.broadband_modal_e_real,
            self.broadband_modal_e_imag,
        ) = split_fields(self.anchor_modal_e)
        (
            self.broadband_modal_h_real,
            self.broadband_modal_h_imag,
        ) = split_fields(self.anchor_modal_h)
        if single_frequency_iq and self.mpi_coordinator:
            logger.info(
                "Prepared single-frequency I/Q eigenmode source with "
                f"{sample_count} time samples and significant waveform coverage "
                f"from {significant_low:g} to {significant_high:g} Hz. Scalar "
                "waveform reconstruction relative peak error is "
                f"{reconstruction_error:.3e}."
            )
        elif self.mpi_coordinator:
            logger.info(
                f"Prepared broadband eigenmode source with {anchor_count} anchors, "
                f"{sample_count} time samples, and significant waveform coverage from "
                f"{significant_low:g} to {significant_high:g} Hz. Scalar waveform "
                f"reconstruction relative peak error is {reconstruction_error:.3e}."
            )

    def _should_plot_eigenmode_fields(self):
        """Return the explicit setting or the geometry-only default."""
        return (
            bool(config.sim_config.geometry_only)
            if self.plot_fields is None
            else bool(self.plot_fields)
        )

    def _should_plot_eigenmode_excitation(self):
        """Return the excitation-plot setting or the geometry-only default."""
        if self.plot_waveform is None:
            return bool(config.sim_config.geometry_only)
        return bool(self.plot_waveform)

    def _plot_eigenmode_fields(self):
        if not self.mpi_coordinator or not self._should_plot_eigenmode_fields():
            return

        input_path = config.sim_config.input_file_path
        output_dir = input_path.parent
        frequencies = tuple(self.port_anchor_frequencies or self.frequencies or (self.frequency,))
        solvers = tuple(self.port_mode_solvers or self.mode_solvers or (self.mode_solver,))
        if self.degenerate:
            from gprMax.eigenmode_tracking import aligned_plot_solvers

            solvers = aligned_plot_solvers(self, solvers)
        mode_indices = tuple(self.mode_indices or range(1, self.mode_count + 1))
        for mode_index in mode_indices:
            plot_solvers, plot_frequencies = solvers, frequencies
            if any(mode_index in group for group in self.degenerate):
                position = mode_indices.index(mode_index)
                active = np.flatnonzero(self.port_anchor_mode_reference_valid[:, position])
                plot_solvers = tuple(solvers[index] for index in active)
                plot_frequencies = tuple(frequencies[index] for index in active)
            field_path = (
                output_dir / f"{input_path.stem}_Port{self.port_index}_Mode{mode_index}.png"
            )
            plot_eigenmode_port_fields(
                solvers=plot_solvers,
                frequencies=plot_frequencies,
                mode_index=mode_index,
                port_index=self.port_index,
                output_path=field_path,
                tracking_diagnostics=self.tracking_diagnostics,
                quality_diagnostics=self.anchor_quality_diagnostics,
                tracked_mode_indices=mode_indices,
                dispersion_solvers=solvers,
                dispersion_frequencies=frequencies,
            )
            logger.info(
                f"Eigenmode port {self.port_index}, mode {mode_index} tangential "
                f"vector-field plot written to {field_path}"
            )

    def _plot_eigenmode_excitation(self, G):
        """Write the single excitation waveform and its exact port-bin DFT."""
        if not self.mpi_coordinator or not self._should_plot_eigenmode_excitation():
            return

        sample_count = int(G.iterations)
        samples = self.broadband_input_waveform
        if samples is None:
            times = np.arange(sample_count, dtype=np.float64) * G.dt
            samples = np.asarray(
                [self._waveform_value(time, G) for time in times],
                dtype=np.float64,
            )
        input_path = config.sim_config.input_file_path
        suffix = ""
        if len(getattr(G, "eigenmodeexcitations", ())) > 1:
            suffix = f"_Port{self.port_index}_Mode{self.mode_index}"
        output_path = input_path.parent / (f"{input_path.stem}_EigenmodeExcitation{suffix}.png")
        plot_eigenmode_excitation(
            samples=samples,
            dt=G.dt,
            dft_frequencies=self.port_monitor.frequency,
            band_start=self.dft_start,
            band_stop=self.dft_stop,
            port_index=self.port_index,
            waveform_id=self.waveformID,
            spectral_threshold=self.spectral_threshold,
            output_path=output_path,
        )
        logger.info(f"Eigenmode excitation waveform and DFT plot written to {output_path}")

    def _select_plane_index(self, G):
        """Choose the normal-axis plane from the propagation direction."""
        axis_names = ("x", "y", "z")
        axis_name = axis_names[self.normal_axis]
        if self.direction == "+":
            return G.pmls["thickness"][f"{axis_name}0"]
        return G.size[self.normal_axis] - G.pmls["thickness"][f"{axis_name}max"]

    def _extract_local_complex_property_tensors(self, G, electric):
        """Return local uu, vv, ww complex er or mu_r arrays on the Yee slice."""
        if hasattr(G, "global_size"):
            return self._extract_mpi_complex_property_tensors(G, electric)

        field_kind = "E" if electric else "H"
        component_ids = []
        local_to_global = (self.transverse_axes[0], self.transverse_axes[1], self.normal_axis)
        for local_axis, global_axis in enumerate(local_to_global):
            component = global_axis if electric else global_axis + 3
            ids = self._slice_local_component_ids(G, component, local_axis, field_kind)
            component_ids.append(ids)

        used_ids = np.unique(np.concatenate([ids.ravel() for ids in component_ids]))
        material_values = np.zeros(len(G.materials), dtype=np.complex128)
        materials_by_id = {material.numID: material for material in G.materials}
        for material_id in used_ids:
            material = materials_by_id[int(material_id)]
            material_values[material_id] = (
                self._complex_er(material, G.dt) if electric else self._complex_mur(material, G.dt)
            )

        return tuple(material_values[ids].copy() for ids in component_ids)

    def _extract_mpi_complex_property_tensors(self, G, electric):
        """Assemble one complete modal material slice on every MPI rank.

        Compound material numeric IDs are rank-local. Communicate evaluated
        constitutive values rather than those IDs so every rank solves the
        same FDFD cross-section without per-timestep communication.
        """

        from mpi4py import MPI

        field_kind = "E" if electric else "H"
        local_to_global = (*self.transverse_axes, self.normal_axis)
        materials_by_id = {material.numID: material for material in G.materials}
        tensors = []

        for local_axis, global_axis in enumerate(local_to_global):
            component = global_axis if electric else global_axis + 3
            shape = self._expected_local_field_shapes(field_kind)[local_axis]
            normal_index = self._material_plane(G, self.global_plane_index, component)
            local_values = np.zeros(shape, dtype=np.complex128)
            local_count = np.zeros(shape, dtype=np.int32)

            for u, v in np.ndindex(shape):
                coordinate = np.zeros(3, dtype=np.int32)
                coordinate[self.normal_axis] = normal_index
                coordinate[self.transverse_axes[0]] = self.global_transverse_start[0] + u
                coordinate[self.transverse_axes[1]] = self.global_transverse_start[1] + v
                if G.get_rank_from_coordinate(coordinate) != G.rank:
                    continue
                local_coordinate = G.global_to_local_coordinate(coordinate)
                material_id = int(G.ID[(component, *local_coordinate)])
                material = materials_by_id[material_id]
                local_values[u, v] = (
                    self._complex_er(material, G.dt)
                    if electric
                    else self._complex_mur(material, G.dt)
                )
                local_count[u, v] = 1

            values = np.empty_like(local_values)
            count = np.empty_like(local_count)
            G.comm.Allreduce(local_values, values, op=MPI.SUM)
            G.comm.Allreduce(local_count, count, op=MPI.SUM)
            if np.any(count != 1):
                missing = int(np.count_nonzero(count == 0))
                duplicate = int(np.count_nonzero(count > 1))
                raise RuntimeError(
                    f"MPI eigenmode port {self.port_index} material slice has invalid ownership "
                    f"for component {component} at plane {normal_index}: "
                    f"{missing} missing and {duplicate} "
                    "duplicate sample(s)."
                )
            tensors.append(values)

        return tuple(tensors)

    def _transverse_cell_shape(self):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        return u1 - u0, v1 - v0

    def _local_component_ranges(self, local_axis, field_kind):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        if field_kind == "E":
            if local_axis == 0:
                return slice(u0, u1), slice(v0, v1 + 1)
            if local_axis == 1:
                return slice(u0, u1 + 1), slice(v0, v1)
            return slice(u0, u1 + 1), slice(v0, v1 + 1)

        if local_axis == 0:
            return slice(u0, u1 + 1), slice(v0, v1)
        if local_axis == 1:
            return slice(u0, u1), slice(v0, v1 + 1)
        return slice(u0, u1), slice(v0, v1)

    def _material_plane(self, G, plane, component):
        if self.port_index not in getattr(G, "_matched_apertures", ()):
            return plane
        return matched_component_plane(self.normal_axis, plane, self.direction, component)

    def _slice_local_component_ids(self, G, component, local_axis, field_kind):
        u_slice, v_slice = self._local_component_ranges(local_axis, field_kind)
        grid_slices = [slice(None), slice(None), slice(None)]
        grid_slices[self.normal_axis] = self._material_plane(G, self.plane_index, component)
        grid_slices[self.transverse_axes[0]] = u_slice
        grid_slices[self.transverse_axes[1]] = v_slice
        return G.ID[(component, *grid_slices)]

    def _impedance_component_retained_masks(self, G, electric):
        """Return component masks retaining exterior and impedance-boundary DOFs."""

        field_kind = "E" if electric else "H"
        is_void = np.zeros(len(G.materials), dtype=bool)
        for material in G.materials:
            is_void[material.numID] = getattr(material, "impedance_role", None) == "volume-void"
        masks = []
        local_to_global = (*self.transverse_axes, self.normal_axis)
        for local_axis, global_axis in enumerate(local_to_global):
            component = global_axis if electric else global_axis + 3
            ids = self._slice_local_component_ids(G, component, local_axis, field_kind)
            masks.append(~is_void[ids])
        return tuple(masks)

    def _yee_pec_electric_component_masks(self, G, *, include_window=True):
        """Return physical PEC constraints, optionally combined with the port rim.

        These are the same native Yee IDs used by the FDTD update. Expanding
        cell-centred PEC voxels would incorrectly clamp samples overwritten
        by later non-averaged geometry. The tensor extractor also assembles
        the global port plane for MPI grids. The artificial window rim is
        PEC for every port, independently of its materials or termination.
        """
        masks = tuple(
            ~np.isfinite(values)
            for values in self._extract_local_complex_property_tensors(G, electric=True)
        )
        # Use actual PEC constraints, not excluded-volume masks: Faraday's
        # static H reconstruction must still hold at a clamped E sample.
        if not include_window:
            return masks
        return tuple(mask | rim for mask, rim in zip(masks, self._window_pec_electric_masks()))

    def pmc_symmetry_edges(self, G):
        """Window edges lying on a domain face with a PMC symmetry boundary.

        The window is otherwise closed with artificial PEC, which is correct on
        a PEC symmetry face but not on a PMC one.
        """
        start = self.global_transverse_start
        stop = self.global_transverse_stop
        if start is None or stop is None:
            start, stop = self.transverse_start, self.transverse_stop
        return pmc_symmetry_window_edges(G, self.transverse_axes, start, stop, self.invariant_axis)

    def _window_pec_electric_masks(self):
        invariant_local = (
            None if self.invariant_axis is None else self.transverse_axes.index(self.invariant_axis)
        )
        cell_shape = tuple(
            int(high - low) for low, high in zip(self.transverse_start, self.transverse_stop)
        )
        return pec_electric_masks(cell_shape, invariant_local)

    def _yee_pmc_magnetic_component_masks(self, G):
        """Use final magnetic Yee samples without expanding cell-centred PMC.

        As for PEC, only the component IDs used by the FDTD update constrain
        the modal fields. The tensor extractor also assembles MPI port planes.
        """
        return tuple(
            ~np.isfinite(values)
            for values in self._extract_local_complex_property_tensors(G, electric=False)
        )

    def _complex_er(self, material, fdtd_dt=None):
        conductivity = getattr(material, "se", 0)
        if conductivity == float("inf"):
            return self.FDFD_PEC_PROPERTY
        if hasattr(material, "calculate_er") and material.__class__.__name__ != "Material":
            # Pole responses remain evaluated at the physical frequency.
            # Matching their recursive FDTD constitutive update is separate
            # from compensation of the Maxwell time/space differences.
            er = material.calculate_er(self.frequency)
            if conductivity != 0 and fdtd_dt is not None:
                # calculate_er already includes physical static conductivity.
                # Replace only that term; inclusive conductivity belongs to
                # the analytic Drude pole representation and stays with it.
                physical_factor = 1 / (2 * np.pi * self.frequency)
                er = (
                    er
                    - 1j
                    * conductivity
                    * (self._conductivity_frequency_factor(fdtd_dt) - physical_factor)
                    / config.e0
                )
        else:
            er = material.er
            if conductivity != 0:
                er = (
                    er
                    - 1j * conductivity * self._conductivity_frequency_factor(fdtd_dt) / config.e0
                )
        return er

    def _complex_mur(self, material, fdtd_dt=None):
        mur = material.mr
        if getattr(material, "sm", 0) not in [0, float("inf")]:
            mur = mur - 1j * material.sm * self._conductivity_frequency_factor(fdtd_dt) / config.m0
        if getattr(material, "sm", 0) == float("inf"):
            mur = self.FDFD_PMC_PROPERTY
        return mur

    def _conductivity_frequency_factor(self, fdtd_dt):
        """Midpoint conductivity divided by the Yee time-derivative symbol."""
        omega = discrete_angular_frequency(self.frequency, fdtd_dt)
        midpoint = 1.0 if fdtd_dt is None else np.cos(np.pi * self.frequency * fdtd_dt)
        return midpoint / omega

    def update_eigenmode_magnetic(self, iteration, G):
        """Apply magnetic-field TF/SF corrections using incident modal E."""
        time = iteration * G.dt
        if not self._source_is_active(time):
            return
        if self.broadband_e_envelopes is not None:
            self._update_broadband_magnetic(iteration, G)
            return

        updateEigenmode_magnetic[config.sim_config.dtypes["C_float_or_double"]](
            config.get_model_config().ompthreads,
            self.normal_axis,
            1 if self.direction == "+" else -1,
            self.transverse_start[0],
            self.transverse_start[1],
            self.transverse_stop[0],
            self.transverse_stop[1],
            self.plane_index,
            self.tfsf_owned_lower,
            self.tfsf_owned_upper,
            config.sim_config.dtypes["float_or_double"](self._waveform_value(time, G)),
            self.modal_e_real[0],
            self.modal_e_real[1],
            self.modal_e_real[2],
            G.updatecoeffsH,
            G.ID,
            G.Hx,
            G.Hy,
            G.Hz,
        )

    def update_eigenmode_electric(self, iteration, G):
        """Apply electric-field TF/SF corrections using incident modal H."""
        if self.broadband_h_envelopes is not None:
            time = iteration * G.dt
            if self._source_is_active(time):
                self._update_broadband_electric(iteration, G)
            return

        time = iteration * G.dt + self._magnetic_modal_time_offset(G)
        if not self._source_is_active(time):
            return

        updateEigenmode_electric[config.sim_config.dtypes["C_float_or_double"]](
            config.get_model_config().ompthreads,
            self.normal_axis,
            1 if self.direction == "+" else -1,
            self.transverse_start[0],
            self.transverse_start[1],
            self.transverse_stop[0],
            self.transverse_stop[1],
            self.plane_index,
            self.tfsf_owned_lower,
            self.tfsf_owned_upper,
            config.sim_config.dtypes["float_or_double"](self._waveform_value(time, G)),
            self.modal_h_real[0],
            self.modal_h_real[1],
            self.modal_h_real[2],
            G.updatecoeffsE,
            G.ID,
            G.Ex,
            G.Ey,
            G.Ez,
        )

    def _update_broadband_magnetic(self, iteration, G):
        """Apply the broadband incident-E temporal/modal basis expansion."""
        if iteration >= self.broadband_e_envelopes.shape[2]:
            return
        dtype = config.sim_config.dtypes["float_or_double"]
        field_bases = (
            self.broadband_modal_e_real,
            self.broadband_modal_e_imag,
        )
        for anchor in range(self.broadband_e_envelopes.shape[0]):
            for quadrature, fields in enumerate(field_bases):
                envelope = self.broadband_e_envelopes[anchor, quadrature, iteration]
                if envelope == 0:
                    continue
                modal_fields = fields[anchor]
                updateEigenmode_magnetic[config.sim_config.dtypes["C_float_or_double"]](
                    config.get_model_config().ompthreads,
                    self.normal_axis,
                    1 if self.direction == "+" else -1,
                    self.transverse_start[0],
                    self.transverse_start[1],
                    self.transverse_stop[0],
                    self.transverse_stop[1],
                    self.plane_index,
                    self.tfsf_owned_lower,
                    self.tfsf_owned_upper,
                    dtype(envelope),
                    modal_fields[0],
                    modal_fields[1],
                    modal_fields[2],
                    G.updatecoeffsH,
                    G.ID,
                    G.Hx,
                    G.Hy,
                    G.Hz,
                )

    def _update_broadband_electric(self, iteration, G):
        """Apply the broadband incident-H temporal/modal basis expansion."""
        if iteration >= self.broadband_h_envelopes.shape[2]:
            return
        dtype = config.sim_config.dtypes["float_or_double"]
        field_bases = (
            self.broadband_modal_h_real,
            self.broadband_modal_h_imag,
        )
        for anchor in range(self.broadband_h_envelopes.shape[0]):
            for quadrature, fields in enumerate(field_bases):
                envelope = self.broadband_h_envelopes[anchor, quadrature, iteration]
                if envelope == 0:
                    continue
                modal_fields = fields[anchor]
                updateEigenmode_electric[config.sim_config.dtypes["C_float_or_double"]](
                    config.get_model_config().ompthreads,
                    self.normal_axis,
                    1 if self.direction == "+" else -1,
                    self.transverse_start[0],
                    self.transverse_start[1],
                    self.transverse_stop[0],
                    self.transverse_stop[1],
                    self.plane_index,
                    self.tfsf_owned_lower,
                    self.tfsf_owned_upper,
                    dtype(envelope),
                    modal_fields[0],
                    modal_fields[1],
                    modal_fields[2],
                    G.updatecoeffsE,
                    G.ID,
                    G.Ex,
                    G.Ey,
                    G.Ez,
                )

    def _source_is_active(self, time):
        return self.start <= time <= self.stop

    def _magnetic_modal_time_offset(self, G):
        """Half-step plus signed half-cell delay for real-beta modal H sampling."""
        neff = float(np.real(self.complex_neff))
        return 0.5 * G.dt + neff * G.dl[self.normal_axis] / (2 * config.sim_config.em_consts["c"])

    def _waveform_value(self, time, G):
        return self.drive_amplitude * self.waveform.calculate_value(time - self.start, G.dt)

    def _modal_value(self, field, u, v, time, G):
        if field is None:
            return 0.0
        local_time = time - self.start
        envelope = self.drive_amplitude * self.waveform.calculate_value(local_time, G.dt)
        value = field[u - self.transverse_start[0], v - self.transverse_start[1]]
        return float(envelope * np.real(value))

    def _e_incident(self, component, u, v, time, G):
        return self._modal_value(self.modal_e[component], u, v, time, G)

    def _h_incident(self, component, u, v, time, G):
        direction_scale = 1.0 if self.direction == "+" else -1.0
        return direction_scale * self._modal_value(self.modal_h[component], u, v, time, G)

    def _add_h(self, G, component, i, j, k, value):
        fields = (G.Hx, G.Hy, G.Hz)
        material = G.ID[3 + component, i, j, k]
        fields[component][i, j, k] += G.updatecoeffsH[material, self.normal_axis + 1] * value

    def _add_e(self, G, component, i, j, k, value):
        fields = (G.Ex, G.Ey, G.Ez)
        material = G.ID[component, i, j, k]
        fields[component][i, j, k] += G.updatecoeffsE[material, self.normal_axis + 1] * value

    def _update_magnetic_normal_x(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        i = self.plane_index

        if self.direction == "+":
            target_i = i - 1
            for j in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_h(G, 1, target_i, j, k, -self._e_incident(2, j, k, time, G))
            for j in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_h(G, 2, target_i, j, k, self._e_incident(1, j, k, time, G))
        else:
            target_i = i
            for j in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_h(G, 1, target_i, j, k, self._e_incident(2, j, k, time, G))
            for j in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_h(G, 2, target_i, j, k, -self._e_incident(1, j, k, time, G))

    def _update_electric_normal_x(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        i = self.plane_index

        if self.direction == "+":
            for j in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_e(G, 2, i, j, k, -self._h_incident(1, j, k, time, G))
            for j in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_e(G, 1, i, j, k, self._h_incident(2, j, k, time, G))
        else:
            for j in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_e(G, 2, i, j, k, self._h_incident(1, j, k, time, G))
            for j in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_e(G, 1, i, j, k, -self._h_incident(2, j, k, time, G))

    def _update_magnetic_normal_y(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        j = self.plane_index

        if self.direction == "+":
            target_j = j - 1
            for i in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_h(G, 0, i, target_j, k, self._e_incident(2, i, k, time, G))
            for i in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_h(G, 2, i, target_j, k, -self._e_incident(0, i, k, time, G))
        else:
            target_j = j
            for i in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_h(G, 0, i, target_j, k, -self._e_incident(2, i, k, time, G))
            for i in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_h(G, 2, i, target_j, k, self._e_incident(0, i, k, time, G))

    def _update_electric_normal_y(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        j = self.plane_index

        if self.direction == "+":
            for i in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_e(G, 2, i, j, k, self._h_incident(0, i, k, time, G))
            for i in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_e(G, 0, i, j, k, -self._h_incident(2, i, k, time, G))
        else:
            for i in range(u0, u1 + 1):
                for k in range(v0, v1):
                    self._add_e(G, 2, i, j, k, -self._h_incident(0, i, k, time, G))
            for i in range(u0, u1):
                for k in range(v0, v1 + 1):
                    self._add_e(G, 0, i, j, k, self._h_incident(2, i, k, time, G))

    def _update_magnetic_normal_z(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        k = self.plane_index

        if self.direction == "+":
            target_k = k - 1
            for i in range(u0, u1):
                for j in range(v0, v1 + 1):
                    self._add_h(G, 1, i, j, target_k, self._e_incident(0, i, j, time, G))
            for i in range(u0, u1 + 1):
                for j in range(v0, v1):
                    self._add_h(G, 0, i, j, target_k, -self._e_incident(1, i, j, time, G))
        else:
            target_k = k
            for i in range(u0, u1):
                for j in range(v0, v1 + 1):
                    self._add_h(G, 1, i, j, target_k, -self._e_incident(0, i, j, time, G))
            for i in range(u0, u1 + 1):
                for j in range(v0, v1):
                    self._add_h(G, 0, i, j, target_k, self._e_incident(1, i, j, time, G))

    def _update_electric_normal_z(self, time, G):
        u0, v0 = self.transverse_start
        u1, v1 = self.transverse_stop
        k = self.plane_index

        if self.direction == "+":
            for i in range(u0, u1 + 1):
                for j in range(v0, v1):
                    self._add_e(G, 1, i, j, k, -self._h_incident(0, i, j, time, G))
            for i in range(u0, u1):
                for j in range(v0, v1 + 1):
                    self._add_e(G, 0, i, j, k, self._h_incident(1, i, j, time, G))
        else:
            for i in range(u0, u1 + 1):
                for j in range(v0, v1):
                    self._add_e(G, 1, i, j, k, self._h_incident(0, i, j, time, G))
            for i in range(u0, u1):
                for j in range(v0, v1 + 1):
                    self._add_e(G, 0, i, j, k, -self._h_incident(1, i, j, time, G))


class EigenmodeReceiver(EigenmodeSource):
    """Passive multi-mode plane monitor backed by the FDFD mode solver."""

    def __init__(self, G):
        super().__init__(G)
        self.mode_indices = ()

    def grid_init(self, G):
        requested = tuple(self.frequencies or (self.frequency,))
        if self.degenerate or self.tracking == "auto":
            self._tracking_grid = SimpleNamespace(dl=np.array(G.dl, copy=True))
            self._tracking_impedance = config.sim_config.em_consts["z0"]
        mode_indices = tuple(self.mode_indices)
        if not mode_indices:
            raise ValueError("An eigenmode receiver requires at least one mode index.")
        self.mode_index = max(mode_indices)
        frequencies, solvers = self._solve_and_prepare_anchor_bank(G, requested, mode_indices)
        self.mode_solvers = solvers
        if self.tracking == "auto":
            from gprMax.eigenmode_tracking import assess_anchor_quality

            assess_anchor_quality(
                self,
                G,
                tuple(self.port_anchor_frequencies),
                tuple(self.port_mode_solvers),
                mode_indices,
            )

        from gprMax.eigenmode_ports import EigenmodePortMonitor

        monitor = EigenmodePortMonitor(
            owner=self,
            port_index=self.port_index,
            port_id=self.port_id,
            is_source=False,
            excitation_mode_index=None,
            mode_indices=mode_indices,
            anchor_frequencies=self.port_anchor_frequencies,
            anchor_e=self.port_anchor_e,
            anchor_h=self.port_anchor_h,
            anchor_neff=self.port_anchor_neff,
            anchor_operator_neff=self.port_anchor_operator_neff,
            dft_start=self.dft_start,
            dft_stop=self.dft_stop,
            dft_points=self.dft_points,
            dft_frequencies=self.dft_frequencies,
            anchor_mode_valid=self.port_anchor_mode_valid,
            anchor_mode_reference_valid=self.port_anchor_mode_reference_valid,
            anchor_mode_propagating=self.port_anchor_mode_propagating,
            anchor_balanced_power=self.port_anchor_balanced_power,
            mode_anchor_policies=self.port_mode_anchor_policies,
        )
        monitor.prepare(G)
        self.port_monitor = monitor
        G.eigenmodeports.append(monitor)
        self._plot_eigenmode_fields()


def _volume_thevenin(source, field, grid, generator, previous):
    """Couple one midpoint Thevenin current to the whole weighted terminal."""
    axis = "xyz".index(source.polarisation)
    dl = (grid.dx, grid.dy, grid.dz)[axis]
    area = (grid.dy * grid.dz, grid.dx * grid.dz, grid.dx * grid.dy)[axis]
    indices = tuple(source.volume_edges.T)
    weights = source.volume_weights
    # Geometry validation guarantees one active material on all these edges.
    material = grid.ID[(grid.IDlookup["E" + source.polarisation], *source.coord)]
    coefficient = grid.updatecoeffsE[material, 4] / area
    electric = field[indices]
    free = -dl * np.dot(weights, electric)
    # Use the transpose of the voltage functional to distribute the current.
    # Its squared norm is the response of terminal voltage to one ampere.
    beta = dl * coefficient * np.dot(weights, weights)
    current = (generator - 0.5 * (previous + free)) / (source.resistance + 0.5 * beta)
    field[indices] = electric - coefficient * current * weights
    return free + beta * current, current


class VoltageSource(Source):
    """A voltage source can be a hard source if it's resistance is zero,
    i.e. the time variation of the specified electric field component
    is prescribed. If it's resistance is non-zero it behaves as a resistive
    voltage source.
    """

    def __init__(self):
        super().__init__()
        self.resistance = None
        # Wave-reference impedance used by the automatic source-owned port.
        # For a finite-resistance source it is the Thevenin resistance; for a
        # hard source it defaults to 50 Ohms unless explicitly overridden.
        self.reference_impedance = None
        self.port_id = None
        self.spectrum_limit = None
        self.port_output = None
        # Preserved when create_material() replaces the selected electric-edge
        # material with a copy carrying the source resistance. Port outputs
        # need the pre-source values to remove the numerical Yee-gap
        # capacitance/conductance without accidentally including 1/R.
        self.background_material_numID = None
        self.background_material_ID = None
        self.background_material_type = None
        self.background_er = None
        self.background_se = None
        self.background_mr = None
        self.background_sm = None
        self.background_is_dispersive = False
        self.source_material_numID = None

    def calculate_waveform_values(self, G):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        # A hard voltage prescribes E on whole steps; a resistive voltage
        # injects J on half steps. Do not evaluate an unused lattice (notably
        # the out-of-range final half step of a sampled hard excitation).
        name = "waveformvalues_wholedt" if self.resistance == 0 else "waveformvalues_halfdt"
        names = (name,)
        self.waveformvalues_halfdt = None
        self.waveformvalues_wholedt = None
        src_match = self._reuse_waveform_values(G, G.voltagesources, names)

        if not src_match:
            waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
            # validate() exists only on Waveform.
            if isinstance(waveform, Waveform):
                waveform.validate()
            values = np.zeros((G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"])
            setattr(self, name, values)
            sample_drive(waveform, values, G.dt, self.start, self.stop, half=bool(self.resistance))

        self._cache_waveform_values(G, names)

    def impose_electric_field(self, sample, Ex, Ey, Ez, G):
        """Prescribe a hard-source edge at physical electric time ``sample*dt``.

        Used for E(0) initialisation and for E(n+1) after each electric update.
        Activity is independent of amplitude: an active zero voltage clamps
        the edge, whereas an inactive source releases it. Return whether the
        edge was prescribed, including a zero-valued prescription.
        """
        if self.resistance != 0:
            raise ValueError("Only a zero-resistance voltage source can prescribe E")
        if not self.start <= sample * G.dt <= self.stop:
            return False
        field, dl = {"x": (Ex, G.dx), "y": (Ey, G.dy), "z": (Ez, G.dz)}[self.polarisation]
        prescribe_voltage(self, field, dl, self.waveformvalues_wholedt[sample])
        return True

    def update_electric(self, iteration, updatecoeffsE, ID, Ex, Ey, Ez, G):
        """Updates electric field values for a voltage source.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsE: memory view of array of electric field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to materials
                in the model.
            Ex, Ey, Ez: memory view of array of electric field values.
            G: FDTDGrid class describing a grid in a model.
        """

        if self.resistance == 0:
            self.impose_electric_field(iteration + 1, Ex, Ey, Ez, G)
            return

        if getattr(self, "volume_edges", None) is not None:
            self._previous_voltage, _ = _volume_thevenin(
                self,
                (Ex, Ey, Ez)["xyz".index(self.polarisation)],
                G,
                self.waveformvalues_halfdt[iteration],
                self._previous_voltage if iteration else 0.0,
            )
            return

        if abs(self.span) > 1:
            # Solve V = Vfree + beta I and R I = Vg - (Vold + V)/2 once.
            # A zero generator sample leaves the resistance connected.
            axis = "xyz".index(self.polarisation)
            edges = edge_view((Ex, Ey, Ez)[axis], self)
            dl = (G.dx, G.dy, G.dz)[axis]
            area = (G.dy * G.dz, G.dx * G.dz, G.dx * G.dy)[axis]
            coefficient = updatecoeffsE[self.background_material_numID, 4] / area
            beta = abs(self.span) * dl * coefficient
            free = -self.span * dl * edges.mean()
            old = self._previous_voltage if iteration else 0.0
            current = (self.waveformvalues_halfdt[iteration] - 0.5 * (free + old)) / (
                self.resistance + 0.5 * beta
            )
            edges -= np.sign(self.span) * coefficient * current
            self._previous_voltage = free + beta * current
            return

        if self.waveformvalues_halfdt[iteration]:
            i = self.xcoord
            j = self.ycoord
            k = self.zcoord
            componentID = f"E{self.polarisation}"

            if self.polarisation == "x":
                Ex[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.span
                    * self.waveformvalues_halfdt[iteration]
                    * (1 / (self.resistance * G.dy * G.dz))
                )

            elif self.polarisation == "y":
                Ey[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.span
                    * self.waveformvalues_halfdt[iteration]
                    * (1 / (self.resistance * G.dx * G.dz))
                )

            elif self.polarisation == "z":
                Ez[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.span
                    * self.waveformvalues_halfdt[iteration]
                    * (1 / (self.resistance * G.dx * G.dy))
                )

    def create_material(self, G):
        """Create a new material at the voltage source location that adds the
            voltage source conductivity to the underlying parameters.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        if self.resistance == 0:
            return
        i = self.xcoord
        j = self.ycoord
        k = self.zcoord

        componentID = f"E{self.polarisation}"
        requirednumID = G.ID[G.IDlookup[componentID], i, j, k]
        material = next(x for x in G.materials if x.numID == requirednumID)
        self.background_material_numID = int(material.numID)
        self.background_material_ID = str(material.ID)
        self.background_material_type = str(material.type)
        self.background_er = float(material.er)
        self.background_se = float(material.se)
        self.background_mr = float(material.mr)
        self.background_sm = float(material.sm)
        self.background_is_dispersive = hasattr(material, "poles")
        if abs(self.span) > 1 or getattr(self, "volume_edges", None) is not None:
            # The series resistor acts on the sum of all edge voltages.
            # Its implicit correction is applied in update_electric().
            self.source_material_numID = self.background_material_numID
            return
        newmaterial = deepcopy(material)
        newmaterial.ID = f"{material.ID}+{self.ID}"
        newmaterial.numID = len(G.materials)
        newmaterial.averagable = False
        newmaterial.type += ",\nvoltage-source" if newmaterial.type else "voltage-source"

        # Add conductivity of voltage source to underlying conductivity
        if self.polarisation == "x":
            newmaterial.se += G.dx / (self.resistance * G.dy * G.dz)
        elif self.polarisation == "y":
            newmaterial.se += G.dy / (self.resistance * G.dx * G.dz)
        elif self.polarisation == "z":
            newmaterial.se += G.dz / (self.resistance * G.dx * G.dy)

        G.ID[G.IDlookup[componentID], i, j, k] = newmaterial.numID
        G.materials.append(newmaterial)
        self.source_material_numID = int(newmaterial.numID)


class HertzianDipole(Source):
    """A Hertzian dipole is an additive source (electric current density)."""

    def __init__(self):
        super().__init__()
        self.dl = 0.0

    def calculate_waveform_values(self, G):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        names = ("waveformvalues_halfdt",)
        src_match = self._reuse_waveform_values(G, G.hertziandipoles, names)

        if not src_match:
            waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
            # validate() exists only on Waveform.
            if isinstance(waveform, Waveform):
                waveform.validate()
            self.waveformvalues_halfdt = np.zeros(
                (G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
            )

            sample_drive(
                waveform, self.waveformvalues_halfdt, G.dt, self.start, self.stop, half=True
            )

        self._cache_waveform_values(G, names)

    def update_electric(self, iteration, updatecoeffsE, ID, Ex, Ey, Ez, G):
        """Updates electric field values for a Hertzian dipole.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsE: memory view of array of electric field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to materials
                in the model.
            Ex, Ey, Ez: memory view of array of electric field values.
            G: FDTDGrid class describing a grid in a model.
        """

        if self.waveformvalues_halfdt[iteration]:
            i = self.xcoord
            j = self.ycoord
            k = self.zcoord
            componentID = f"E{self.polarisation}"
            if self.polarisation == "x":
                Ex[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_halfdt[iteration]
                    * self.dl
                    * (1 / (G.dx * G.dy * G.dz))
                )

            elif self.polarisation == "y":
                Ey[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_halfdt[iteration]
                    * self.dl
                    * (1 / (G.dx * G.dy * G.dz))
                )

            elif self.polarisation == "z":
                Ez[i, j, k] -= (
                    updatecoeffsE[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_halfdt[iteration]
                    * self.dl
                    * (1 / (G.dx * G.dy * G.dz))
                )


class MagneticDipole(Source):
    """A magnetic dipole is an additive source (magnetic current density)."""

    def calculate_waveform_values(self, G):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        names = ("waveformvalues_wholedt",)
        src_match = self._reuse_waveform_values(G, G.magneticdipoles, names)

        if not src_match:
            waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
            # validate() exists only on Waveform.
            if isinstance(waveform, Waveform):
                waveform.validate()
            self.waveformvalues_wholedt = np.zeros(
                (G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
            )

            for iteration in range(G.iterations + 1):
                time = G.dt * iteration
                if time >= self.start and time <= self.stop:
                    # Set the time of the waveform evaluation to account for any
                    # delay in the start
                    time -= self.start
                    self.waveformvalues_wholedt[iteration] = waveform.calculate_value(time, G.dt)

        self._cache_waveform_values(G, names)

    def update_magnetic(self, iteration, updatecoeffsH, ID, Hx, Hy, Hz, G):
        """Updates magnetic field values for a magnetic dipole.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsH: memory view of array of magnetic field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to materials
                in the model.
            Hx, Hy, Hz: memory view of array of magnetic field values.
            G: FDTDGrid class describing a grid in a model.
        """

        if iteration * G.dt >= self.start and iteration * G.dt <= self.stop:
            i = self.xcoord
            j = self.ycoord
            k = self.zcoord
            componentID = f"H{self.polarisation}"

            if self.polarisation == "x":
                Hx[i, j, k] -= (
                    updatecoeffsH[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_wholedt[iteration]
                    * (1 / (G.dx * G.dy * G.dz))
                )

            elif self.polarisation == "y":
                Hy[i, j, k] -= (
                    updatecoeffsH[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_wholedt[iteration]
                    * (1 / (G.dx * G.dy * G.dz))
                )

            elif self.polarisation == "z":
                Hz[i, j, k] -= (
                    updatecoeffsH[ID[G.IDlookup[componentID], i, j, k], 4]
                    * self.waveformvalues_wholedt[iteration]
                    * (1 / (G.dx * G.dy * G.dz))
                )


def initialise_hard_source_fields(G):
    """Apply only active hard voltage sources to a run's initial host fields.

    Call after field reset and per-case source setup, before device uploads
    and the first field observation. Preserve declaration/list precedence
    for coincident hard sources. No other source or material state advances.
    Return whether any local edge was prescribed (even to zero).
    """
    prescribed = False
    for source in getattr(G, "voltagesources", ()):
        if source.resistance == 0:
            prescribed |= source.impose_electric_field(0, G.Ex, G.Ey, G.Ez, G)
    return prescribed


def htod_src_arrays(sources, G, queue=None):
    """Initialise arrays on compute device for source coordinates/polarisation,
        other source information, and source waveform values.

    Args:
        sources: list of sources of one type, e.g. HertzianDipole
        G: FDTDGrid class describing a grid in a model.
        queue: pyopencl queue.

    Returns:
        srcinfo1_dev: int array of four-column source coordinates/polarisation.
                        Voltage sources append a two-column inclusive activity
                        interval after all coordinate rows (not within rows).
        srcinfo2_dev: float array of other source information, e.g. length,
                        resistance etc...
        srcwaves_dev: float array of source waveform values.
    """

    solver = config.sim_config.general.get("solver")
    if solver not in ("cuda", "opencl", "metal"):
        raise ValueError(f"Unknown device solver {solver!r} for source arrays.")

    srcinfo1 = np.zeros((len(sources), 4), dtype=np.int32)
    srcinfo2 = np.zeros((len(sources)), dtype=config.sim_config.dtypes["float_or_double"])
    srcwaves = np.zeros(
        (len(sources), G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
    )
    for i, src in enumerate(sources):
        srcinfo1[i, 0] = src.xcoord
        srcinfo1[i, 1] = src.ycoord
        srcinfo1[i, 2] = src.zcoord

        if src.polarisation == "x":
            srcinfo1[i, 3] = 0
        elif src.polarisation == "y":
            srcinfo1[i, 3] = 1
        elif src.polarisation == "z":
            srcinfo1[i, 3] = 2

        if src.__class__.__name__ == "HertzianDipole":
            srcinfo2[i] = src.dl
            srcwaves[i, :] = src.waveformvalues_halfdt
        elif src.__class__.__name__ == "VoltageSource":
            srcinfo1[i, 3] = device_axis(src)
            if src.resistance:
                srcinfo2[i] = src.resistance
                srcwaves[i, :] = src.waveformvalues_halfdt
            else:
                srcinfo2[i] = 0
                srcwaves[i, :] = src.waveformvalues_wholedt
        elif src.__class__.__name__ == "MagneticDipole":
            srcwaves[i, :] = src.waveformvalues_wholedt

    if sources and sources[0].__class__.__name__ == "VoltageSource":
        if any(
            src.resistance
            and (
                abs(getattr(src, "span", 1)) > 1 or getattr(src, "volume_edges", None) is not None
            )
            for src in sources
        ):
            # One previous terminal voltage per source, after the resistances.
            srcinfo2 = np.concatenate((srcinfo2, np.zeros_like(srcinfo2)))
        # Keep the existing four-int coordinate stride.
        # The shared voltage kernel reads this compact tail using NVOLTSRC.
        # Store physical waveform-sample indices, not solver-loop indices.
        # The hard-source kernel tests sample n+1 against this interval; its
        # sample 0 is imposed on the host before upload. Search exact host
        # sample*dt values without device-precision rounding.
        iterations = range(G.iterations + 1)
        sample_time = lambda iteration: iteration * G.dt
        activity = np.asarray(
            [
                (
                    bisect_left(iterations, src.start, key=sample_time),
                    bisect_right(iterations, src.stop, key=sample_time) - 1,
                )
                for src in sources
            ],
            dtype=np.int32,
        )
        srcinfo1 = np.concatenate((srcinfo1.ravel(), activity.ravel()))
        srcinfo1, srcinfo2 = pack_volume_edges(sources, srcinfo1, srcinfo2, stride=4)

    # Copy arrays to compute device
    if config.sim_config.general["solver"] == "cuda":
        import pycuda.gpuarray as gpuarray

        srcinfo1_dev = gpuarray.to_gpu(srcinfo1)
        srcinfo2_dev = gpuarray.to_gpu(srcinfo2)
        srcwaves_dev = gpuarray.to_gpu(srcwaves)
    elif config.sim_config.general["solver"] == "opencl":
        import pyopencl.array as clarray

        srcinfo1_dev = clarray.to_device(queue, srcinfo1)
        srcinfo2_dev = clarray.to_device(queue, srcinfo2)
        srcwaves_dev = clarray.to_device(queue, srcwaves)
    elif config.sim_config.general["solver"] == "metal":
        # Metal doesn't use a queue parameter, need to get device from config
        dev = config.get_model_config().device["dev"]
        srcinfo1_dev = dev.newBufferWithBytes_length_options_(
            srcinfo1.tobytes(), srcinfo1.nbytes, 0
        )
        srcinfo2_dev = dev.newBufferWithBytes_length_options_(
            srcinfo2.tobytes(), srcinfo2.nbytes, 0
        )
        srcwaves_dev = dev.newBufferWithBytes_length_options_(
            srcwaves.tobytes(), srcwaves.nbytes, 0
        )

    return srcinfo1_dev, srcinfo2_dev, srcwaves_dev


def transmission_line_host_arrays(transmissionlines, G):
    """Pack transmission-line state into backend-neutral contiguous arrays.

    The coupled part of every transmission line is normally very short, but
    each line owns mutable voltage, current, and ABC state. Keeping this state
    in flat arrays lets one device work-item advance one complete line without
    any host interaction during the FDTD time loop.

    Args:
        transmissionlines: transmission-line sources attached to a grid.
        G: FDTDGrid containing the sources.

    Returns:
        Dictionary of NumPy arrays ready to copy to a compute device.
    """

    real = config.sim_config.dtypes["float_or_double"]
    ntl = len(transmissionlines)
    niterations = G.iterations + 1
    int32_max = np.iinfo(np.int32).max

    # Columns are x, y, z, polarisation, state offset, number of active line
    # cells, source position and antenna position. Keep this eight-column
    # layout in sync with knl_transmission_line.py. Only the drive arrays
    # are windowed. The passive line stays connected at every iteration.
    info = np.zeros((ntl, 8), dtype=np.int32)
    resistance = np.zeros(ntl, dtype=real)
    abcv0 = np.zeros(ntl, dtype=real)
    abcv1 = np.zeros(ntl, dtype=real)
    waveform_whole = np.zeros((ntl, niterations), dtype=real)
    waveform_half = np.zeros((ntl, niterations), dtype=real)
    Vtotal = np.zeros((ntl, niterations), dtype=real)
    Itotal = np.zeros((ntl, niterations), dtype=real)

    nstate = sum(int(tl.nl) for tl in transmissionlines)
    if nstate > int32_max or ntl * niterations > int32_max:
        raise ValueError("Transmission-line device arrays exceed the signed 32-bit index range.")

    voltage = np.zeros(nstate, dtype=real)
    current = np.zeros(nstate, dtype=real)
    offset = 0

    for i, tl in enumerate(transmissionlines):
        # Keep coincident lines as independent state records. The electric
        # device kernel applies their field writes in the CPU's list order.
        if tl.nl <= tl.antpos or tl.srcpos <= 0 or tl.srcpos >= tl.nl:
            raise ValueError(f"Invalid internal transmission-line layout for {tl.ID}.")

        if tl.polarisation not in ("x", "y", "z"):
            raise ValueError(f"Invalid transmission-line polarisation {tl.polarisation!r}.")

        info[i, :] = (
            tl.xcoord,
            tl.ycoord,
            tl.zcoord,
            device_axis(tl),
            offset,
            tl.nl,
            tl.srcpos,
            tl.antpos,
        )
        resistance[i] = tl.resistance
        abcv0[i] = tl.abcv0
        abcv1[i] = tl.abcv1
        voltage[offset : offset + tl.nl] = tl.voltage[: tl.nl]
        current[offset : offset + tl.nl] = tl.current[: tl.nl]
        waveform_whole[i, :] = tl.waveformvalues_wholedt
        waveform_half[i, :] = tl.waveformvalues_halfdt
        if getattr(tl, "volume_edges", None) is not None:
            # A matched volume port needs no remote boundary. Reuse its ABC
            # coefficient slot for the homogeneous electric response and its
            # electric drive table for the open-circuit voltage at half steps.
            axis = "xyz".index(tl.polarisation)
            material = G.ID[(G.IDlookup["E" + tl.polarisation], *tl.coord)]
            area = (G.dy * G.dz, G.dx * G.dz, G.dx * G.dy)[axis]
            abcv0[i] = G.updatecoeffsE[material, 4] / area
            waveform_whole[i, :] = 2 * tl.waveformvalues_halfdt
        Vtotal[i, :] = tl.Vtotal
        Itotal[i, :] = tl.Itotal
        offset += tl.nl

    info, resistance = pack_volume_edges(transmissionlines, info, resistance, stride=8)
    return {
        "info": info,
        "resistance": resistance,
        "abcv0": abcv0,
        "abcv1": abcv1,
        "voltage": voltage,
        "current": current,
        "waveform_whole": waveform_whole,
        "waveform_half": waveform_half,
        "Vtotal": Vtotal,
        "Itotal": Itotal,
    }


def htod_transmission_line_arrays(transmissionlines, G, queue=None):
    """Copy packed transmission-line arrays to the active compute device."""

    arrays = transmission_line_host_arrays(transmissionlines, G)
    solver = config.sim_config.general["solver"]

    if solver == "cuda":
        import pycuda.gpuarray as gpuarray

        return {name: gpuarray.to_gpu(array) for name, array in arrays.items()}
    if solver == "opencl":
        import pyopencl.array as clarray

        return {name: clarray.to_device(queue, array) for name, array in arrays.items()}
    if solver == "metal":
        dev = config.get_model_config().device["dev"]
        return {
            name: dev.newBufferWithBytes_length_options_(array.tobytes(), array.nbytes, 0)
            for name, array in arrays.items()
        }

    raise ValueError(f"Unknown device solver {solver!r} for transmission-line arrays.")


def dtoh_transmission_line_outputs(Vtotal, Itotal, G):
    """Copy device terminal histories into their transmission-line objects."""

    expected = (len(G.transmissionlines), G.iterations + 1)
    general = getattr(config.sim_config, "general", {})
    if general.get("solver") == "metal":
        dtype = np.dtype(config.sim_config.dtypes["float_or_double"])
        nbytes = int(np.prod(expected)) * dtype.itemsize

        def metal_array(buffer):
            if buffer.length() != nbytes:
                raise ValueError(
                    "Transmission-line Metal output buffer has the wrong size: "
                    f"expected {nbytes} bytes, got {buffer.length()}."
                )
            return (
                np.frombuffer(buffer.contents().as_buffer(nbytes), dtype=dtype)
                .reshape(expected)
                .copy()
            )

        Vtotal, Itotal = metal_array(Vtotal), metal_array(Itotal)
    if Vtotal.shape != expected or Itotal.shape != expected:
        raise ValueError(
            "Transmission-line device output shape does not match the grid: "
            f"expected {expected}, got {Vtotal.shape} and {Itotal.shape}."
        )

    for i, tl in enumerate(G.transmissionlines):
        np.copyto(tl.Vtotal, Vtotal[i, :], casting="same_kind")
        np.copyto(tl.Itotal, Itotal[i, :], casting="same_kind")


class TransmissionLine(Source):
    """A transmission line source is a one-dimensional transmission line
    which is attached virtually to a grid cell.
    """

    def __init__(self, iterations: int, dt: float):
        """
        Args:
            iterations: number of iterations
            dt: time step of the grid
        """

        super().__init__()
        self.resistance = None
        self.iterations = iterations

        # Coefficients for ABC termination of end of the transmission line
        self.abcv0 = 0
        self.abcv1 = 0

        # Spatial step of transmission line (N.B if the magic time step is
        # used it results in instabilities for certain impedances)
        self.dl = np.sqrt(3) * config.c * dt

        # Number of cells in the transmission line (initially a long line to
        # calculate incident voltage and current); consider putting ABCs/PML at end
        self.nl = round_value(0.667 * self.iterations)
        self._incident_nl = self.nl

        # Cell position of the one-way injector excitation in the transmission line
        self.srcpos = 5

        # Cell position of where line connects to antenna/main grid
        self.antpos = 10

        self.voltage = np.zeros(self.nl, dtype=config.sim_config.dtypes["float_or_double"])
        self.current = np.zeros(self.nl, dtype=config.sim_config.dtypes["float_or_double"])
        self.Vinc = np.zeros(self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"])
        self.Iinc = np.zeros(self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"])
        self.Vtotal = np.zeros(
            self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"]
        )
        self.Itotal = np.zeros(
            self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"]
        )
        # Bound after the grid materials and time axis have been finalised.
        # Kept here rather than in the update loop because all spectral port
        # processing is post-solve.
        self.port_output = None

    def calculate_waveform_values(self, G, reuse_existing=True):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        names = ("waveformvalues_wholedt", "waveformvalues_halfdt")
        src_match = reuse_existing and self._reuse_waveform_values(G, G.transmissionlines, names)

        if not src_match:
            waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
            # validate() exists only on Waveform.
            if isinstance(waveform, Waveform):
                waveform.validate()
            self.waveformvalues_wholedt = np.zeros(
                (G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
            )
            self.waveformvalues_halfdt = np.zeros(
                (G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
            )

            sample_drive(waveform, self.waveformvalues_wholedt, G.dt, self.start, self.stop)
            sample_drive(
                waveform, self.waveformvalues_halfdt, G.dt, self.start, self.stop, half=True
            )

        self._cache_waveform_values(G, names)

    def calculate_incident_V_I(self, G):
        """Calculates the incident voltage and current with a long length
            transmission line not connected to the main grid
            from: http://dx.doi.org/10.1002/mop.10415

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        if getattr(self, "volume_edges", None) is not None:
            # A matched volume feed specifies the incident wave at the terminal.
            # Its coupled voltage and current occupy just one line state.
            self.nl = self.antpos + 1
            if self.voltage.size < self.nl:
                self.voltage = np.zeros(self.nl, dtype=self.voltage.dtype)
                self.current = np.zeros_like(self.voltage)
            self._reset_update_state()
            self.Vinc[:] = self.waveformvalues_wholedt
            self.Iinc[0] = 0
            self.Iinc[1:] = self.waveformvalues_halfdt[:-1] / self.resistance
            return

        if self._incident_nl <= self.antpos:
            raise ValueError(
                f"{self.__class__.__name__} needs an internal line longer than "
                f"{self.antpos} cells to connect the antenna, but "
                f"{self.iterations} iterations only give {self._incident_nl}; "
                "increase the model time window."
            )

        # The preliminary incident-wave calculation and the coupled FDTD run
        # use separate output histories, but they advance the same internal
        # line voltage/current vectors and ABC memories. Always start the
        # preliminary line from rest and clear any old incident histories.
        self.nl = self._incident_nl
        self._reset_update_state()
        self.Vinc.fill(0)
        self.Iinc.fill(0)

        for iteration in range(self.iterations):
            self.Iinc[iteration] = self.current[self.antpos]
            self.Vinc[iteration] = self.voltage[self.antpos]
            self.update_current(iteration, G)
            self.update_voltage(iteration, G)

        # Shorten number of cells in the transmission line before use with main grid
        self.nl = self.antpos + 1

        # Vinc/Iinc retain the completed incident histories, but the actual
        # coupled source must begin with zero line fields and zero ABC memory.
        self._reset_update_state()

    def configure_study_excitation(self, G, waveform_id, start, stop, scale):
        """Apply one fixed-geometry study drive and return the line to rest."""

        if not any(waveform.ID == waveform_id for waveform in G.waveforms):
            raise ValueError(f"{self.ID} study drive references unknown waveform {waveform_id!r}.")
        start = float(start)
        stop = min(float(stop), float(G.timewindow))
        scale = float(scale)
        if not np.isfinite(scale):
            raise ValueError(f"{self.ID} study scale must be finite.")
        if start < 0 or stop <= start:
            raise ValueError(
                f"{self.ID} study drive requires 0 <= start < stop <= the model time window."
            )

        self.waveformID = waveform_id
        self.start = start
        self.stop = stop
        self.calculate_waveform_values(G, reuse_existing=False)
        self._waveform_cache = None
        self.waveformvalues_wholedt *= scale
        self.waveformvalues_halfdt *= scale
        self.calculate_incident_V_I(G)
        self.Vtotal.fill(0)
        self.Itotal.fill(0)
        self.study_scale = scale
        if self.port_output is not None:
            self.port_output.result = None

    def _reset_update_state(self):
        """Reset mutable line and absorbing-boundary state to rest."""

        self.voltage.fill(0)
        self.current.fill(0)
        self.abcv0 = 0
        self.abcv1 = 0

    def update_abc(self, G):
        """Updates absorbing boundary condition at end of the transmission line.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        h = (config.c * G.dt - self.dl) / (config.c * G.dt + self.dl)

        self.voltage[0] = h * (self.voltage[1] - self.abcv0) + self.abcv1
        self.abcv0 = self.voltage[0]
        self.abcv1 = self.voltage[1]

    def update_voltage(self, iteration, G):
        """Updates voltage values along the transmission line.

        Args:
            iteration: int of current iteration (timestep).
            G: FDTDGrid class describing a grid in a model.
        """

        # Update all the voltage values along the line
        self.voltage[1 : self.nl] -= (
            self.resistance
            * (config.c * G.dt / self.dl)
            * (self.current[1 : self.nl] - self.current[0 : self.nl - 1])
        )

        # Update the voltage at the position of the one-way injector excitation
        self.voltage[self.srcpos] += (config.c * G.dt / self.dl) * self.waveformvalues_wholedt[
            iteration
        ]

        # Update ABC before updating current
        self.update_abc(G)

    def update_current(self, iteration, G):
        """Updates current values along the transmission line.

        Args:
            iteration: int of current iteration (timestep).
            G: FDTDGrid class describing a grid in a model.
        """

        # Update all the current values along the line
        self.current[0 : self.nl - 1] -= (
            (1 / self.resistance)
            * (config.c * G.dt / self.dl)
            * (self.voltage[1 : self.nl] - self.voltage[0 : self.nl - 1])
        )

        # Update the current one cell before the position of the one-way injector excitation
        self.current[self.srcpos - 1] += (
            (1 / self.resistance)
            * (config.c * G.dt / self.dl)
            * self.waveformvalues_halfdt[iteration]
        )

    def update_electric(self, iteration: int, updatecoeffsE, ID, Ex, Ey, Ez, G: FDTDGrid):
        """Updates electric field value in the main grid from voltage value in
            the transmission line.

        The precomputed generator drive is zero outside the excitation
        window. The line still advances and loads the feed. For a volume
        feed the electric solve supplies both voltage and current.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsE: memory view of array of electric field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to materials
                in the model.
            Ex, Ey, Ez: memory view of array of electric field values.
            G: FDTDGrid class describing a grid in a model.
        """

        axis = "xyz".index(self.polarisation)
        if getattr(self, "volume_edges", None) is not None:
            # A matched line has Thevenin voltage 2*Vinc and impedance Z0.
            self.voltage[self.antpos], self.current[self.antpos] = _volume_thevenin(
                self,
                (Ex, Ey, Ez)[axis],
                G,
                2 * self.waveformvalues_halfdt[iteration],
                self.voltage[self.antpos],
            )
            return
        self.update_voltage(iteration, G)
        prescribe_voltage(
            self, (Ex, Ey, Ez)[axis], (G.dx, G.dy, G.dz)[axis], self.voltage[self.antpos]
        )

    def update_magnetic(self, iteration: int, updatecoeffsH, ID, Hx, Hy, Hz, G: FDTDGrid):
        """Updates current value in transmission line from magnetic field values
            in the main grid.

        Refresh the antenna current on every step, including before the
        drive starts and after it stops. Volume feeds use the electric solve.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsH: memory view of array of magnetic field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to materials
                in the model.
            Hx, Hy, Hz: memory view of array of magnetic field values.
            G: FDTDGrid class describing a grid in a model.
        """

        if getattr(self, "volume_edges", None) is not None:
            # The E solve supplies the simultaneous terminal current.
            return
        loop = getattr(G, f"calculate_I{self.polarisation}")
        if self.span == 1:
            self.current[self.antpos] = loop(self.xcoord, self.ycoord, self.zcoord)
        else:
            self.current[self.antpos] = (
                sum(loop(*edge) for edge in terminal_edges(self)) / self.span
            )
        self.update_current(iteration, G)


MAGNETIC_FRILL_MAX_TERMS = 4


def magnetic_frill_source_host_arrays(magneticfrillsources, G):
    """Pack the corrected Hyun feed recurrence into contiguous arrays.

    ``MagneticFrillSource.finalise_setup()`` has already validated the attached
    thin wire and reduced its Cartesian feed stencil to at most four terms.
    Pack those terms directly instead of reconstructing geometry in a device
    kernel. This preserves the CPU path's Mäkinen ``k_H`` projection, Hyun
    ``F`` factor, anisotropic cell dimensions, and PMC image completion.

    Args:
        magneticfrillsources: magnetic-frill sources attached to a grid.
        G: FDTDGrid containing the sources.

    Returns:
        Dictionary of NumPy arrays ready to copy to a compute device.
    """

    real = config.sim_config.dtypes["float_or_double"]
    nfrill = len(magneticfrillsources)
    niterations = G.iterations + 1

    int32_max = np.iinfo(np.int32).max
    flattened_sizes = (
        nfrill * niterations,
        nfrill * MAGNETIC_FRILL_MAX_TERMS * 4,
        nfrill * MAGNETIC_FRILL_MAX_TERMS * 2,
        nfrill * 3,
    )
    if any(size > int32_max for size in flattened_sizes):
        raise ValueError("Magnetic-frill device arrays exceed the signed 32-bit index range.")

    # term_info columns are H component (0=Hx, 1=Hy, 2=Hz), x, y, z.
    # term_params columns are Ampere-loop current weight and the complete
    # magnetic-source gain. Keep these layouts in sync with
    # knl_magnetic_frill_source.py.
    term_counts = np.zeros(nfrill, dtype=np.int32)
    term_info = np.zeros((nfrill, MAGNETIC_FRILL_MAX_TERMS, 4), dtype=np.int32)
    term_params = np.zeros((nfrill, MAGNETIC_FRILL_MAX_TERMS, 2), dtype=real)
    # Per-source parameters are Z0, feed-cell self-admittance G, and the
    # current-centering theta. The previous half-step current is mutable state.
    params = np.zeros((nfrill, 3), dtype=real)
    state = np.zeros(nfrill, dtype=real)
    waveform = np.zeros((nfrill, niterations), dtype=real)
    Vinc = np.zeros((nfrill, niterations), dtype=real)
    Vtotal = np.zeros((nfrill, niterations), dtype=real)
    Itot = np.zeros((nfrill, niterations), dtype=real)

    for i, frill in enumerate(magneticfrillsources):
        nterms = len(frill._drive_terms)
        if not 1 <= nterms <= MAGNETIC_FRILL_MAX_TERMS:
            raise ValueError(
                f"{frill.ID} has {nterms} magnetic feed terms; expected between "
                f"1 and {MAGNETIC_FRILL_MAX_TERMS}."
            )

        term_counts[i] = nterms
        for term_index, term in enumerate(frill._drive_terms):
            component, x, y, z, current_weight, source_gain = term
            term_info[i, term_index, :] = (
                {"Hx": 0, "Hy": 1, "Hz": 2}[component],
                x,
                y,
                z,
            )
            term_params[i, term_index, :] = current_weight, source_gain

        params[i, :] = frill.Z0, frill._G_coeff, frill._theta
        state[i] = frill._previous_half_current
        waveform[i, :] = frill.waveformvalues_wholedt
        Vinc[i, :] = frill.Vinc
        Vtotal[i, :] = frill.Vtotal
        Itot[i, :] = frill.Itot

    return {
        "term_counts": term_counts,
        "term_info": term_info,
        "term_params": term_params,
        "params": params,
        "state": state,
        "waveform": waveform,
        "Vinc": Vinc,
        "Vtotal": Vtotal,
        "Itot": Itot,
    }


def htod_magnetic_frill_source_arrays(magneticfrillsources, G, queue=None):
    """Copy packed magnetic-frill-source arrays to the active compute device."""

    arrays = magnetic_frill_source_host_arrays(magneticfrillsources, G)
    solver = config.sim_config.general["solver"]

    if solver == "cuda":
        import pycuda.gpuarray as gpuarray

        return {name: gpuarray.to_gpu(array) for name, array in arrays.items()}
    if solver == "opencl":
        import pyopencl.array as clarray

        return {name: clarray.to_device(queue, array) for name, array in arrays.items()}
    if solver == "metal":
        dev = config.get_model_config().device["dev"]
        return {
            name: dev.newBufferWithBytes_length_options_(array.tobytes(), array.nbytes, 0)
            for name, array in arrays.items()
        }

    raise ValueError(f"Unknown device solver {solver!r} for magnetic-frill-source arrays.")


def dtoh_magnetic_frill_source_outputs(Vinc, Vtotal, Itot, G):
    """Copy device Vinc/Vtotal/Itot histories into their source objects."""

    expected = (len(G.magneticfrillsources), G.iterations + 1)
    solver = getattr(config.sim_config, "general", {}).get("solver")
    if solver == "metal":
        dtype = config.sim_config.dtypes["float_or_double"]
        nbytes = int(np.prod(expected)) * np.dtype(dtype).itemsize

        def _metal_to_numpy(buffer):
            if buffer.length() != nbytes:
                raise ValueError(
                    "Magnetic-frill Metal output buffer has the wrong size: "
                    f"expected {nbytes} bytes, got {buffer.length()}."
                )
            return (
                np.frombuffer(buffer.contents().as_buffer(nbytes), dtype=dtype)
                .reshape(expected)
                .copy()
            )

        Vinc, Vtotal, Itot = map(_metal_to_numpy, (Vinc, Vtotal, Itot))

    if Vinc.shape != expected or Vtotal.shape != expected or Itot.shape != expected:
        raise ValueError(
            "Magnetic-frill-source device output shape does not match the "
            f"grid: expected {expected}, got {Vinc.shape}, {Vtotal.shape}, "
            f"and {Itot.shape}."
        )

    for i, frill in enumerate(G.magneticfrillsources):
        np.copyto(frill.Vinc, Vinc[i, :], casting="same_kind")
        np.copyto(frill.Vtotal, Vtotal[i, :], casting="same_kind")
        np.copyto(frill.Itot, Itot[i, :], casting="same_kind")


class MagneticFrillSource(Source):
    """Implements a magnetic-frill (equivalent-feed) source for an antenna
    fed through a PEC ground plane by a coaxial line, following Hyun, Kim &
    Kim, "An Equivalent Feed Model for the FDTD Analysis of Antennas Driven
    Through a Ground Plane by Coaxial Lines," IEEE Trans. Antennas Propag.,
    vol 57, no 1, pp 161-167, Jan 2009 (building on Maloney, Smith & Scott
    1990 and King & Harrison's magnetic frill generator).

    Unlike TransmissionLine, this source has no explicit 1D line: the
    coax's sub-cell aperture is represented by an equivalent magnetic
    surface current, entering only the magnetic (Faraday's law) update at
    the four Yee H components immediately surrounding the feed point - the
    same four samples FDTDGrid.calculate_Ix()/calculate_Iy()/calculate_Iz()
    already read for their Ampere's-law loop current, written to here
    rather than read from. Supports x, y, or z polarisation (the antenna
    axis the source drives current along, following the same electrical
    sign convention as calculate_Ix/Iy/Iz) - each axis uses the two Yee H
    components transverse to it, exactly mirroring how
    TransmissionLine/calculate_I{x,y,z} themselves branch on polarisation.

    The characteristic impedance Z0 is supplied by the user and represents
    the physical coax dimensions and filler. The inner-conductor radius is
    inferred from a mandatory co-located ``ThinWire`` because Hyun's discrete
    feed-cell equation (8)-(9) contains the same logarithmic radius factor as
    the attached wire. Mäkinen's projected-H representation supplies k_H;
    the frill adds the corresponding F factor to its own magnetic-current
    term.

    Hyun's recommended time-average approximation (11) couples the new
    half-step loop current back into the voltage driving that same update.
    This is solved analytically each iteration using a precomputed feed-cell
    self-admittance G. The histories store Vinc, Vab, and the time-centred
    Itot at the integer electric-field time used by equations (9)-(10).
    """

    def __init__(self, iterations: int, dt: float):
        super().__init__()
        self.iterations = iterations
        self.dt = dt

        self.Z0 = None

        # Resolved once, after grid.build(), by finalise_setup(): whether
        # the two faces transverse to this source's polarisation axis (e.g.
        # x0/y0 for a z-polarised source, y0/z0 for x-polarised, z0/x0 for
        # y-polarised) are declared PMC symmetry boundaries AND the source
        # sits exactly on that boundary - in which case the retained H
        # component's contribution to Itot doubles to include its image. The
        # field deposit itself is not doubled: the retained edge still obeys
        # its local update equation. _mirror1/_mirror2 correspond to
        # the first/second transverse H component in the polarisation-
        # specific ordering used throughout finalise_setup()/update_magnetic()
        # (see the per-axis branches there). None of this is set until
        # finalise_setup() runs.
        self._mirror1 = None
        self._mirror2 = None
        self.inner_radius = None
        self._drive_terms = []
        self._G_coeff = None
        self._theta = 0.5
        self._previous_half_current = 0.0

        self.Vinc = np.zeros(self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"])
        self.Vtotal = np.zeros(
            self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"]
        )
        self.Itot = np.zeros(self.iterations + 1, dtype=config.sim_config.dtypes["float_or_double"])

        # Bound after materials/update coefficients and time/frequency axes
        # are finalised - see prepare_magnetic_frill_ports() in ports.py and
        # finalise_setup() below, both called from the same post-
        # build_geometry() slot in gprMax/model.py.
        self.port_output = None

    def calculate_waveform_values(self, G):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """
        waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
        # validate() exists only on Waveform.
        if isinstance(waveform, Waveform):
            waveform.validate()
        self.waveformvalues_wholedt = np.zeros(
            (G.iterations + 1), dtype=config.sim_config.dtypes["float_or_double"]
        )
        for iteration in range(G.iterations + 1):
            time = G.dt * iteration
            if time >= self.start and time <= self.stop:
                time -= self.start
                self.waveformvalues_wholedt[iteration] = waveform.calculate_value(time, G.dt)

    def configure_study_excitation(self, G, waveform_id, start, stop, scale):
        """Apply one fixed-geometry study drive and clear terminal histories."""

        if not any(waveform.ID == waveform_id for waveform in G.waveforms):
            raise ValueError(f"{self.ID} study drive references unknown waveform {waveform_id!r}.")
        start = float(start)
        stop = min(float(stop), float(G.timewindow))
        scale = float(scale)
        if not np.isfinite(scale):
            raise ValueError(f"{self.ID} study scale must be finite.")
        if start < 0 or stop <= start:
            raise ValueError(
                f"{self.ID} study drive requires 0 <= start < stop <= the model time window."
            )

        self.waveformID = waveform_id
        self.start = start
        self.stop = stop
        self.calculate_waveform_values(G)
        self.waveformvalues_wholedt *= scale
        self.Vinc.fill(0)
        self.Vtotal.fill(0)
        self.Itot.fill(0)
        self._previous_half_current = 0.0
        self.study_scale = scale
        if self.port_output is not None:
            self.port_output.result = None

    def _validate_geometry(self, G):
        """Bind the attached thin wire and check the local PEC ground plane."""

        i, j, k = self.xcoord, self.ycoord, self.zcoord
        component = f"E{self.polarisation}"
        material_numID = int(G.ID[G.IDlookup[component], i, j, k])
        material = G.materials[material_numID]
        is_attached_wire = (
            material.type == "thin-wire"
            and getattr(material, "thin_wire_axis", None) == self.polarisation
            and getattr(material, "thin_wire_role", None) == component
        )
        if not is_attached_wire:
            raise ValueError(
                f"{self.ID} requires a co-located #thin_wire along the "
                f"{self.polarisation}-directed feed edge at {(i, j, k)}. "
                "Hyun's feed-cell equation uses the attached wire radius; "
                "an ordinary PEC edge has no unambiguous physical radius."
            )
        self.inner_radius = float(material.thin_wire_radius)

        tangential_components = {
            "x": ("Ey", "Ez"),
            "y": ("Ex", "Ez"),
            "z": ("Ex", "Ey"),
        }[self.polarisation]
        for tangential in tangential_components:
            tangential_numID = int(G.ID[G.IDlookup[tangential], i, j, k])
            tangential_material = G.materials[tangential_numID]
            if not tangential_material.is_pec:
                raise ValueError(
                    f"{self.ID} requires a PEC ground plane perpendicular to "
                    f"the feed at {(i, j, k)}; tangential component "
                    f"{tangential} has material {tangential_material.ID!r}."
                )

    def finalise_setup(self, G):
        """Resolve symmetry adjacency and validate the PEC feed point.

        Must run after grid.build() has finalised materials/update
        coefficients and grid.symmetry_boundaries - FDTDGrid.build()'s own
        command-processing pass (where this source's user-object build()
        already ran, appending it to grid.magneticfrillsources) happens
        strictly before that, so none of this data is available yet at
        that point. Called from gprMax/model.py's post-build_geometry()
        "prepare" pass, in the same slot as prepare_transmission_line_ports().

        Args:
            G: FDTDGrid class describing a grid in a model.
        """
        if hasattr(G, "comm") and hasattr(self, "mpi_global_coord"):
            self._finalise_setup_mpi(G)
            return

        i, j, k = self.xcoord, self.ycoord, self.zcoord
        if G.within_pml(np.array([i, j, k], dtype=np.int32)):
            raise ValueError(
                f"{self.ID} feed point lies inside a PML - update_magnetic_pml() "
                "already overwrites this position before this source's own "
                "drive would run, silently discarding it every iteration. "
                "Move the source away from the PML region."
            )

        # The two faces transverse to the polarisation axis, in the fixed
        # order used by every branch below (matches the H-component order
        # in calculate_Ix/Iy/Iz: x-pol -> (Hy differenced along z, Hz
        # differenced along y); y-pol -> (Hx differenced along z, Hz
        # differenced along x); z-pol -> (Hy differenced along x, Hx
        # differenced along y)).
        axis_faces = {
            "x": ("z0", "y0", "zmax", "ymax", k == 0, j == 0, k == G.nz, j == G.ny),
            "y": ("z0", "x0", "zmax", "xmax", k == 0, i == 0, k == G.nz, i == G.nx),
            "z": ("x0", "y0", "xmax", "ymax", i == 0, j == 0, i == G.nx, j == G.ny),
        }
        face1, face2, maxface1, maxface2, at1, at2, atmax1, atmax2 = axis_faces[self.polarisation]
        face1_pmc = G.symmetry_boundaries.get(face1) == "pmc"
        face2_pmc = G.symmetry_boundaries.get(face2) == "pmc"

        # New required validation: a feed point accidentally placed at a
        # domain-minimum boundary with no corresponding declared PMC face
        # would otherwise silently compute zero current (calculate_Ix/Iy/Iz's
        # own unconditional domain-boundary guard fires regardless of
        # whether symmetry is declared there) - reject outright rather than
        # producing a source that silently does nothing.
        if at1 and not face1_pmc:
            raise ValueError(
                f"{self.ID} feed point sits at the domain boundary "
                f"{face1[0]}={face1[1:] or '0'} without "
                f"'#symmetry_boundary {face1} pmc' declared there - current "
                "extraction would silently be zero (a pre-existing "
                "limitation of the underlying calculate_Ix/Iy/Iz loop, "
                "which cannot distinguish 'domain edge' from 'symmetry "
                "plane'). Move the source away from the domain edge or "
                "declare the symmetry boundary."
            )
        if at2 and not face2_pmc:
            raise ValueError(
                f"{self.ID} feed point sits at the domain boundary "
                f"{face2[0]}={face2[1:] or '0'} without "
                f"'#symmetry_boundary {face2} pmc' declared there - current "
                "extraction would silently be zero. Move the source away "
                "from the domain edge or declare the symmetry boundary."
            )

        # Scope: v1 only supports symmetry-plane placement at the domain's
        # own origin corner ("0"-type faces) - the ghost-substitution
        # derivation was worked out specifically for calculate_Ix/Iy/Iz's
        # own guarded ("0"-type) case. "max"-type symmetry corners would
        # need the analogous ghost convention (interior-adjacent index,
        # flipped sign) worked out separately.
        if atmax1 and G.symmetry_boundaries.get(maxface1) == "pmc":
            raise ValueError(
                f"{self.ID} at a {maxface1}-type symmetry corner is not yet "
                "supported - v1 only supports '0'-type corners."
            )
        if atmax2 and G.symmetry_boundaries.get(maxface2) == "pmc":
            raise ValueError(
                f"{self.ID} at a {maxface2}-type symmetry corner is not yet "
                "supported - v1 only supports '0'-type corners."
            )

        self._validate_geometry(G)
        self._mirror1 = at1 and face1_pmc
        self._mirror2 = at2 and face2_pmc
        self._prepare_drive_terms(G)

    def _finalise_setup_mpi(self, G):
        """Prepare a frill whose four H edges may span several MPI ranks."""

        from mpi4py import MPI

        local_error = None
        if self.mpi_primary:
            try:
                if G.within_pml(self.coord):
                    raise ValueError(f"{self.ID} feed point lies inside a PML.")
                global_coord = np.asarray(self.mpi_global_coord, dtype=np.int32)
                i, j, k = (int(value) for value in global_coord)
                gx, gy, gz = (int(value) for value in G.global_size)
                axis_faces = {
                    "x": ("z0", "y0", "zmax", "ymax", k == 0, j == 0, k == gz, j == gy),
                    "y": ("z0", "x0", "zmax", "xmax", k == 0, i == 0, k == gz, i == gx),
                    "z": ("x0", "y0", "xmax", "ymax", i == 0, j == 0, i == gx, j == gy),
                }
                (
                    face1,
                    face2,
                    maxface1,
                    maxface2,
                    at1,
                    at2,
                    atmax1,
                    atmax2,
                ) = axis_faces[self.polarisation]
                face1_pmc = G.symmetry_boundaries.get(face1) == "pmc"
                face2_pmc = G.symmetry_boundaries.get(face2) == "pmc"
                if at1 and not face1_pmc:
                    raise ValueError(
                        f"{self.ID} feed point sits at global domain face {face1} "
                        "without a PMC symmetry boundary."
                    )
                if at2 and not face2_pmc:
                    raise ValueError(
                        f"{self.ID} feed point sits at global domain face {face2} "
                        "without a PMC symmetry boundary."
                    )
                if atmax1 and G.symmetry_boundaries.get(maxface1) == "pmc":
                    raise ValueError(
                        f"{self.ID} at a {maxface1}-type symmetry corner is not yet "
                        "supported; only minimum-face symmetry corners are available."
                    )
                if atmax2 and G.symmetry_boundaries.get(maxface2) == "pmc":
                    raise ValueError(
                        f"{self.ID} at a {maxface2}-type symmetry corner is not yet "
                        "supported; only minimum-face symmetry corners are available."
                    )
                self._validate_geometry(G)
            except Exception as exc:
                local_error = f"rank {G.comm.rank}: {exc}"

        errors = [error for error in G.comm.allgather(local_error) if error is not None]
        if errors:
            raise ValueError("; ".join(errors))

        self.inner_radius = float(
            G.comm.bcast(
                self.inner_radius if self.mpi_primary else None,
                root=self.mpi_primary_rank,
            )
        )
        global_coord = np.asarray(self.mpi_global_coord, dtype=np.int32)
        transverse_axes = {"x": (2, 1), "y": (2, 0), "z": (0, 1)}[self.polarisation]
        minimum_faces = {
            "x": ("z0", "y0"),
            "y": ("z0", "x0"),
            "z": ("x0", "y0"),
        }[self.polarisation]
        self._mirror1 = bool(
            global_coord[transverse_axes[0]] == 0
            and G.symmetry_boundaries.get(minimum_faces[0]) == "pmc"
        )
        self._mirror2 = bool(
            global_coord[transverse_axes[1]] == 0
            and G.symmetry_boundaries.get(minimum_faces[1]) == "pmc"
        )

        local_error = None
        try:
            local_g = self._prepare_drive_terms_mpi(G)
        except Exception as exc:
            local_error = f"rank {G.comm.rank}: {exc}"
            local_g = 0.0
        errors = [error for error in G.comm.allgather(local_error) if error is not None]
        if errors:
            raise ValueError("; ".join(errors))

        self._G_coeff = float(G.comm.allreduce(local_g, op=MPI.SUM))
        if not np.isfinite(self._G_coeff) or self._G_coeff <= 0:
            raise ValueError(
                f"{self.ID} produced invalid distributed feed-cell "
                f"self-admittance G={self._G_coeff!r}."
            )
        self._previous_half_current = 0.0
        if self.mpi_primary:
            logger.info(
                f"{self.ID}: distributed Hyun feed cell uses attached thin-wire "
                f"radius a={self.inner_radius:g}m and self-admittance "
                f"G={self._G_coeff:g}S."
            )

    def _prepare_drive_terms_mpi(self, G):
        """Build only the frill H-edge terms owned by this MPI rank."""

        i, j, k = (int(value) for value in self.mpi_global_coord)
        dx, dy, dz = G.dx, G.dy, G.dz
        axial_step = {"x": dx, "y": dy, "z": dz}[self.polarisation]
        pairs = {
            "x": (
                ("Hy", ((i, j, k), -dy, -1), ((i, j, k - 1), dy, 1), "z", self._mirror1),
                ("Hz", ((i, j, k), dz, 1), ((i, j - 1, k), -dz, -1), "y", self._mirror2),
            ),
            "y": (
                ("Hx", ((i, j, k), dx, 1), ((i, j, k - 1), -dx, -1), "z", self._mirror1),
                ("Hz", ((i, j, k), -dz, -1), ((i - 1, j, k), dz, 1), "x", self._mirror2),
            ),
            "z": (
                ("Hy", ((i, j, k), dy, 1), ((i - 1, j, k), -dy, -1), "x", self._mirror1),
                ("Hx", ((i, j, k), -dx, -1), ((i, j - 1, k), dx, 1), "y", self._mirror2),
            ),
        }[self.polarisation]
        radial_steps = {"x": dx, "y": dy, "z": dz}
        terms = []
        for component, plus, minus, radial_axis, mirrored in pairs:
            edges = (plus,) if mirrored else (plus, minus)
            for edge_index, (coordinates, current_weight, source_sign) in enumerate(edges):
                if mirrored and edge_index == 0:
                    current_weight *= 2
                global_coord = np.asarray(coordinates, dtype=np.int32)
                local_coord = G.global_to_local_coordinate(global_coord)
                if not G.within_bounds(local_coord):
                    continue
                x, y, z = (int(value) for value in local_coord)
                material_numID = int(G.ID[G.IDlookup[component], x, y, z])
                material = G.materials[material_numID]
                correct_wire_row = (
                    material.type == "thin-wire"
                    and getattr(material, "thin_wire_axis", None) == self.polarisation
                    and getattr(material, "thin_wire_role", None) == component
                    and np.isclose(
                        material.thin_wire_radius,
                        self.inner_radius,
                        rtol=1e-12,
                        atol=0.0,
                    )
                    and getattr(material, "thin_wire_radial_axis", None) == radial_axis
                )
                if not correct_wire_row:
                    raise ValueError(
                        f"{self.ID} feed stencil component {component} at global "
                        f"coordinate {coordinates} is not part of the attached thin wire."
                    )
                factor_f = float(material.thin_wire_factors["F"])
                source_gain = (
                    source_sign
                    * G.updatecoeffsH[material_numID, 4]
                    * factor_f
                    / (axial_step * radial_steps[radial_axis])
                )
                terms.append((component, x, y, z, float(current_weight), float(source_gain)))

        registry = getattr(G, "_magnetic_frill_drive_edges", {})
        drive_edges = {(term[0], term[1], term[2], term[3]) for term in terms}
        overlap = next(
            (
                (edge, registry[edge])
                for edge in drive_edges
                if edge in registry and registry[edge] is not self
            ),
            None,
        )
        if overlap is not None:
            edge, owner = overlap
            raise ValueError(
                f"{self.ID} has an overlapping magnetic feed edge {edge} with "
                f"{owner.ID}; a coupled multiport formulation is required."
            )
        registry.update({edge: self for edge in drive_edges})
        G._magnetic_frill_drive_edges = registry
        self._drive_terms = terms
        return float(sum(term[-2] * term[-1] for term in terms))

    def _prepare_drive_terms(self, G):
        """Precompute Hyun's Cartesian feed stencil and self-admittance."""

        i, j, k = self.xcoord, self.ycoord, self.zcoord
        dx, dy, dz = G.dx, G.dy, G.dz
        axial_step = {"x": dx, "y": dy, "z": dz}[self.polarisation]

        # Each pair is (component, plus edge, minus edge, radial axis,
        # mirrored). An edge is (coordinates, current-loop weight,
        # magnetic-current sign). At a PMC minimum face, the missing edge is
        # its odd image: double the retained edge's loop weight, but do not
        # double its field update.
        pairs = {
            "x": (
                ("Hy", ((i, j, k), -dy, -1), ((i, j, k - 1), dy, 1), "z", self._mirror1),
                ("Hz", ((i, j, k), dz, 1), ((i, j - 1, k), -dz, -1), "y", self._mirror2),
            ),
            "y": (
                ("Hx", ((i, j, k), dx, 1), ((i, j, k - 1), -dx, -1), "z", self._mirror1),
                ("Hz", ((i, j, k), -dz, -1), ((i - 1, j, k), dz, 1), "x", self._mirror2),
            ),
            "z": (
                ("Hy", ((i, j, k), dy, 1), ((i - 1, j, k), -dy, -1), "x", self._mirror1),
                ("Hx", ((i, j, k), -dx, -1), ((i, j - 1, k), dx, 1), "y", self._mirror2),
            ),
        }[self.polarisation]

        radial_steps = {"x": dx, "y": dy, "z": dz}
        terms = []
        for component, plus, minus, radial_axis, mirrored in pairs:
            edges = (plus,) if mirrored else (plus, minus)
            for edge_index, (coordinates, current_weight, source_sign) in enumerate(edges):
                if mirrored and edge_index == 0:
                    current_weight *= 2
                x, y, z = coordinates
                material_numID = int(G.ID[G.IDlookup[component], x, y, z])
                material = G.materials[material_numID]
                correct_wire_row = (
                    material.type == "thin-wire"
                    and getattr(material, "thin_wire_axis", None) == self.polarisation
                    and getattr(material, "thin_wire_role", None) == component
                    and np.isclose(
                        material.thin_wire_radius,
                        self.inner_radius,
                        rtol=1e-12,
                        atol=0.0,
                    )
                    and getattr(material, "thin_wire_radial_axis", None) == radial_axis
                )
                if not correct_wire_row:
                    raise ValueError(
                        f"{self.ID} feed stencil component {component} at "
                        f"{coordinates} is not part of the attached thin wire."
                    )

                factor_f = float(material.thin_wire_factors["F"])
                radial_step = radial_steps[radial_axis]
                source_gain = (
                    source_sign
                    * G.updatecoeffsH[material_numID, 4]
                    * factor_f
                    / (axial_step * radial_step)
                )
                terms.append((component, x, y, z, float(current_weight), float(source_gain)))

        self._drive_terms = terms
        self._G_coeff = float(sum(term[-2] * term[-1] for term in terms))
        if not np.isfinite(self._G_coeff) or self._G_coeff <= 0:
            raise ValueError(
                f"{self.ID} produced invalid feed-cell self-admittance " f"G={self._G_coeff!r}."
            )

        # Two independently advanced feedback relations cannot safely write
        # the same H edge: their result would depend on source order on CPU
        # and would be a device write race. A coupled multiport feed would
        # require solving the shared feed-cell system as one operation.
        registry = getattr(G, "_magnetic_frill_drive_edges", {})
        drive_edges = {(term[0], term[1], term[2], term[3]) for term in terms}
        overlap = next(
            (
                (edge, registry[edge])
                for edge in drive_edges
                if edge in registry and registry[edge] is not self
            ),
            None,
        )
        if overlap is not None:
            edge, owner = overlap
            raise ValueError(
                f"{self.ID} has an overlapping magnetic feed edge {edge} "
                f"with {owner.ID}; adjacent or duplicate frill stencils "
                "require a coupled multiport formulation."
            )
        registry.update({edge: self for edge in drive_edges})
        G._magnetic_frill_drive_edges = registry

        self._previous_half_current = 0.0
        logger.info(
            f"{self.ID}: Hyun feed cell uses attached thin-wire radius "
            f"a={self.inner_radius:g}m, time-average current, and "
            f"self-admittance G={self._G_coeff:g}S."
        )

    def _calculate_Itot_frill(self, Hx, Hy, Hz):
        """Return the image-completed Ampere-loop current from stored H."""

        fields = {"Hx": Hx, "Hy": Hy, "Hz": Hz}
        return sum(
            weight * fields[component][x, y, z]
            for component, x, y, z, weight, _ in self._drive_terms
        )

    def update_magnetic(self, iteration, updatecoeffsH, ID, Hx, Hy, Hz, G):
        """Apply Hyun's time-average implicit feed update in closed form.

        Args:
            iteration: int of current iteration (timestep).
            updatecoeffsH: memory view of array of magnetic field update
                            coefficients.
            ID: memory view of array of numeric IDs corresponding to
                materials in the model.
            Hx, Hy, Hz: memory view of array of magnetic field values.
            G: FDTDGrid class describing a grid in a model.
        """
        current_bulk = self._calculate_Itot_frill(Hx, Hy, Hz)
        self._advance_magnetic_frill(iteration, current_bulk, Hx, Hy, Hz)

    def update_magnetic_mpi(self, iteration, updatecoeffsH, ID, Hx, Hy, Hz, G):
        """Advance a distributed frill from the sum of rank-local loop terms."""

        from mpi4py import MPI

        local_current = self._calculate_Itot_frill(Hx, Hy, Hz)
        current_bulk = G.comm.allreduce(local_current, op=MPI.SUM)
        self._advance_magnetic_frill(iteration, current_bulk, Hx, Hy, Hz)

    def _advance_magnetic_frill(self, iteration, current_bulk, Hx, Hy, Hz):
        """Apply the common implicit terminal relation and local H deposits."""

        self.Vinc[iteration] = 0.5 * self.waveformvalues_wholedt[iteration]
        zeta = self._G_coeff * self.Z0
        current_new = (
            current_bulk
            + 2 * self._G_coeff * self.Vinc[iteration]
            - zeta * (1 - self._theta) * self._previous_half_current
        ) / (1 + zeta * self._theta)
        current_centred = (
            1 - self._theta
        ) * self._previous_half_current + self._theta * current_new
        self.Itot[iteration] = current_centred
        V_ab = 2 * self.Vinc[iteration] - self.Z0 * current_centred
        self.Vtotal[iteration] = V_ab

        fields = {"Hx": Hx, "Hy": Hy, "Hz": Hz}
        for component, x, y, z, _, source_gain in self._drive_terms:
            fields[component][x, y, z] += source_gain * V_ab
        self._previous_half_current = current_new


# ---------------------------------------------------------------------------
# Termination of the 1D auxiliary DPW grid
# ---------------------------------------------------------------------------
# Design (see "Terminating the discrete plane-wave grid of FDTD TF/SF sources"):
# a polynomial-graded RIPML with kappa = 1, alpha = 0, thickness N_T = sum|m_i|*N
# 1D cells, and sigma_max set from a target reflection R0 for the actual layer
# thickness, normalised for the background medium of that end of the 1D grid.
# N depends on the solver precision: in single precision a 20-cell layer is
# already at the round-off floor; in double precision 160 cells reach
# <= -230 dB for oblique m and leave no late-time (DC) residue.
#
# termination:
#   "pml"      - design above (default)
#   "legacy"   - the pre-2026 parameters (20 cells, p = 4, 0.8(p+1)/(Z |m| ds));
#                bit-identical to the earlier implementation, kept for regression.
#   "extended" - testing reference: sigma = 0 and each end lengthened beyond the
#                backward light cone of the run, so no reflection can reach the
#                TF/SF region before the last iteration. The result is then
#                bit-identical to an infinitely long 1D grid (no kernel changes).
DPW_TERMINATIONS = ("pml", "legacy", "extended")
DPW_TERMINATION_DEFAULTS = {
    "single": {"termination": "pml", "pml_cells": 20, "pml_order": 6, "pml_r0_db": -320.0},
    "double": {"termination": "pml", "pml_cells": 160, "pml_order": 6, "pml_r0_db": -320.0},
}
DPW_TERMINATION_KEYS = ("termination", "pml_cells", "pml_order", "pml_r0_db")
DPW_TERMINATION_ENV = "GPRMAX_DPW_TERMINATION"


def _dpw_precision_key():
    """Return 'single' or 'double' from the configured solver precision."""
    try:
        dtype = config.sim_config.dtypes["float_or_double"]
    except Exception:  # config not yet initialised (unit tests)
        return "double"
    return "single" if np.dtype(dtype) == np.float32 else "double"


def _parse_dpw_termination_env(text):
    """Parse GPRMAX_DPW_TERMINATION, e.g. 'extended' or
    'pml,pml_cells=40,pml_order=4,pml_r0_db=-240'."""
    out = {}
    for item in (t.strip() for t in text.split(",")):
        if not item:
            continue
        if "=" not in item:
            out["termination"] = item.lower()
            continue
        key, value = (t.strip() for t in item.split("=", 1))
        key = key.lower()
        if key not in DPW_TERMINATION_KEYS:
            raise ValueError(f"{DPW_TERMINATION_ENV}: unknown key '{key}'")
        out[key] = value.lower() if key == "termination" else float(value)
    return out


def resolve_dpw_termination(options=None, precision=None, environ=None):
    """Resolve the 1D-grid termination of one plane wave.

    Precedence: explicit per-plane-wave options > GPRMAX_DPW_TERMINATION >
    precision-dependent defaults. Returns a validated dict.
    """
    import os

    precision = precision or _dpw_precision_key()
    resolved = dict(DPW_TERMINATION_DEFAULTS[precision])
    environ = os.environ if environ is None else environ
    env = environ.get(DPW_TERMINATION_ENV, "").strip()
    if env:
        resolved.update(_parse_dpw_termination_env(env))
    for key, value in (options or {}).items():
        if value is not None:
            resolved[key] = value

    term = str(resolved["termination"]).lower()
    if term not in DPW_TERMINATIONS:
        raise ValueError(f"DPW termination must be one of {DPW_TERMINATIONS}, got '{term}'")
    resolved["termination"] = term
    cells = resolved["pml_cells"]
    if not float(cells).is_integer() or int(cells) < 1:
        raise ValueError(f"DPW pml_cells must be a positive integer, got {cells}")
    resolved["pml_cells"] = int(cells)
    order = float(resolved["pml_order"])
    if not np.isfinite(order) or order < 1:
        raise ValueError(f"DPW pml_order must be >= 1, got {resolved['pml_order']}")
    resolved["pml_order"] = order
    r0 = float(resolved["pml_r0_db"])
    if not np.isfinite(r0) or r0 >= 0:
        raise ValueError(f"DPW pml_r0_db must be negative (dB), got {resolved['pml_r0_db']}")
    resolved["pml_r0_db"] = r0
    if term == "legacy":
        resolved.update(pml_cells=20, pml_order=4.0)
    return resolved


class DiscretePlaneWave(Source):
    """Implements the discrete plane wave (DPW) formulation as described in
    Tan, T.; Potter, M. (2010). FDTD Discrete Planewave (FDTD-DPW)
    Formulation for a Perfectly Matched Source in TFSF Simulations., 58(8),
    0–2648. doi:10.1109/tap.2010.2050446

    Implements a PML terninated 1D DPW FDTD grid which is used to source
    a plane wave into a 2D or 3D FDTD grid using the total-field/scattered-field
    (TFSF) formulation.

    Origin of the DPW can be any corner of the FDTD grid and the
    propagation direction is defined by two angles, phi and theta. The DPW
    is defined by three integers, m_x, m_y, m_z which determine the rational
    angles corresponding to the propagation direction.

    """

    def __init__(self, G):
        """
        Args:
            m: int array stores the integer mappings, m_x, m_y, m_z which
                determine the rational angles last element stores
                max(m_x, m_y, m_z).
            directions: int array stores the directions of propagation of DPW.
            dimensions: int stores the number of dimensions in which the
                        simulation is run (2D or 3D).
            time_dimension: int stores the time length over which the simulation
                            is run.
            E_fields: double array stores the electric flieds associated with
                        1D DPW.
            H_fields: double array stores the magnetic fields associated with
                        1D DPW.
            G: FDTDGrid class describing a grid in a model.
        """

        super().__init__()
        self.m = np.zeros(3 + 1, dtype=np.int32)  # +1 to store the max(m_x, m_y, m_z)
        self.origin = np.zeros(3, dtype=np.int32)
        self.origin[0] = 0
        self.origin[1] = 0
        self.origin[2] = 0
        self.tfsf_origin = self.origin
        self.tfsf_corners = None
        self.tfsf_owned_lower = np.zeros(3, dtype=np.int32)
        self.tfsf_owned_upper = np.zeros(3, dtype=np.int32)
        self.length = 0
        # self.projections = np.zeros(6, dtype=config.sim_config.dtypes["float_or_double"])
        self.projections = np.zeros(
            6, dtype=np.float64
        )  # Use float64 for better precision in projections
        self.corners = None
        self.materialID = None
        self.ds = 0
        self.speed = config.c
        self.axial = 0
        self.dispersive = False
        # 1D-grid termination: per-plane-wave overrides (API keyword arguments);
        # resolved against the precision defaults in initializeDiscretePlaneWave.
        self.termination_options = {}
        self.termination = None
        self.pml_cells = None
        self.pml_order = None
        self.pml_r0_db = None
        self.buffercells_axial = 5
        self.source_offset_axial = 0
        self.psi = 0.0
        self.phi = 0.0
        self.theta = 0.0
        self.max_angle_diff = 0.0
        self.actual_angles = np.zeros(2, dtype=np.float64)  # [theta, phi]
        self.angle_errors = np.zeros(2, dtype=np.float64)  # [Delta_theta, Delta_phi]
        self.total_error = 0.0

        # 2D-mode state, resolved once here (the mode is final by the time
        # any DPW user object is built - the same assumption HertzianDipole
        # relies on). mode2d uses the same encoding as CPUUpdates.__init__:
        # -1 = 3D, 0/1/2 = 2D TM invariant x/y/z, 3/4/5 = 2D TE invariant
        # x/y/z. skip_axis is the invariant axis (-1 in 3D) and is passed to
        # the Cython TFSF kernels so the pair of box faces normal to it is
        # skipped - a 2D TFSF is a rectangle of 4 edges, not a box of 6
        # faces; the perpendicular faces would write spurious corrections
        # into structurally-dead field components (and, at a TM wall,
        # out-of-bounds at index -1).
        mode = config.get_model_config().mode
        if mode.startswith("2D TM"):
            self.mode2d = "xyz".index(mode[-1])
        elif mode.startswith("2D TE"):
            self.mode2d = 3 + "xyz".index(mode[-1])
        else:
            self.mode2d = -1
        self.skip_axis = self.mode2d % 3 if self.mode2d >= 0 else -1
        self.is_TM = 0 <= self.mode2d < 3

        # Transverse sample position used by axial-mode grid_init() when
        # copying the layered material profile out of G.ID/G.solid: an
        # arbitrary interior column in 3D ((1,1,1) - the historic choice),
        # but in 2D the invariant-axis slot must be the mode's live layer -
        # 0 for TM (the only cell; index 1 rows there are wall-forced) and
        # 1 for TE (the live interior layer between the forced walls at 0
        # and 2, which for TE coincides with the 3D default).
        self.transverse_pos = [1, 1, 1]
        if self.mode2d >= 0:
            self.transverse_pos[self.skip_axis] = 0 if self.is_TM else 1

    def _configure_homogeneous_line(self, domain_size):
        """Map the incoming physical corner to the first evolved row M.

        At base index r the TF/SF and incident-field samplers both use
        J = M + m·(r - corner). Fold M into the dot-product origin by
        stepping back one cell on a largest-stride axis, once per wave.
        """
        m = self.m[:3]
        width = int(self.max_m)
        axis = np.argmax(np.abs(m))
        self.incoming_corner = np.where(m < 0, domain_size, 0).astype(np.int32)
        self.origin = self.incoming_corner.copy()
        self.origin[axis] -= np.sign(m[axis])

        # Physical nodes span M..M+span inclusive. Keep them before the
        # PML (starts at length-M-p), retaining any larger existing buffer.
        strides = np.abs(m.astype(np.int64))
        span = sum(int(step) * int(n) for step, n in zip(strides, domain_size))
        margin = max(2 * width + 1, (width + 1) * int(strides.sum()))
        self.length = span + margin + self.pml_length
        if self.length > np.iinfo(np.int32).max:
            raise ValueError("Discrete plane wave: 1D grid exceeds the 32-bit index range")

        # Reflect the staggered Yee locations, not just the grid nodes.
        # For offset delta (in cells), b = 2 delta·max(-m, 0). Row q+b
        # then has delay q + |m|·delta, as used by the waveform histories.
        # E is staggered on its own axis, H on the two transverse axes.
        self.source_offsets_e = np.maximum(-m, 0)
        self.source_offsets_h = self.source_offsets_e.sum(dtype=np.int32) - self.source_offsets_e

    def initializeDiscretePlaneWave(self, G):
        """Creates a DPW, assigns memory to the grids, and gets field values
            at different time and space indices.

        Args:
            psi: float for polarization angle of the incident plane wave.
            phi: float for azimuthal angle (radians) of the incident plane wave.
            Delta_phi: float for permissible error in the rational angle
                        (radians) approximation to phi.
            theta: float for polar angle (radians) of the incident plane wave.
            Delta_theta: float for permissible error in the rational angle
                            (radians) approximation to theta.
            G: FDTDGrid class describing a grid in a model.
            number: int for number of cells in the 3D FDTD simulation.
            dx: double for separation between adjacent cells in the x direction.
            dy: double for separation between adjacent cells in the y direction.
            dz: double for separation between adjacent cells in the z direction.
            dt: double for time step for the FDTD simulation.

        Returns:
            E_fields: double array for electric field for the DPW as it evolves
                        over time and space indices.
            H_fields: double array for magnetic field for the DPW as it evolves
                        over time and space indices.
            C: double array stores coefficients of the fields for the update
                equation of the electric fields.
            D: double array stores coefficients of the fields for the update
                equation of the magnetic fields.
        """

        # check for plane wave definition using angles and in this case m vector should be zero and needs to be calculated
        if self.m[0] == 0 and self.m[1] == 0 and self.m[2] == 0:
            # Find the integer mappings m_x, m_y, m_z for the DPW using partial fractions
            (
                m_vec,
                self.actual_angles,
                self.angle_errors,
                self.total_error,
            ) = self.find_dpw_integers_optimized(
                self.theta, self.phi, [G.dx, G.dy, G.dz], self.max_angle_diff
            )
            if m_vec is None:
                raise ValueError(
                    f"Discrete plane wave: no integer propagation direction within "
                    f"max_angle_diff = {self.max_angle_diff:g} degrees for theta = "
                    f"{self.theta:g}, phi = {self.phi:g} degrees - increase "
                    "max_angle_diff or adjust the angles"
                )
            self.m[:3] = m_vec

        # check for axial propagation case where the user wants a plane wave normally incident using grid geometry assuming layered model at best.
        elif self.axial != 0:
            self.actual_angles[0] = self.theta
            self.actual_angles[1] = self.phi
            self.angle_errors[0] = 0.0
            self.angle_errors[1] = 0.0
            self.total_error = 0.0

        # check for plane wave definition using m vector and in this case angles should be zero and need to be calculated. There is no error in this case.
        else:
            # The physical propagation direction is the wavefront normal
            # (m_x/dx, m_y/dy, m_z/dz) - the same convention
            # find_dpw_integers_optimized() uses for its candidate selection
            # and returned angles (phys_vec = m / delta there), so vector
            # mode and angles mode report identical angles for the same m,
            # including for anisotropic cells.
            phys_vec = self.m[:3] / np.array([G.dx, G.dy, G.dz])
            phys_vec_norm = phys_vec / np.linalg.norm(phys_vec)
            self.actual_angles[0] = math.degrees(math.acos(np.clip(phys_vec_norm[2], -1.0, 1.0)))
            self.actual_angles[1] = math.degrees(math.atan2(phys_vec_norm[1], phys_vec_norm[0]))
            self.angle_errors[0] = 0.0
            self.angle_errors[1] = 0.0
            self.total_error = 0.0

        # In a 2D model the plane wave must propagate in-plane: the integer
        # mapping must have a zero component on the invariant axis. This is a
        # hard error rather than a warning because it is also a stability
        # requirement: the 1D DPW scheme is the bulk Yee scheme restricted to
        # the wavevector family (kappa*m_x, kappa*m_y, kappa*m_z); with
        # m[invariant] == 0 that family lies inside the 2D Brillouin zone,
        # for which the (larger) 2D CFL timestep is stable by construction -
        # but a nonzero invariant-axis m samples 3D wavevectors, for which
        # the 2D timestep genuinely can be unstable. (Note c*dt <= ds is NOT
        # the right stability criterion here - 1D neighbour coupling is at
        # strides m_i, not 1 - so no such runtime check is used.)
        if self.mode2d >= 0 and self.m[self.skip_axis] != 0:
            letter = "xyz"[self.skip_axis]
            message = (
                f"Discrete plane wave: in {config.get_model_config().mode} mode the plane "
                f"wave must propagate in-plane: the propagation direction must have a zero "
                f"{letter}-component, but the integer mapping gave m_{letter} = "
                f"{self.m[self.skip_axis]}. (E.g. for a mode invariant in z this requires "
                f"theta = 90 degrees.)"
            )
            logger.error(message)
            raise ValueError(message)

        # Get angles in radians
        self.phi_est_rad = math.radians(self.actual_angles[1])
        self.theta_est_rad = math.radians(self.actual_angles[0])
        self.psi_rad = math.radians(self.psi)

        # The dispersive background setup below needs the source frequency
        # to evaluate the material impedance and propagation speed. Resolve
        # the waveform before that setup, rather than at the end of this
        # method after its first use.
        self.waveform = next(x for x in G.waveforms if x.ID == self.waveformID)

        # The normal is proportional to m / dl. Its norm avoids recovering
        # ds from a nearly zero direction cosine, and is invariant to signs.
        self.max_m = int(np.max(np.abs(self.m[:3].astype(np.int64))))
        if not 0 < self.max_m <= np.iinfo(np.int32).max:
            raise ValueError("Discrete plane wave: invalid integer stride")
        self.m[3] = self.max_m
        spacing = np.array([G.dx, G.dy, G.dz])
        if self.axial:
            self.ds = spacing[np.argmax(self.m[:3])]
        else:
            self.ds = 1.0 / np.linalg.norm(self.m[:3] / spacing)
        domain_size = np.asarray(getattr(G, "global_size", (G.nx, G.ny, G.nz)), dtype=np.int32)

        # 1D-grid termination (see resolve_dpw_termination). The layer has
        # N_T = sum|m_i| * N 1D cells, i.e. physical thickness N sum k_i dx_i,
        # which depends only on the propagation direction.
        term = resolve_dpw_termination(self.termination_options)
        self.termination = term["termination"]
        self.pml_cells = term["pml_cells"]
        self.pml_order = term["pml_order"]
        self.pml_r0_db = term["pml_r0_db"]
        if self.termination == "extended":
            # Each 1D step moves information at most max|m_i| cells in either
            # direction, so a reflection from an end D cells beyond the TF/SF
            # span returns after >= 2D/max|m_i| steps. D >= max|m_i| (Nt + 1)/2
            # (+ margin) keeps every reflection out of the run.
            self.pml_length = int(
                math.ceil(self.max_m * (int(G.iterations) + 1) / 2) + 4 * self.max_m
            )
        else:
            self.pml_length = int(np.sum(np.abs(self.m[:3]))) * self.pml_cells
        if self.axial == 0:
            self._configure_homogeneous_line(domain_size)
        # Total length of the 1D grid for axial propagation case where a two-sided PML is used
        else:
            buffercells = self.buffercells_axial
            self.length = (
                np.abs(self.m[0]) * (domain_size[0] + 1)
                + np.abs(self.m[1]) * (domain_size[1] + 1)
                + np.abs(self.m[2]) * (domain_size[2] + 1)
                + 2 * self.pml_length
                + buffercells
            )
            self.origin_axial = self.pml_length + buffercells
            # The source grid is read only at origin_axial (injection at
            # origin_axial - 2 for H, - 1 for E). Its hard source is placed a
            # fixed distance before that point - the distance of the original
            # 20-cell layout - so the incident arrival time does not depend on
            # the termination (thickness or 'extended' mode). Cells below the
            # source offset are never updated.
            legacy_distance = 20 * int(np.sum(np.abs(self.m[:3]))) + buffercells
            self.source_offset_axial = max(0, self.origin_axial - legacy_distance)
            if self.origin_axial < legacy_distance:
                logger.warning(
                    f"Discrete plane wave: a 1D termination thinner than 20 cells "
                    f"moves the axial incident wave {legacy_distance - self.origin_axial} "
                    f"1D cells earlier than the default layout. Use pml_cells >= 20 "
                    f"when the arrival time matters."
                )

            # The separate axial source line has a common start for E and H.
            self.source_offsets_e = np.full(3, self.source_offset_axial, dtype=np.int32)
            self.source_offsets_h = self.source_offsets_e

        self._configure_tfsf_partition(G)

        # Setup an DPW grid ID array for accessing material IDs of the main grid for axial propagation problems only
        # Allocate memory for the 1D fields
        self.E_fields = np.zeros(
            (3, self.length),
            order="C",
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        self.H_fields = np.zeros(
            (3, self.length),
            order="C",
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        # Allocate memory for the 1D source fields for axial propagation case
        if self.axial != 0:
            self.E_fields_s = np.zeros(
                (3, self.length),
                order="C",
                dtype=config.sim_config.dtypes["float_or_double"],
            )
            self.H_fields_s = np.zeros(
                (3, self.length),
                order="C",
                dtype=config.sim_config.dtypes["float_or_double"],
            )

        # Allocate memory for the 1D DPW PML integrals
        # Izjxy means correcting an E_z field due to a H_x field variation in y derivative direction array position 0
        # Izjyx means correcting an E_z field due to a H_y field variation in x derivative direction array position 1
        # Izmxy means correcting an H_z field due to an E_x field variation in y derivative direction array position 2
        # Izmyx means correcting an H_z field due to an E_y field variation in x derivative direction array position 3
        self.Iz = np.zeros(
            (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
        )

        # Allocate memory for the 1D DPW PML integrals for axial propagation case
        if self.axial != 0:
            self.Iz_s = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )
            self.Iz0 = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )

        # Iyjxz means correcting an E_y field due to a H_x field variation in z derivative direction array position 0
        # Iyjzx means correcting an E_y field due to a H_z field variation in x derivative direction array position 1
        # Iymxz means correcting an H_y field due to an E_x field variation in z derivative direction array position 2
        # Iymzx means correcting an H_y field due to an E_z field variation in x derivative direction array position 3
        self.Iy = np.zeros(
            (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
        )

        # Allocate memory for the 1D DPW PML integrals for axial propagation case
        if self.axial != 0:
            self.Iy_s = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )
            self.Iy0 = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )

        # Ixjyz means correcting an E_x field due to a H_y field variation in z derivative direction array position 0
        # Ixjzy means correcting an E_x field due to a H_z field variation in y derivative direction array position 1
        # Ixmyz means correcting an H_x field due to an E_y field variation in z derivative direction array position 2
        # Ixmzy means correcting an H_x field due to an E_z field variation in y derivative direction array position 3
        self.Ix = np.zeros(
            (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
        )

        # Allocate memory for the 1D DPW PML integrals for axial propagation case
        if self.axial != 0:
            self.Ix_s = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )
            self.Ix0 = np.zeros(
                (4, self.pml_length), order="C", dtype=config.sim_config.dtypes["float_or_double"]
            )

        # When no grid IDs are used Get the background material object with the matching ID and add it to the PlaneWave object
        if self.axial == 0:
            self.material = next((x for x in G.materials if x.ID == self.materialID), None)

            # A homogeneous DPW can use any electric dispersion supported by
            # the main grid. The real part of eps_r at the waveform centre
            # frequency sets the reference speed and impedance; the complete
            # time-domain response is evolved by the auxiliary pole state.
            if getattr(self.material, "poles", 0) > 0:
                self.dispersive = True
                material_er = np.real(self.material.calculate_er(self.waveform.freq))
                self.materialZ = math.sqrt(config.m0 * self.material.mr / (config.e0 * material_er))
                self.speed = config.c / math.sqrt(material_er * self.material.mr)
                self.max_poles = self.material.poles
            else:
                self.materialZ = math.sqrt(
                    config.m0 * self.material.mr / (config.e0 * self.material.er)
                )  # Impedance in the material
                self.speed = config.c / math.sqrt(
                    self.material.er * self.material.mr
                )  # Speed in the material

            # Calculate the projections for sourcing the electric and magnetic fields
            # using double precision for better accuracy

            self.projections[0] = math.cos(self.psi_rad) * math.sin(self.phi_est_rad) - math.sin(
                self.psi_rad
            ) * math.cos(self.theta_est_rad) * math.cos(self.phi_est_rad)
            if abs(self.projections[0]) <= 1e-15:
                self.projections[0] = 0

            self.projections[1] = -math.cos(self.psi_rad) * math.cos(self.phi_est_rad) - math.sin(
                self.psi_rad
            ) * math.cos(self.theta_est_rad) * math.sin(self.phi_est_rad)
            if abs(self.projections[1]) <= 1e-15:
                self.projections[1] = 0

            self.projections[2] = math.sin(self.psi_rad) * math.sin(self.theta_est_rad)
            if abs(self.projections[2]) <= 1e-15:
                self.projections[2] = 0

            self.projections[3] = (
                math.sin(self.psi_rad) * math.sin(self.phi_est_rad)
                + math.cos(self.psi_rad) * math.cos(self.theta_est_rad) * math.cos(self.phi_est_rad)
            ) / self.materialZ
            if abs(self.projections[3]) <= 1e-15:
                self.projections[3] = 0

            self.projections[4] = (
                -math.sin(self.psi_rad) * math.cos(self.phi_est_rad)
                + math.cos(self.psi_rad) * math.cos(self.theta_est_rad) * math.sin(self.phi_est_rad)
            ) / self.materialZ
            if abs(self.projections[4]) <= 1e-15:
                self.projections[4] = 0

            self.projections[5] = (
                -math.cos(self.psi_rad) * math.sin(self.theta_est_rad)
            ) / self.materialZ
            if abs(self.projections[5]) <= 1e-15:
                self.projections[5] = 0

            # Axial mode computes its projections later, in grid_init()
            # (they need the grid-sampled background material) - it runs
            # this same validation there instead.
            self._validate_2d_projections()

        if self.axial == 0:
            self._get_pml_parameters(G)

    def _configure_tfsf_partition(self, G):
        """Create rank-local TFSF coordinates while retaining global metadata.

        Every MPI rank evolves the same small auxiliary 1-D DPW. Only TFSF
        corrections whose target Yee component is owned by that rank are
        applied; halo exchange then supplies the neighbouring copies. This
        avoids per-timestep communication of the auxiliary wave.
        """

        if hasattr(G, "global_size"):
            offset = np.asarray(G.lower_extent, dtype=np.int32)
            self.tfsf_origin = np.asarray(self.origin - offset, dtype=np.int32)
            self.tfsf_corners = np.asarray(self.corners, dtype=np.int32).copy()
            self.tfsf_corners[:3] -= offset
            self.tfsf_corners[3:] -= offset
            self.tfsf_owned_lower = np.asarray(G.negative_halo_offset, dtype=np.int32)
            self.tfsf_owned_upper = np.asarray(G.size, dtype=np.int32)
        else:
            self.tfsf_origin = np.asarray(self.origin, dtype=np.int32).copy()
            self.tfsf_corners = np.asarray(self.corners, dtype=np.int32).copy()
            self.tfsf_owned_lower = np.zeros(3, dtype=np.int32)
            self.tfsf_owned_upper = np.asarray((G.nx + 1, G.ny + 1, G.nz + 1), dtype=np.int32)

    def _validate_2d_projections(self):
        """Validates the polarisation of the plane wave against the active 2D
        mode (no-op in 3D).

        In a 2D model the structurally-dead field components must carry no
        incident-wave amplitude, or the TFSF corrections would try to excite
        components the bulk 2D kernels never update. Since the projections
        are already clamped to exactly 0 below 1e-15, this is an exact-zero
        operational check on the dead set - covering angles, vector and
        axial modes with one rule, rather than a closed-form psi condition
        (which depends on theta/phi for a general invariant axis):

        - TM (E along the invariant axis only): the two in-plane E
          projections and the invariant-axis H projection must be 0.
        - TE (E in-plane only): the invariant-axis E projection and the two
          in-plane H projections must be 0.
        """
        if self.mode2d < 0:
            return

        a = self.skip_axis
        t1, t2 = [ax for ax in (0, 1, 2) if ax != a]
        names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

        if self.is_TM:
            dead = [t1, t2, 3 + a]
            hint = "for a mode invariant in z, TM requires psi = 90 or 270 degrees"
        else:
            dead = [a, 3 + t1, 3 + t2]
            hint = "for a mode invariant in z, TE requires psi = 0 or 180 degrees"

        nonzero = [
            f"{names[c]} = {self.projections[c]:g}" for c in dead if self.projections[c] != 0
        ]
        if nonzero:
            message = (
                f"Discrete plane wave: in {config.get_model_config().mode} mode the "
                f"polarisation must not excite the structurally-dead field components, "
                f"but the following incident-field projections are nonzero: "
                f"{', '.join(nonzero)}. Adjust psi ({hint})."
            )
            logger.error(message)
            raise ValueError(message)

        live = [c for c in range(6) if c not in dead]
        if all(self.projections[c] == 0 for c in live):
            message = (
                "Discrete plane wave: all live-component field projections are zero - "
                "the plane wave would inject nothing. Check theta/phi/psi."
            )
            logger.error(message)
            raise ValueError(message)

    def grid_init(self, G):
        # A vector/angle DPW assumes a homogeneous background. Objects fully
        # inside the box are allowed, but an active correction node that uses
        # incompatible electromagnetic properties injects the incident field
        # inconsistently and fails silently. Each MPI rank checks its owned
        # TFSF nodes and the results are combined, so internal rank seams are
        # never treated as physical boundaries.
        if self.axial == 0:
            validate_plane_wave_tfsf_background(
                G,
                self.tfsf_corners,
                self.tfsf_owned_lower,
                self.tfsf_owned_upper,
                self.material,
                self.projections,
                self.skip_axis,
                comm=getattr(G, "comm", None),
            )

        # Initialize the ID array for axial propagation problems only extending accordingly for the two PML regions
        if self.axial != 0:
            self.ID = np.zeros((6, self.length), dtype=np.uint32)  # 6 for the 6 field components

            # Copy the layered material profile out of G.ID along the
            # propagation axis, sampling at self.transverse_pos on the two
            # transverse axes - an arbitrary interior column in 3D (the
            # layered-model assumption makes the choice arbitrary), and the
            # mode's live layer on the invariant axis in 2D (see __init__).
            # Dead components in 2D sample wall-forced pec/pmc rows, which
            # is harmless AND desirable: their 1D field arrays are
            # identically zero (zero projections + m[invariant] == 0), so
            # those coefficient rows never multiply nonzero data, and a
            # zero (pec) row additionally pins them at zero against
            # roundoff.
            prop = self.axial - 1  # 0/1/2 = x/y/z
            n_prop = int(getattr(G, "global_size", (G.nx, G.ny, G.nz))[prop])

            if hasattr(G, "global_size"):
                self._build_mpi_axial_profile(G, prop, n_prop)
                sampled_dispersive_materials = None
            else:
                pos = list(self.transverse_pos)

                def _gid(component, prop_idx):
                    pos[prop] = prop_idx
                    return G.ID[(component, *pos)]

                for c in range(6):
                    # Leading 1D buffer/PML region: extend the first grid cell's profile
                    for idx in range(self.origin_axial + 1):
                        self.ID[c, idx] = _gid(c, 1)
                    # Main grid profile
                    for idx in range(self.origin_axial + 1, n_prop + self.origin_axial):
                        self.ID[c, idx] = _gid(c, idx - self.origin_axial)
                    # Trailing 1D PML region: extend the last grid cell's profile
                    for idx in range(n_prop + self.origin_axial, self.length):
                        self.ID[c, idx] = _gid(c, n_prop - 1)

                sampled_material_ids = set(np.unique(self.ID))
                sampled_dispersive_materials = [
                    material
                    for material in G.materials
                    if material.numID in sampled_material_ids and getattr(material, "poles", 0) > 0
                ]
                self.axial_updatecoeffsE = G.updatecoeffsE
                self.axial_updatecoeffsH = G.updatecoeffsH
                self.axial_updatecoeffsdispersive = getattr(G, "updatecoeffsdispersive", None)

            # Get the background material near the origin (used for the
            # speed and impedance of the DPW) and near the far PML (used
            # for the PML parameters). Sampled from G.solid - the
            # cell-centred material array - rather than G.ID: solid is
            # never wall-forced by the 2D framework (the tm*/te* forcing
            # touches only ID), needs no field-component-row choice, and is
            # immune to dielectric-smoothed compound rows at layer
            # interfaces. The background at these positions is homogeneous
            # by the plane wave's own assumption, so the cell-centred value
            # is the right one. transverse_pos is valid for solid's
            # cell-centred extents too: a TM invariant axis is 1 cell
            # (index 0) and a TE one is 2 cells (index 1, the live
            # interior layer).
            if not hasattr(G, "global_size"):
                pos_solid = list(self.transverse_pos)

                pos_solid[prop] = 2
                self.material = next(
                    (x for x in G.materials if x.numID == G.solid[tuple(pos_solid)]), None
                )

                pos_solid[prop] = n_prop - 2
                self.materialPML = next(
                    (x for x in G.materials if x.numID == G.solid[tuple(pos_solid)]), None
                )

            # Reference material properties for the source-side auxiliary
            # grid. All Debye, Lorentz, and Drude pole dynamics are handled
            # by the same recurrence as the main grid below.
            if getattr(self.material, "poles", 0) > 0:
                material_er = np.real(self.material.calculate_er(self.waveform.freq))
                self.materialZ = math.sqrt(config.m0 * self.material.mr / (config.e0 * material_er))
                self.speed = config.c / math.sqrt(material_er * self.material.mr)
            else:
                self.materialZ = math.sqrt(
                    config.m0 * self.material.mr / (config.e0 * self.material.er)
                )  # Impedance in the material
                self.speed = config.c / math.sqrt(
                    self.material.er * self.material.mr
                )  # Speed in the material

            # Set the material ID of the PML region at origin as the same as the material next to the grid origin
            self.materialPML0 = self.material
            self.materialPML0Z = self.materialZ
            self.PML0speed = self.speed

            # Reference properties at the far-side DPW PML.
            if getattr(self.materialPML, "poles", 0) > 0:
                material_pml_er = np.real(self.materialPML.calculate_er(self.waveform.freq))
                self.materialPMLZ = math.sqrt(
                    config.m0 * self.materialPML.mr / (config.e0 * material_pml_er)
                )
                self.PMLspeed = config.c / math.sqrt(material_pml_er * self.materialPML.mr)
            else:
                self.materialPMLZ = math.sqrt(
                    config.m0 * self.materialPML.mr / (config.e0 * self.materialPML.er)
                )  # Impedance in the material
                self.PMLspeed = config.c / math.sqrt(
                    self.materialPML.er * self.materialPML.mr
                )  # Speed in the material

            if sampled_dispersive_materials is not None:
                self.dispersive = bool(sampled_dispersive_materials)
                self.max_poles = max(
                    (material.poles for material in sampled_dispersive_materials),
                    default=0,
                )

            # Calculate the projections for sourcing the electric and magnetic fields
            # using double precision for better accuracy

            self.projections[0] = math.cos(self.psi_rad) * math.sin(self.phi_est_rad) - math.sin(
                self.psi_rad
            ) * math.cos(self.theta_est_rad) * math.cos(self.phi_est_rad)
            if abs(self.projections[0]) <= 1e-15:
                self.projections[0] = 0

            self.projections[1] = -math.cos(self.psi_rad) * math.cos(self.phi_est_rad) - math.sin(
                self.psi_rad
            ) * math.cos(self.theta_est_rad) * math.sin(self.phi_est_rad)
            if abs(self.projections[1]) <= 1e-15:
                self.projections[1] = 0

            self.projections[2] = math.sin(self.psi_rad) * math.sin(self.theta_est_rad)
            if abs(self.projections[2]) <= 1e-15:
                self.projections[2] = 0

            self.projections[3] = (
                math.sin(self.psi_rad) * math.sin(self.phi_est_rad)
                + math.cos(self.psi_rad) * math.cos(self.theta_est_rad) * math.cos(self.phi_est_rad)
            ) / self.materialZ
            if abs(self.projections[3]) <= 1e-15:
                self.projections[3] = 0

            self.projections[4] = (
                -math.sin(self.psi_rad) * math.cos(self.phi_est_rad)
                + math.cos(self.psi_rad) * math.cos(self.theta_est_rad) * math.sin(self.phi_est_rad)
            ) / self.materialZ
            if abs(self.projections[4]) <= 1e-15:
                self.projections[4] = 0

            self.projections[5] = (
                -math.cos(self.psi_rad) * math.sin(self.theta_est_rad)
            ) / self.materialZ
            if abs(self.projections[5]) <= 1e-15:
                self.projections[5] = 0

            self._validate_2d_projections()

            self._get_pml_parameters(G)

            logger.info(
                f"Discrete Plane Wave has been initialized "
                + f"with field projections (Ex, Ey, Ez, Hx, Hy, Hz) = ({self.projections[0]:.4f}, {self.projections[1]:.4f}, {self.projections[2]:.4f}, {self.projections[3]:.4f}, {self.projections[4]:.4f}, {self.projections[5]:.4f})"
                + f" , grid origin = ({self.origin[0]}, {self.origin[1]}, {self.origin[2]})"
                + f" and 1D vector length = {self.length} cells."
            )

        # Allocate the DPW auxiliary state after the owning grid's dispersive
        # dtype has been resolved. Debye-only models use real storage;
        # Lorentz/Drude models use complex storage, exactly as the main grid.
        if self.dispersive:
            dispersive_dtype = G.dispersivedtype
            state_shape = (self.max_poles, self.length)
            self.Px = np.zeros(state_shape, order="C", dtype=dispersive_dtype)
            self.Py = np.zeros(state_shape, order="C", dtype=dispersive_dtype)
            self.Pz = np.zeros(state_shape, order="C", dtype=dispersive_dtype)
            if self.axial != 0:
                self.Px_s = np.zeros(state_shape, order="C", dtype=dispersive_dtype)
                self.Py_s = np.zeros(state_shape, order="C", dtype=dispersive_dtype)
                self.Pz_s = np.zeros(state_shape, order="C", dtype=dispersive_dtype)

    def _build_mpi_axial_profile(self, G, prop, n_prop):
        """Assemble an axial DPW coefficient profile on every MPI rank.

        Compound material numeric IDs are local to a rank. Therefore the
        profile communicates the actual update-coefficient rows and remaps
        them to a compact DPW-local table, rather than communicating IDs that
        could address a different material on another rank. This collective
        is performed once during model construction; the 1-D time stepping is
        then completely local and replicated.
        """

        local_records = {}
        transverse = np.asarray(self.transverse_pos, dtype=np.int32)
        has_dispersion = hasattr(G, "updatecoeffsdispersive")

        for prop_idx in range(1, n_prop):
            global_pos = transverse.copy()
            global_pos[prop] = prop_idx
            local_pos = G.global_to_local_coordinate(global_pos)
            if not G.within_bounds(local_pos):
                continue

            for component in range(6):
                material_numid = int(G.ID[(component, *local_pos)])
                material = next(item for item in G.materials if item.numID == material_numid)
                local_records[("profile", component, prop_idx)] = (
                    np.asarray(G.updatecoeffsE[material_numid]).copy(),
                    np.asarray(G.updatecoeffsH[material_numid]).copy(),
                    (
                        np.asarray(G.updatecoeffsdispersive[material_numid]).copy()
                        if has_dispersion
                        else None
                    ),
                    int(getattr(material, "poles", 0)),
                )

        for label, prop_idx in (("source", 2), ("far_pml", n_prop - 2)):
            global_pos = transverse.copy()
            global_pos[prop] = prop_idx
            local_pos = G.global_to_local_coordinate(global_pos)
            if G.within_bounds(local_pos):
                material_numid = int(G.solid[tuple(local_pos)])
                local_records[("material", label)] = next(
                    item for item in G.materials if item.numID == material_numid
                )

        records = {}
        for rank_records in G.comm.allgather(local_records):
            for key, value in rank_records.items():
                if key in records:
                    raise RuntimeError(f"Axial DPW profile coordinate {key} has multiple owners.")
                records[key] = value

        expected = 6 * (n_prop - 1)
        actual = sum(key[0] == "profile" for key in records)
        if actual != expected:
            raise RuntimeError(
                f"Axial DPW profile is incomplete: received {actual} of {expected} "
                "component samples."
            )

        table_size = 6 * n_prop
        self.axial_updatecoeffsE = np.zeros(
            (table_size, G.updatecoeffsE.shape[1]), dtype=G.updatecoeffsE.dtype
        )
        self.axial_updatecoeffsH = np.zeros(
            (table_size, G.updatecoeffsH.shape[1]), dtype=G.updatecoeffsH.dtype
        )
        dispersive_rows = [
            value[2]
            for key, value in records.items()
            if key[0] == "profile" and value[2] is not None
        ]
        max_dispersive_coeffs = max((row.size for row in dispersive_rows), default=0)
        if max_dispersive_coeffs % 3:
            raise RuntimeError(
                "Axial DPW dispersive coefficient rows must contain three values per pole."
            )
        if max_dispersive_coeffs:
            self.axial_updatecoeffsdispersive = np.zeros(
                (table_size, max_dispersive_coeffs),
                dtype=G.dispersivedtype,
            )
        else:
            self.axial_updatecoeffsdispersive = None

        max_poles = 0
        for component in range(6):
            for prop_idx in range(1, n_prop):
                compact_id = component * n_prop + prop_idx
                coeffs_e, coeffs_h, coeffs_d, poles = records[("profile", component, prop_idx)]
                self.axial_updatecoeffsE[compact_id] = coeffs_e
                self.axial_updatecoeffsH[compact_id] = coeffs_h
                if coeffs_d is not None:
                    self.axial_updatecoeffsdispersive[compact_id, : coeffs_d.size] = coeffs_d
                max_poles = max(max_poles, poles)

            first_id = component * n_prop + 1
            last_id = component * n_prop + n_prop - 1
            self.ID[component, : self.origin_axial + 1] = first_id
            for aux_idx in range(self.origin_axial + 1, n_prop + self.origin_axial):
                self.ID[component, aux_idx] = component * n_prop + aux_idx - self.origin_axial
            self.ID[component, n_prop + self.origin_axial :] = last_id

        self.material = records[("material", "source")]
        self.materialPML = records[("material", "far_pml")]
        self.max_poles = max(max_poles, max_dispersive_coeffs // 3)
        self.dispersive = self.max_poles > 0

    def calculate_waveform_values(self, G, cythonize=True):
        """Calculates all waveform values for source for duration of simulation.

        Args:
            G: FDTDGrid class describing a grid in a model.
        """

        # Waveform values for sources that need to be calculated on whole timesteps
        self.waveformvalues_wholedt = np.zeros(
            (G.iterations + 1, 3, self.m[3]),
            dtype=config.sim_config.dtypes["float_or_double"],
        )

        # Waveform values for sources that need to be calculated on half timesteps
        self.waveformvalues_halfdt = np.zeros(
            (G.iterations + 1, 3, self.m[3]),
            dtype=config.sim_config.dtypes["float_or_double"],
        )

        # validate() exists only on Waveform.
        if isinstance(self.waveform, Waveform):
            self.waveform.validate()

        # waveform = next(x for x in G.waveforms if x.ID == self.waveformID)
        if cythonize and self.waveform.type != "user":
            calculate1DWaveformValues(
                self.waveformvalues_wholedt,
                self.waveformvalues_halfdt,
                G.iterations,
                self.m,
                G.dt,
                self.ds,
                self.speed,
                self.start,
                self.stop,
                self.waveform.freq,
                self.waveform.type.encode("UTF-8"),
            )
            self.waveformvalues_wholedt *= self.waveform.amp
            self.waveformvalues_halfdt *= self.waveform.amp
        else:
            for dimension in range(3):
                for iteration in range(G.iterations + 1):
                    for r in range(self.m[3]):
                        time1 = (
                            G.dt * (iteration + 0.5)
                            - (
                                r
                                + (
                                    np.abs(self.m[(dimension + 1) % 3])
                                    + np.abs(self.m[(dimension + 2) % 3])
                                )
                                * 0.5
                            )
                            * self.ds
                            / self.speed
                        )
                        if time1 >= self.start and time1 <= self.stop:
                            # Magnetic fields at half time steps
                            # Set the time of the waveform evaluation to account for any
                            # delay in the start
                            time1 -= self.start
                            self.waveformvalues_halfdt[
                                iteration, dimension, r
                            ] = self.waveform.calculate_value(time1, G.dt)

                    for r in range(self.m[3]):
                        time2 = (
                            G.dt * (iteration)
                            - (r + np.abs(self.m[dimension]) * 0.5) * self.ds / self.speed
                        )
                        if time2 >= self.start and time2 <= self.stop:
                            # Electric fields at whole time steps
                            # Set the time of the waveform evaluation to account for any
                            # delay in the start
                            time2 -= self.start
                            self.waveformvalues_wholedt[
                                iteration, dimension, r
                            ] = self.waveform.calculate_value(time2, G.dt)

    def update_plane_wave_magnetic(
        self,
        nthreads,
        updatecoeffsE,
        updatecoeffsH,
        Ex,
        Ey,
        Ez,
        Hx,
        Hy,
        Hz,
        iteration,
        G,
        cythonize=True,
        precompute=True,
    ):
        if self.axial != 0:
            updatePlaneWave_magnetic_axial(
                self.length,
                self.pml_length,
                nthreads,
                self.skip_axis,
                self.origin_axial,
                self.source_offset_axial,
                self.H_fields,
                self.E_fields,
                self.H_fields_s,
                self.E_fields_s,
                self.Ix,
                self.Iy,
                self.Iz,
                self.Ix0,
                self.Iy0,
                self.Iz0,
                self.Ix_s,
                self.Iy_s,
                self.Iz_s,
                updatecoeffsE[:, :],
                updatecoeffsH[:, :],
                self.axial_updatecoeffsH,
                self.ID,
                G.ID,
                self.pml_rex,
                self.pml_rey,
                self.pml_rez,
                self.pml_rhx,
                self.pml_rhy,
                self.pml_rhz,
                self.pml_rex0,
                self.pml_rey0,
                self.pml_rez0,
                self.pml_rhx0,
                self.pml_rhy0,
                self.pml_rhz0,
                Ex,
                Ey,
                Ez,
                Hx,
                Hy,
                Hz,
                self.projections,
                self.waveformvalues_wholedt[:, :, :],
                self.waveformvalues_halfdt[:, :, :],
                self.m,
                self.tfsf_origin,
                self.tfsf_corners,
                self.tfsf_owned_lower,
                self.tfsf_owned_upper,
                precompute,
                iteration,
                G.dt,
                G.dx,
                G.dy,
                G.dz,
                self.ds,
                self.speed,
                self.start,
                self.stop,
                self.waveform.freq,
                self.waveform.type.encode("UTF-8"),
            )

        else:
            if cythonize:
                updatePlaneWave_magnetic(
                    self.length,
                    self.pml_length,
                    nthreads,
                    self.skip_axis,
                    self.H_fields,
                    self.E_fields,
                    self.Ix,
                    self.Iy,
                    self.Iz,
                    updatecoeffsE[self.material.numID, :],
                    updatecoeffsH[self.material.numID, :],
                    self.pml_rex,
                    self.pml_rey,
                    self.pml_rez,
                    self.pml_rhx,
                    self.pml_rhy,
                    self.pml_rhz,
                    Ex,
                    Ey,
                    Ez,
                    Hx,
                    Hy,
                    Hz,
                    self.projections,
                    self.waveformvalues_wholedt[:, :, :],
                    self.waveformvalues_halfdt[:, :, :],
                    self.m,
                    self.tfsf_origin,
                    self.tfsf_corners,
                    self.tfsf_owned_lower,
                    self.tfsf_owned_upper,
                    precompute,
                    iteration,
                    G.dt,
                    G.dx,
                    G.dy,
                    G.dz,
                    self.ds,
                    self.speed,
                    self.start,
                    self.stop,
                    self.waveform.freq,
                    self.waveform.type.encode("UTF-8"),
                    self.source_offsets_h,
                )
            else:
                self.update_magnetic_field_1D(G, iteration, precompute)
                self.apply_TFSF_conditions_magnetic(G)

    def update_plane_wave_electric(
        self,
        nthreads,
        updatecoeffsE,
        updatecoeffsH,
        Ex,
        Ey,
        Ez,
        Hx,
        Hy,
        Hz,
        iteration,
        G,
        cythonize=True,
        precompute=True,
    ):
        if self.axial != 0:
            updatePlaneWave_electric_axial(
                self.length,
                self.pml_length,
                nthreads,
                self.skip_axis,
                self.origin_axial,
                self.source_offset_axial,
                self.H_fields,
                self.E_fields,
                self.H_fields_s,
                self.E_fields_s,
                self.Ix,
                self.Iy,
                self.Iz,
                self.Ix0,
                self.Iy0,
                self.Iz0,
                self.Ix_s,
                self.Iy_s,
                self.Iz_s,
                updatecoeffsE[:, :],
                updatecoeffsH[:, :],
                self.axial_updatecoeffsE,
                self.ID,
                G.ID,
                self.pml_rex,
                self.pml_rey,
                self.pml_rez,
                self.pml_rhx,
                self.pml_rhy,
                self.pml_rhz,
                self.pml_rex0,
                self.pml_rey0,
                self.pml_rez0,
                self.pml_rhx0,
                self.pml_rhy0,
                self.pml_rhz0,
                Ex,
                Ey,
                Ez,
                Hx,
                Hy,
                Hz,
                self.projections,
                self.waveformvalues_wholedt[:, :, :],
                self.waveformvalues_halfdt[:, :, :],
                self.m,
                self.tfsf_origin,
                self.tfsf_corners,
                self.tfsf_owned_lower,
                self.tfsf_owned_upper,
                precompute,
                iteration,
                G.dt,
                G.dx,
                G.dy,
                G.dz,
                self.ds,
                self.speed,
                self.start,
                self.stop,
                self.waveform.freq,
                self.waveform.type.encode("UTF-8"),
            )

        else:
            if cythonize:
                updatePlaneWave_electric(
                    self.length,
                    self.pml_length,
                    nthreads,
                    self.skip_axis,
                    self.H_fields,
                    self.E_fields,
                    self.Ix,
                    self.Iy,
                    self.Iz,
                    updatecoeffsE[self.material.numID, :],
                    updatecoeffsH[self.material.numID, :],
                    self.pml_rex,
                    self.pml_rey,
                    self.pml_rez,
                    self.pml_rhx,
                    self.pml_rhy,
                    self.pml_rhz,
                    Ex,
                    Ey,
                    Ez,
                    Hx,
                    Hy,
                    Hz,
                    self.projections,
                    self.waveformvalues_wholedt[:, :, :],
                    self.waveformvalues_halfdt[:, :, :],
                    self.m,
                    self.tfsf_origin,
                    self.tfsf_corners,
                    self.tfsf_owned_lower,
                    self.tfsf_owned_upper,
                    precompute,
                    iteration,
                    G.dt,
                    G.dx,
                    G.dy,
                    G.dz,
                    self.ds,
                    self.speed,
                    self.start,
                    self.stop,
                    self.waveform.freq,
                    self.waveform.type.encode("UTF-8"),
                    self.source_offsets_e,
                )
            else:
                self.update_electric_field_1D(G, iteration, precompute)
                self.apply_TFSF_conditions_electric(G)

    def update_plane_wave_electric_dispersive(
        self,
        nthreads,
        updatecoeffsE,
        updatecoeffsH,
        updatecoeffsdispersive,
        Ex,
        Ey,
        Ez,
        Hx,
        Hy,
        Hz,
        iteration,
        G,
        cythonize=True,
        precompute=True,
    ):
        if self.axial != 0:
            updatePlaneWave_electric_dispersive_axial(
                self.length,
                self.pml_length,
                nthreads,
                self.skip_axis,
                self.origin_axial,
                self.source_offset_axial,
                self.H_fields,
                self.E_fields,
                self.H_fields_s,
                self.E_fields_s,
                self.Px,
                self.Py,
                self.Pz,
                self.Px_s,
                self.Py_s,
                self.Pz_s,
                self.Ix,
                self.Iy,
                self.Iz,
                self.Ix0,
                self.Iy0,
                self.Iz0,
                self.Ix_s,
                self.Iy_s,
                self.Iz_s,
                updatecoeffsE[:, :],
                updatecoeffsH[:, :],
                updatecoeffsdispersive[:, :],
                self.axial_updatecoeffsE,
                self.axial_updatecoeffsdispersive,
                self.ID,
                G.ID,
                self.max_poles,
                self.pml_rex,
                self.pml_rey,
                self.pml_rez,
                self.pml_rhx,
                self.pml_rhy,
                self.pml_rhz,
                self.pml_rex0,
                self.pml_rey0,
                self.pml_rez0,
                self.pml_rhx0,
                self.pml_rhy0,
                self.pml_rhz0,
                Ex,
                Ey,
                Ez,
                Hx,
                Hy,
                Hz,
                self.projections,
                self.waveformvalues_wholedt[:, :, :],
                self.waveformvalues_halfdt[:, :, :],
                self.m,
                self.tfsf_origin,
                self.tfsf_corners,
                self.tfsf_owned_lower,
                self.tfsf_owned_upper,
                precompute,
                iteration,
                G.dt,
                G.dx,
                G.dy,
                G.dz,
                self.ds,
                self.speed,
                self.start,
                self.stop,
                self.waveform.freq,
                self.waveform.type.encode("UTF-8"),
            )

        else:
            if cythonize:
                updatePlaneWave_electric_dispersive(
                    self.length,
                    self.pml_length,
                    nthreads,
                    self.skip_axis,
                    self.H_fields,
                    self.E_fields,
                    self.Px,
                    self.Py,
                    self.Pz,
                    self.Ix,
                    self.Iy,
                    self.Iz,
                    updatecoeffsE[self.material.numID, :],
                    updatecoeffsH[self.material.numID, :],
                    updatecoeffsdispersive[self.material.numID, :],
                    self.max_poles,
                    self.pml_rex,
                    self.pml_rey,
                    self.pml_rez,
                    self.pml_rhx,
                    self.pml_rhy,
                    self.pml_rhz,
                    Ex,
                    Ey,
                    Ez,
                    Hx,
                    Hy,
                    Hz,
                    self.projections,
                    self.waveformvalues_wholedt[:, :, :],
                    self.waveformvalues_halfdt[:, :, :],
                    self.m,
                    self.tfsf_origin,
                    self.tfsf_corners,
                    self.tfsf_owned_lower,
                    self.tfsf_owned_upper,
                    precompute,
                    iteration,
                    G.dt,
                    G.dx,
                    G.dy,
                    G.dz,
                    self.ds,
                    self.speed,
                    self.start,
                    self.stop,
                    self.waveform.freq,
                    self.waveform.type.encode("UTF-8"),
                    self.source_offsets_e,
                )
            else:
                raise NotImplementedError("Cythonized version not available")

    def _prescribe_source_band(self, G, iteration, precompute, *, magnetic):
        """Python reference for the staggered 1D source boundary."""
        if magnetic:
            fields, offsets = self.H_fields, self.source_offsets_h
            projections = self.projections[3:]
            sample = iteration
        else:
            fields, offsets = self.E_fields, self.source_offsets_e
            projections = self.projections[:3]
            sample = iteration + 1

        width = self.m[3]
        for axis, first in enumerate(offsets):
            fields[axis, width:first] = 0
            if precompute:
                history = self.waveformvalues_halfdt if magnetic else self.waveformvalues_wholedt
                fields[axis, first : first + width] = (
                    projections[axis] * history[sample, axis, :width]
                )
            else:
                strides = np.abs(self.m[:3])
                delay = 0.5 * (strides.sum() - strides[axis] if magnetic else strides[axis])
                for r in range(width):
                    t = (iteration + (0.5 if magnetic else 1)) * G.dt - (
                        r + delay
                    ) * self.ds / self.speed
                    value = 0.0
                    if self.start <= t <= self.stop:
                        value = getSource(
                            t - self.start, self.waveform.freq, self.waveform.type.encode(), G.dt
                        )
                    fields[axis, first + r] = projections[axis] * value

    def initialize_magnetic_fields_1D(self, G, iteration, precompute):
        self._prescribe_source_band(G, iteration, precompute, magnetic=True)

    def initialize_electric_fields_1D(self, G, iteration, precompute):
        self._prescribe_source_band(G, iteration, precompute, magnetic=False)

    def update_magnetic_field_1D(self, G, iteration, precompute=True):
        """Updates magnetic fields for the next time step using Equation 8 of
            DOI: 10.1109/LAWP.2009.2016851

        Args:
            n: int stores spatial length of the DPW array so that each length
                grid cell is updated when updateMagneticFields() called.
            H_coefficients: double array stores coefficients of the fields in
                            the update equation for the magnetic field.
            H_fields: double array stores magnetic fields of the DPW until
                        temporal index time.
            E_fields: double array stores electric fields of the DPW until
                        temporal index time.
            time: int time index storing current axis number which would be
                    updated for the H_fields.

        Returns:
            H_fields: double array for magnetic field with the axis entry for
                        the current time added.
        """

        for i in range(3):  # Update each component of magnetic field
            materialH = G.ID[
                3 + i,
                (self.corners[0] + self.corners[3]) // 2,
                (self.corners[1] + self.corners[4]) // 2,
                (self.corners[2] + self.corners[5]) // 2,
            ]
            # Update magnetic field at each spatial index
            for j in range(self.m[-1], self.length - self.m[-1]):
                self.H_fields[i, j] = (
                    G.updatecoeffsH[materialH, 0] * self.H_fields[i, j]
                    + G.updatecoeffsH[materialH, (i + 2) % 3 + 1]
                    * (
                        self.E_fields[(i + 1) % 3, j + self.m[(i + 2) % 3]]
                        - self.E_fields[(i + 1) % 3, j]
                    )
                    - G.updatecoeffsH[materialH, (i + 1) % 3 + 1]
                    * (
                        self.E_fields[(i + 2) % 3, j + self.m[(i + 1) % 3]]
                        - self.E_fields[(i + 2) % 3, j]
                    )
                )  # equation 8 of Tan, Potter paper

        self.initialize_magnetic_fields_1D(G, iteration, precompute)

    def update_electric_field_1D(self, G, iteration, precompute=True):
        """Updates electric fields for the next time step using Equation 9 of
            DOI: 10.1109/LAWP.2009.2016851

        Args:
            n: int stores spatial length of DPW array so that each length grid
                cell is updated when updateMagneticFields() is called.
            E_coefficients: double array stores coefficients of the fields in
                            the update equation for the electric field.
            H_fields: double array stores magnetic fields of the DPW until
                        temporal index time.
            E_fields: double array stores electric fields of the DPW until
                        temporal index time.
            time: int time index storing current axis number which would be
                    updated for the E_fields.

        Returns:
            E_fields: double array for electric field with the axis entry for
                        the current time added.

        """
        for i in range(3):  # Update each component of electric field
            materialE = G.ID[
                i,
                (self.corners[0] + self.corners[3]) // 2,
                (self.corners[1] + self.corners[4]) // 2,
                (self.corners[2] + self.corners[5]) // 2,
            ]
            # Update electric field at each spatial index
            for j in range(self.m[-1], self.length - self.m[-1]):
                # Each metric coefficient follows the derivative axis, not
                # the magnetic-field component (matching the Cython curl).
                self.E_fields[i, j] = (
                    G.updatecoeffsE[materialE, 0] * self.E_fields[i, j]
                    + G.updatecoeffsE[materialE, (i + 1) % 3 + 1]
                    * (
                        self.H_fields[(i + 2) % 3, j]
                        - self.H_fields[(i + 2) % 3, j - self.m[(i + 1) % 3]]
                    )
                    - G.updatecoeffsE[materialE, (i + 2) % 3 + 1]
                    * (
                        self.H_fields[(i + 1) % 3, j]
                        - self.H_fields[(i + 1) % 3, j - self.m[(i + 2) % 3]]
                    )
                )  # equation 9 of Tan, Potter paper

        self.initialize_electric_fields_1D(G, iteration, precompute)

    def getField(self, i, j, k, array, m, origin, component):
        return array[
            component, np.dot(m[:-1], np.array([i - origin[0], j - origin[1], k - origin[2]]))
        ]

    def apply_TFSF_conditions_magnetic(self, G):
        if self.skip_axis != 0:
            # **** constant x faces -- scattered-field nodes ****
            i = self.corners[0]
            for j in range(self.corners[1], self.corners[4] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Hy at firstX-1/2 by subtracting Ez_inc
                    G.Hy[i - 1, j, k] -= G.updatecoeffsH[G.ID[4, i, j, k], 1] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 2
                    )

            for j in range(self.corners[1], self.corners[4]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Hz at firstX-1/2 by adding Ey_inc
                    G.Hz[i - 1, j, k] += G.updatecoeffsH[G.ID[5, i, j, k], 1] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 1
                    )

            i = self.corners[3]
            for j in range(self.corners[1], self.corners[4] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Hy at lastX+1/2 by adding Ez_inc
                    G.Hy[i, j, k] += G.updatecoeffsH[G.ID[4, i, j, k], 1] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 2
                    )

            for j in range(self.corners[1], self.corners[4]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Hz at lastX+1/2 by subtractinging Ey_inc
                    G.Hz[i, j, k] -= G.updatecoeffsH[G.ID[5, i, j, k], 1] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 1
                    )

        if self.skip_axis != 1:
            # **** constant y faces -- scattered-field nodes ****
            j = self.corners[1]
            for i in range(self.corners[0], self.corners[3] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Hx at firstY-1/2 by adding Ez_inc
                    G.Hx[i, j - 1, k] += G.updatecoeffsH[G.ID[3, i, j, k], 2] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 2
                    )

            for i in range(self.corners[0], self.corners[3]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Hz at firstY-1/2 by subtracting Ex_inc
                    G.Hz[i, j - 1, k] -= G.updatecoeffsH[G.ID[5, i, j, k], 2] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 0
                    )

            j = self.corners[4]
            for i in range(self.corners[0], self.corners[3] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Hx at lastY+1/2 by subtracting Ez_inc
                    G.Hx[i, j, k] -= G.updatecoeffsH[G.ID[3, i, j, k], 2] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 2
                    )

            for i in range(self.corners[0], self.corners[3]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Hz at lastY-1/2 by adding Ex_inc
                    G.Hz[i, j, k] += G.updatecoeffsH[G.ID[5, i, j, k], 2] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 0
                    )

        if self.skip_axis != 2:
            # **** constant z faces -- scattered-field nodes ****
            k = self.corners[2]
            for i in range(self.corners[0], self.corners[3]):
                for j in range(self.corners[1], self.corners[4] + 1):
                    # correct Hy at firstZ-1/2 by adding Ex_inc
                    G.Hy[i, j, k - 1] += G.updatecoeffsH[G.ID[4, i, j, k], 3] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3] + 1):
                for j in range(self.corners[1], self.corners[4]):
                    # correct Hx at firstZ-1/2 by subtracting Ey_inc
                    G.Hx[i, j, k - 1] -= G.updatecoeffsH[G.ID[3, i, j, k], 3] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 1
                    )

            k = self.corners[5]
            for i in range(self.corners[0], self.corners[3]):
                for j in range(self.corners[1], self.corners[4] + 1):
                    # correct Hy at firstZ-1/2 by subtracting Ex_inc
                    G.Hy[i, j, k] -= G.updatecoeffsH[G.ID[4, i, j, k], 3] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3] + 1):
                for j in range(self.corners[1], self.corners[4]):
                    # correct Hx at lastZ+1/2 by adding Ey_inc
                    G.Hx[i, j, k] += G.updatecoeffsH[G.ID[3, i, j, k], 3] * self.getField(
                        i, j, k, self.E_fields, self.m, self.origin, 1
                    )

    def apply_TFSF_conditions_electric(self, G):
        if self.skip_axis != 0:
            # **** constant x faces -- total-field nodes ****/
            i = self.corners[0]
            for j in range(self.corners[1], self.corners[4] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Ez at firstX face by subtracting Hy_inc
                    G.Ez[i, j, k] -= G.updatecoeffsE[G.ID[2, i, j, k], 1] * self.getField(
                        i - 1, j, k, self.H_fields, self.m, self.origin, 1
                    )

            for j in range(self.corners[1], self.corners[4]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Ey at firstX face by adding Hz_inc
                    G.Ey[i, j, k] += G.updatecoeffsE[G.ID[1, i, j, k], 1] * self.getField(
                        i - 1, j, k, self.H_fields, self.m, self.origin, 2
                    )

            i = self.corners[3]
            for j in range(self.corners[1], self.corners[4] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Ez at lastX face by adding Hy_inc
                    G.Ez[i, j, k] += G.updatecoeffsE[G.ID[2, i, j, k], 1] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 1
                    )

            i = self.corners[3]
            for j in range(self.corners[1], self.corners[4]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Ey at lastX face by subtracting Hz_inc
                    G.Ey[i, j, k] -= G.updatecoeffsE[G.ID[1, i, j, k], 1] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 2
                    )

        if self.skip_axis != 1:
            # **** constant y faces -- total-field nodes ****/
            j = self.corners[1]
            for i in range(self.corners[0], self.corners[3] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Ez at firstY face by adding Hx_inc
                    G.Ez[i, j, k] += G.updatecoeffsE[G.ID[2, i, j, k], 2] * self.getField(
                        i, j - 1, k, self.H_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Ex at firstY face by subtracting Hz_inc
                    G.Ex[i, j, k] -= G.updatecoeffsE[G.ID[0, i, j, k], 2] * self.getField(
                        i, j - 1, k, self.H_fields, self.m, self.origin, 2
                    )

            j = self.corners[4]
            for i in range(self.corners[0], self.corners[3] + 1):
                for k in range(self.corners[2], self.corners[5]):
                    # correct Ez at lastY face by subtracting Hx_inc
                    G.Ez[i, j, k] -= G.updatecoeffsE[G.ID[2, i, j, k], 2] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3]):
                for k in range(self.corners[2], self.corners[5] + 1):
                    # correct Ex at lastY face by adding Hz_inc
                    G.Ex[i, j, k] += G.updatecoeffsE[G.ID[0, i, j, k], 2] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 2
                    )

        if self.skip_axis != 2:
            # **** constant z faces -- total-field nodes ****/
            k = self.corners[2]
            for i in range(self.corners[0], self.corners[3] + 1):
                for j in range(self.corners[1], self.corners[4]):
                    # correct Ey at firstZ face by subtracting Hx_inc
                    G.Ey[i, j, k] -= G.updatecoeffsE[G.ID[1, i, j, k], 3] * self.getField(
                        i, j, k - 1, self.H_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3]):
                for j in range(self.corners[1], self.corners[4] + 1):
                    # correct Ex at firstZ face by adding Hy_inc
                    G.Ex[i, j, k] += G.updatecoeffsE[G.ID[0, i, j, k], 3] * self.getField(
                        i, j, k - 1, self.H_fields, self.m, self.origin, 1
                    )

            k = self.corners[5]
            for i in range(self.corners[0], self.corners[3] + 1):
                for j in range(self.corners[1], self.corners[4]):
                    # correct Ey at lastZ face by adding Hx_inc
                    G.Ey[i, j, k] += G.updatecoeffsE[G.ID[1, i, j, k], 3] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 0
                    )

            for i in range(self.corners[0], self.corners[3]):
                for j in range(self.corners[1], self.corners[4] + 1):
                    # correct Ex at lastZ face by subtracting Hy_inc
                    G.Ex[i, j, k] -= G.updatecoeffsE[G.ID[0, i, j, k], 3] * self.getField(
                        i, j, k, self.H_fields, self.m, self.origin, 1
                    )

    def find_dpw_integers_optimized(self, theta_deg, phi_deg, delta_xyz, max_total_error_deg):
        """
        Finds the OPTIMAL smallest integer vector (mx, my, mz) for a DPW source
        by generating all candidates and selecting the simplest valid one.
         --- Parameters ---
        theta_deg : float
            Polar angle in degrees (0 to 180) from the +Z axis.
        phi_deg : float
            Azimuthal angle in degrees (0 to 360) from the +X axis.
        delta_xyz : list or tuple
            Grid step sizes [dx, dy, dz] in your simulation units.
        max_total_error_deg : float
            Maximum acceptable TOTAL 3D angular error in degrees.

        --- Returns ---
        m_vec : numpy.ndarray
            The optimal 1x3 integer vector [mx, my, mz]. Returns None if no solution is found.
        actual_angles_deg : tuple
            The actual (theta, phi) angles of the vector, in degrees.
        errors_deg : tuple
            The geometrically correct projected error components (d_theta, d_phi), in degrees.
        total_error_deg : float
            The final total 3D angular error of the returned vector, in degrees.
        """

        # --- Helper Function to calculate continued fraction convergents ---
        def continued_fractions(x, n_terms=15):  # Reduced to 15 to avoid flint warning
            """Computes the continued fraction convergents of a number x."""
            convergents = []
            p_prev, q_prev = 0, 1
            p_curr, q_curr = 1, 0
            xi = x
            for _ in range(n_terms):
                a = math.floor(xi)
                p_next = a * p_curr + p_prev
                q_next = a * q_curr + q_prev
                convergents.append((p_next, q_next))
                if abs(xi - a) < 1e-12:
                    return convergents
                xi = 1 / (xi - a)
                p_prev, q_prev = p_curr, q_curr
                p_curr, q_curr = p_next, q_next
            return convergents

        # Search only the first octant. A continued fraction of a negative
        # ratio need not visit the same candidates as its positive mirror.
        # Fold in degrees before taking trig functions so e.g. 45 and 135
        # degrees use identical ratios, even on unequal cells.
        theta = math.radians(min(theta_deg, 180 - theta_deg))
        phi = math.radians(abs(math.remainder(phi_deg, 180)))
        signs = np.array(
            [
                -1 if 90 < phi_deg < 270 else 1,
                -1 if phi_deg > 180 else 1,
                -1 if theta_deg > 90 else 1,
            ]
        )
        u_vec_target = np.array(
            [math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)]
        )

        #  Snap floating-point residue on components that are analytically
        #  zero (e.g. cos(90 deg) evaluates to ~6.1e-17, not 0). Without
        #  this, the continued-fraction search below sees a tiny-but-nonzero
        #  target ratio and generates astronomically large integer
        #  candidates chasing it (overflowing on integer conversion). An
        #  exactly-zero component is also precisely what 2D in-plane
        #  propagation requires (e.g. theta = 90 for a mode invariant in z).
        u_vec_target[np.abs(u_vec_target) < 1e-12] = 0.0

        #  The algorithm works by dividing by one of the vector's components (x, y, or z).
        #  To avoid dividing by zero and to keep the math stable, we always choose
        #  the component with the LARGEST absolute value as the reference. We
        #  temporarily rearrange (permute) the vectors so this largest component
        #  is always in the 3rd position (the "z" position). Keep track of how
        #  it has been rearranged so it can be undone later.

        ref_idx = np.argmax(np.abs(u_vec_target))
        perm_order = [0, 1, 2]  # Corresponds to x, y, z
        if ref_idx != 2:
            perm_order[2], perm_order[ref_idx] = perm_order[ref_idx], perm_order[2]

        u_perm = u_vec_target[perm_order]
        d_perm = np.array(delta_xyz)[perm_order]

        #  The direction of a wave on the grid depends on both the integers (mx, my, mz)
        #  AND the grid spacing (dx,dy,dz). To find the correct integers, we must
        #  pre-compensate for the grid spacing. We create two target ratios that
        #  tell us what the ideal ratios of (mx/mz) and (my/mz) should be.
        #  We pre-compensate for the grid spacing to find the correct integer ratios.
        ratio_1 = (u_perm[0] / u_perm[2]) * (d_perm[0] / d_perm[2])
        ratio_2 = (u_perm[1] / u_perm[2]) * (d_perm[1] / d_perm[2])

        #  The target ratios are decimal numbers. We need to find simple integer
        #  fractions that as close as possible to these decimals.
        #  This is done using "continued fractions". A list of these best-guess fractions
        #  is generated using the helper function for continued fractions (called "convergents").
        convergents1 = continued_fractions(ratio_1)
        convergents2 = continued_fractions(ratio_2)

        #  Search through the lists of "best guess" fractions to find a pair
        #  that works well and meets our error tolerance. We start with the
        #  simplest fractions first and gradually move to more complex ones.
        candidates = []
        for p1, q1 in convergents1:
            for p2, q2 in convergents2:
                common_denom = math.lcm(q1, q2)
                # Guard against pathological convergents (from ratios that
                # are irrational-like or extreme): integers this large can
                # never be useful DPW mappings (the 1D vector length scales
                # with max|m|) and would overflow the C long conversion
                # below. Computed in Python ints, so this check itself
                # cannot overflow.
                if (
                    max(
                        abs(p1 * (common_denom // q1)), abs(p2 * (common_denom // q2)), common_denom
                    )
                    > 10**6
                ):
                    continue
                m_perm = np.array(
                    [p1 * (common_denom // q1), p2 * (common_denom // q2), common_denom], dtype=int
                )

                # Restore the original axis order.
                m_vec_candidate = np.zeros(3, dtype=int)
                m_vec_candidate[perm_order] = m_perm

                # Calculate the candidate's total error
                phys_vec = m_vec_candidate / np.array(delta_xyz)
                phys_vec_norm = phys_vec / (np.linalg.norm(phys_vec) or 1)
                dot_prod = np.clip(np.dot(phys_vec_norm, u_vec_target), -1.0, 1.0)
                total_error_deg = math.degrees(math.acos(dot_prod))

                # Store the candidate with its error and "size" metric. The size
                # is the largest integer component, a good measure of cost.
                size = np.max(np.abs(m_vec_candidate))
                candidates.append(
                    {"m_vec": m_vec_candidate, "error": total_error_deg, "size": size}
                )

        # From our list, we keep only those that meet the error criteria, then
        # sort them by size to find the one with the smallest integers.
        valid_candidates = [c for c in candidates if c["error"] <= max_total_error_deg]

        if not valid_candidates:
            logger.warning("No DPW solution found within the error tolerance.")
            return None, (math.nan, math.nan), (math.nan, math.nan), math.nan

        # Sort the valid solutions by size (smallest integers first)
        valid_candidates.sort(key=lambda c: c["size"])
        best_candidate = valid_candidates[0]
        m_vec = best_candidate["m_vec"] * signs
        total_error_deg = best_candidate["error"]

        # We perform the final detailed error calculation for the winning vector.
        phys_vec = m_vec / np.array(delta_xyz)
        phys_vec_norm = phys_vec / np.linalg.norm(phys_vec)

        # Report errors in the requested (signed) spherical basis.
        u_vec_target *= signs
        theta_rad = math.radians(theta_deg)
        phi_rad = math.radians(phi_deg)
        u_theta = np.array(
            [
                math.cos(theta_rad) * math.cos(phi_rad),
                math.cos(theta_rad) * math.sin(phi_rad),
                -math.sin(theta_rad),
            ]
        )
        u_phi = np.array([-math.sin(phi_rad), math.cos(phi_rad), 0])

        # Project the 3D error vector onto the basis vectors
        diff_vec = phys_vec_norm - u_vec_target
        errors_deg = (
            math.degrees(np.dot(diff_vec, u_theta)),
            math.degrees(np.dot(diff_vec, u_phi)),
        )

        # Calculate the final angles for user information
        actual_angles_deg = (
            math.degrees(math.acos(np.clip(phys_vec_norm[2], -1.0, 1.0))),
            math.degrees(math.atan2(phys_vec_norm[1], phys_vec_norm[0])),
        )

        return m_vec, actual_angles_deg, errors_deg, total_error_deg

    def _dpw_sigma_max(self, Z, speed):
        """sigma_max of one end of the 1D grid.

        Z, speed: impedance and phase speed of the background medium at that
        end. The RIPML coefficients are normalised by e0, so the stretch is
        s = 1 + sigma/(j w e0) and the attenuation in a medium of index
        n = c/speed is proportional to n*sigma; the consistent sigma for a
        target R0 therefore carries 1/(eta0 n), as for the 3D PML
        (pml.py calculate_sigmamax).
        """
        if self.termination == "extended":
            return 0.0
        if self.termination == "legacy":
            Order = 4
            return (
                0.8
                * (Order + 1)
                / (Z * np.sqrt(self.m[0] ** 2 + self.m[1] ** 2 + self.m[2] ** 2) * self.ds)
            )
        n = config.c / speed
        thickness = self.pml_length * abs(self.ds)
        lnR = -self.pml_r0_db / 20.0 * math.log(10.0)
        eta0 = math.sqrt(config.m0 / config.e0)
        return (self.pml_order + 1) * lnR / (2.0 * eta0 * n * thickness)

    def _ripml_coefficients(self, G, sigma_max):
        """RIPML update coefficients [RA, RB, RC, RD] x pml_length for the six
        1D field components, graded as sigma_max * (depth/N_T)^p with each
        component evaluated at its own 1D offset. kappa = 1 and alpha = 0
        (alpha > 0 makes the PEC-backed 1D layer grow at late time)."""
        Order = 4 if self.termination == "legacy" else self.pml_order
        if Order == int(Order):
            Order = int(Order)
        KOrder = 1
        AOrder = 1
        Kappa_max = 1.0
        Alpha_max = 0.0
        L = self.pml_length
        depth = np.arange(L)
        i_arr = np.arange(L, 0, -1)
        dtype = config.sim_config.dtypes["float_or_double"]
        offsets = {
            "ex": self.m[0] * 0.5,
            "ey": self.m[1] * 0.5,
            "ez": self.m[2] * 0.5,
            "hx": (self.m[1] + self.m[2]) * 0.5,
            "hy": (self.m[0] + self.m[2]) * 0.5,
            "hz": (self.m[0] + self.m[1]) * 0.5,
        }
        out = {}
        for name, off in offsets.items():
            s_base = (depth + off) / L
            a_base = (i_arr + off) / L
            sg = sigma_max * np.maximum(0, s_base) ** Order
            kp = 1.0 + (Kappa_max - 1.0) * s_base**KOrder
            al = Alpha_max * a_base**AOrder
            den = 2 * config.e0 * kp + G.dt * kp * al + G.dt * sg
            RA = (2 * config.e0 * (1 - kp) + G.dt * al * (1 - kp) - G.dt * sg) / den
            RB = 2 / den
            RC = G.dt * (kp * al + sg)
            RD = G.dt * (al * (1 - kp) - sg)
            out[name] = np.array([RA, RB, RC, RD], order="C", dtype=dtype)
        return out

    def _get_pml_parameters(self, G):
        """Set the RIPML coefficients of the 1D DPW grid.

        Non-axial: one layer at the far end, in the plane wave's background.
        Axial: the far-end layer uses the medium sampled near the far end
        (materialPML); the start layer and the source grid use the medium at
        the origin (materialPML0). Each end is homogeneous, so each layer is
        designed exactly for its own medium.
        """
        if self.axial == 0:
            c = self._ripml_coefficients(G, self._dpw_sigma_max(self.materialZ, self.speed))
            suffix = ""
            self.pml_sigma_max = float(self._dpw_sigma_max(self.materialZ, self.speed))
            ends = [("", c)]
        else:
            far = self._dpw_sigma_max(self.materialPMLZ, self.PMLspeed)
            start = self._dpw_sigma_max(self.materialPML0Z, self.PML0speed)
            self.pml_sigma_max = float(far)
            self.pml_sigma_max0 = float(start)
            ends = [
                ("", self._ripml_coefficients(G, far)),
                ("0", self._ripml_coefficients(G, start)),
            ]
        for suffix, c in ends:
            setattr(self, "pml_rex" + suffix, c["ex"])
            setattr(self, "pml_rey" + suffix, c["ey"])
            setattr(self, "pml_rez" + suffix, c["ez"])
            setattr(self, "pml_rhx" + suffix, c["hx"])
            setattr(self, "pml_rhy" + suffix, c["hy"])
            setattr(self, "pml_rhz" + suffix, c["hz"])
        logger.debug(
            f"DPW 1D termination: {self.termination}, {self.pml_length} cells "
            f"(N = {self.pml_cells}, p = {self.pml_order}, R0 = {self.pml_r0_db} dB), "
            f"sigma_max = {self.pml_sigma_max:.6g} S/m"
        )
