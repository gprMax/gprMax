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

"""Compiled reusable-surface interface for NTFF field transformations."""

import logging
import warnings
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Optional, Sequence

import numpy as np
import numpy.typing as npt
from scipy.constants import c, epsilon_0, mu_0

import gprMax.config as config
from gprMax.ntff.antenna import (
    SphericalQuadrature,
    directivity_from_intensity,
    radiation_intensity,
    spherical_quadrature,
)
from gprMax.ntff.closures import HuygensOpenSurface, SymmetryCompletion, resolve_closure
from gprMax.ntff.conventions import (
    FORWARD_TRANSFORM_KERNEL,
    OUTGOING_GREEN_RADIAL_FACTOR,
    PHASOR_TIME_DEPENDENCE,
)
from gprMax.grid.coordinates import domain_origin, world_position
from gprMax.ntff.equivalent_current_time import EquivalentCurrentTimeMonitor
from gprMax.ntff.equivalent_currents import evaluate_equivalent_current_far_zone
from gprMax.ntff.evaluator import (
    evaluate_exact_points_patches,
    project_cartesian_to_spherical,
    spherical_basis,
    spherical_directions,
)
from gprMax.ntff.frequency_domain import (
    HANN_END_FRACTION,
    WINDOWS as WINDOWS,
    KSIRFrequencyDomainMonitor,
    _evaluate_component_with_closure,
)
from gprMax.ntff.layered import (
    LayeredMedium,
    LayeredTermination,
    evaluate_layered_equivalent_current_far_zone,
    material_constitutive_arrays,
    observation_properties,
)
from gprMax.ntff.layered_time import LayeredEquivalentCurrentTimeMonitor
from gprMax.ntff.surfaces import COMPONENT_OFFSETS, COMPONENTS, build_component_surface
from gprMax.ntff.time_domain import KSIRTimeDomainMonitor
from gprMax.ports import (
    evaluate_port_power_spectrum,
    frequency_subset_indices,
    model_port_ids,
    model_port_output_registry,
)

logger = logging.getLogger(__name__)

ELECTRIC_COMPONENTS = ("Ex", "Ey", "Ez")
MAGNETIC_COMPONENTS = ("Hx", "Hy", "Hz")
CARTESIAN_OUTPUTS = ELECTRIC_COMPONENTS + MAGNETIC_COMPONENTS
SPHERICAL_OUTPUTS = (
    "Er",
    "Etheta",
    "Ephi",
    "Hr",
    "Htheta",
    "Hphi",
)
DIRECTIVITY_OUTPUTS = ("directivity", "directivity_dbi")
GAIN_OUTPUTS = ("gain", "gain_dbi", "realized_gain", "realized_gain_dbi")
EFFICIENCY_OUTPUTS = ("radiation_efficiency", "total_efficiency")
EXTERIOR_OUTPUTS = ("exterior_power", "exterior_efficiency", "exterior_maximum")
EXTERIOR_PORT_OUTPUTS = ("exterior_efficiency",)
PORT_METRICS = GAIN_OUTPUTS + EFFICIENCY_OUTPUTS + EXTERIOR_PORT_OUTPUTS
RADIATION_SUMMARY_OUTPUTS = DIRECTIVITY_OUTPUTS + EFFICIENCY_OUTPUTS + EXTERIOR_OUTPUTS
FAR_METRICS = (
    ("radiation_intensity", "rcs") + DIRECTIVITY_OUTPUTS + GAIN_OUTPUTS + EFFICIENCY_OUTPUTS + EXTERIOR_OUTPUTS
)
TIME_ORIGINS = ("simulation", "first_arrival")
# Post-processing block sizes are derived per transform from this cache-sized
# working-set target. It is a performance bound, not a model-size limit.
FAR_ZONE_TARGET_WORKING_SET_BYTES = 32 * 1024 * 1024
MAX_FAR_ZONE_DIRECTION_BLOCK = 1024
OPEN_HUYGENS_SURFACE_WARNING = (
    "The NTFF integration surface is not closed. Equivalent-current NTFF "
    "normally assumes a closed Huygens surface. This option is intended for "
    "configurations where the omitted face is associated with an eigenmode "
    "port or other modelling scenarios that require an open Huygens surface. "
    "Results may "
    "be incomplete or inaccurate if the omitted field contribution is not "
    "represented correctly or is significant for your calculations."
)


def _readonly(values: npt.ArrayLike, dtype=None) -> npt.NDArray:
    array = np.ascontiguousarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def validate_identifier(kind: str, value: str) -> str:
    """Validate an ID that will become one HDF5 path component."""

    if not isinstance(value, str) or not value.strip() or "/" in value or "\x00" in value or value in (".", ".."):
        raise ValueError(f"{kind} must be a valid, non-empty HDF5 path component")
    return value


def component_dependencies(outputs: Sequence[str]) -> tuple[str, ...]:
    """Return Cartesian surface components required for public outputs."""

    dependencies = []
    for output in outputs:
        if output in CARTESIAN_OUTPUTS:
            requested = (output,)
        elif output in SPHERICAL_OUTPUTS:
            requested = ELECTRIC_COMPONENTS if output.startswith("E") else MAGNETIC_COMPONENTS
        elif output in FAR_METRICS:
            requested = ELECTRIC_COMPONENTS
        else:
            raise ValueError(f"unknown NTFF output {output!r}")
        for component in requested:
            if component not in dependencies:
                dependencies.append(component)
    return tuple(dependencies)


@dataclass(frozen=True)
class NTFFSurfaceSpec:
    surface_id: str
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]
    origin: Optional[tuple[float, float, float]] = None
    omit_faces: tuple[str, ...] = ()


@dataclass(frozen=True)
class NTFFLayeredBackgroundSpec:
    """Declarative planar stack ordered from positive to negative axis."""

    background_id: str
    axis: str
    interfaces: tuple[float, ...]
    material_ids: tuple[str, ...]


@dataclass(frozen=True)
class KSIRFrequencyTransformSpec:
    surface_id: str
    transform_id: str
    frequencies: tuple[float, ...]
    window: str = "rectangular"
    save_surface_dft: bool = True
    plane_wave_index: Optional[int] = None
    rcs_incident_floor_db: Optional[float] = field(default=None, kw_only=True)

    @property
    def formulation(self) -> str:
        return "ksir"


@dataclass(frozen=True)
class NTFFFrequencyTransformSpec:
    """Conventional equivalent-current frequency transform."""

    surface_id: str
    transform_id: str
    frequencies: tuple[float, ...]
    window: str = "rectangular"
    save_surface_dft: bool = True
    plane_wave_index: Optional[int] = None
    rcs_incident_floor_db: Optional[float] = field(default=None, kw_only=True)

    @property
    def formulation(self) -> str:
        return "equivalent_current"


@dataclass(frozen=True)
class NTFFLayeredFrequencyTransformSpec(NTFFFrequencyTransformSpec):
    """Equivalent-current transform propagated through a planar stack."""

    background_id: str = ""

    @property
    def formulation(self) -> str:
        return "planar_layered_equivalent_current"


@dataclass(frozen=True)
class NTFFLayeredTimeTransformSpec:
    """Direct Capoglu time-domain transform for a lossless planar stack."""

    surface_id: str
    transform_id: str
    background_id: str
    impulse_tolerance: float = 1e-10
    max_impulses: int = 100_000

    @property
    def formulation(self) -> str:
        return "planar_layered_equivalent_current_time"


@dataclass(frozen=True)
class KSIRAntennaPortsSpec:
    transform_id: str
    port_ids: tuple[str, ...]


@dataclass(frozen=True)
class KSIRTimeRequestSpec:
    key: str
    surface_id: str
    output_id: str
    points: npt.NDArray[np.floating]
    outputs: tuple[str, ...]
    time_origin: str
    coordinate_system: str
    spherical_coordinates: Optional[npt.NDArray[np.floating]] = None


@dataclass(frozen=True)
class KSIRFrequencyRequestSpec:
    key: str
    transform_id: str
    output_id: str
    points: npt.NDArray[np.floating]
    outputs: tuple[str, ...]
    coordinate_system: str
    spherical_coordinates: Optional[npt.NDArray[np.floating]] = None


@dataclass(frozen=True)
class KSIRFarFieldRequestSpec:
    key: str
    transform_id: str
    output_id: str
    theta: npt.NDArray[np.floating]
    phi: npt.NDArray[np.floating]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class NTFFTimeFarFieldRequestSpec:
    key: str
    surface_id: str
    output_id: str
    theta: npt.NDArray[np.floating]
    phi: npt.NDArray[np.floating]
    outputs: tuple[str, ...]
    transform_id: Optional[str] = None


@dataclass(frozen=True)
class KSIRTimeReceiverResult:
    """Time histories for one receiver or receiver array."""

    output_id: str
    points: npt.NDArray[np.floating]
    times: npt.NDArray[np.floating]
    time_origins: npt.NDArray[np.floating]
    valid_lengths: npt.NDArray[np.int64]
    fully_supported_lengths: npt.NDArray[np.int64]
    terminal_field_ratios: npt.NDArray[np.floating]
    terminal_decay_ok: npt.NDArray[np.bool_]
    terminal_decay_threshold: float
    terminal_decay_window_samples: int
    fields: Mapping[str, npt.NDArray[np.floating]]
    coordinate_system: str
    time_origin: str
    spherical_coordinates: Optional[npt.NDArray[np.floating]]

    def point_times(self, point_index: int) -> npt.NDArray[np.floating]:
        """Return physical times for the fully supported field trace."""

        length = int(self.fully_supported_lengths[point_index])
        return self.time_origins[point_index] + self.times[:length]

    def point_field(self, output: str, point_index: int) -> npt.NDArray:
        """Return the fully supported field trace for one point."""

        length = int(self.fully_supported_lengths[point_index])
        return self.fields[output][point_index, :length]

    def point_raw_times(self, point_index: int) -> npt.NDArray[np.floating]:
        """Return all stored times, including the partial retarded tail."""

        length = int(self.valid_lengths[point_index])
        return self.time_origins[point_index] + self.times[:length]

    def point_raw_field(self, output: str, point_index: int) -> npt.NDArray:
        """Return all stored bins, including the partial retarded tail."""

        length = int(self.valid_lengths[point_index])
        return self.fields[output][point_index, :length]


@dataclass(frozen=True)
class KSIRFrequencyReceiverResult:
    """Exact finite-distance frequency-domain fields."""

    output_id: str
    frequencies: npt.NDArray[np.floating]
    points: npt.NDArray[np.floating]
    fields: Mapping[str, npt.NDArray[np.complexfloating]]
    coordinate_system: str
    spherical_coordinates: Optional[npt.NDArray[np.floating]]
    range_normalized: bool = False


@dataclass(frozen=True)
class KSIRFarFieldResult:
    """Range-normalized frequency-domain far fields."""

    output_id: str
    frequencies: npt.NDArray[np.floating]
    theta: npt.NDArray[np.floating]
    phi: npt.NDArray[np.floating]
    directions: npt.NDArray[np.floating]
    fields: Mapping[str, npt.NDArray]
    origin: npt.NDArray[np.floating]
    radiation_metrics: Optional["KSIRRadiationMetrics"]
    port_metrics: Optional["KSIRPortMetrics"]
    range_normalized: bool = True
    rcs_valid: Optional[npt.NDArray[np.bool_]] = None


@dataclass(frozen=True)
class NTFFLinearFarFieldBasis:
    """Linear complex far fields retained for modal array synthesis.

    The requested directions are the public far-field request.  The separate
    full-sphere quadrature is retained because radiated power is quadratic in
    the *combined* array field and therefore cannot be assembled from the
    per-channel radiated powers.
    """

    transform_id: str
    output_id: str
    frequencies: npt.NDArray[np.floating]
    theta: npt.NDArray[np.floating]
    phi: npt.NDArray[np.floating]
    etheta: npt.NDArray[np.complexfloating]
    ephi: npt.NDArray[np.complexfloating]
    sphere_theta: npt.NDArray[np.floating]
    sphere_phi: npt.NDArray[np.floating]
    sphere_weights: npt.NDArray[np.floating]
    sphere_etheta: npt.NDArray[np.complexfloating]
    sphere_ephi: npt.NDArray[np.complexfloating]
    impedance: float
    theta_order: int
    phi_order: int
    enclosure_radius: float
    range_normalized: bool = True


@dataclass(frozen=True)
class NTFFTimeFarFieldResult:
    """Range-normalized 1997 equivalent-current time-domain far fields."""

    output_id: str
    times: npt.NDArray[np.floating]
    theta: npt.NDArray[np.floating]
    phi: npt.NDArray[np.floating]
    directions: npt.NDArray[np.floating]
    fields: Mapping[str, npt.NDArray[np.floating]]
    terminal_field_ratios: npt.NDArray[np.floating]
    terminal_decay_ok: npt.NDArray[np.bool_]
    terminal_decay_threshold: float
    terminal_decay_window_samples: int
    range_normalized: bool = True


@dataclass(frozen=True)
class KSIRRadiationMetrics:
    """Full-sphere quantities shared by far-field cuts and points."""

    radiated_power: npt.NDArray[np.floating]
    maximum_directivity: npt.NDArray[np.floating]
    maximum_directivity_dbi: npt.NDArray[np.floating]
    maximum_theta: npt.NDArray[np.floating]
    maximum_phi: npt.NDArray[np.floating]
    theta_order: int
    phi_order: int
    enclosure_radius: float
    exterior: Optional["ExteriorRadiationMetrics"] = None


@dataclass(frozen=True)
class ExteriorRadiationMetrics:
    """Positive- and negative-axis summaries for a planar-layered transform.

    Region axis zero is the positive-axis exterior and region axis one is the
    negative-axis exterior.  Directional maxima retain conventional
    full-sphere normalization; they are not hemisphere-normalized quantities.
    """

    axis: str
    material_ids: tuple[str, str]
    relative_permittivity: npt.NDArray[np.complexfloating]
    relative_permeability: npt.NDArray[np.complexfloating]
    impedance: npt.NDArray[np.floating]
    radiated_power: npt.NDArray[np.floating]
    radiated_fraction: npt.NDArray[np.floating]
    maximum_intensity: npt.NDArray[np.floating]
    maximum_directivity: npt.NDArray[np.floating]
    maximum_directivity_dbi: npt.NDArray[np.floating]
    maximum_theta: npt.NDArray[np.floating]
    maximum_phi: npt.NDArray[np.floating]


def _refine_radiation_maximum(
    metrics: KSIRRadiationMetrics,
    intensity: npt.NDArray[np.floating],
    theta: npt.NDArray[np.floating],
    phi: npt.NDArray[np.floating],
) -> KSIRRadiationMetrics:
    """Include any more accurately sampled requested peak in the summary."""

    local_index = np.argmax(intensity, axis=1)
    local_intensity = intensity[np.arange(intensity.shape[0]), local_index]
    local_directivity, local_directivity_dbi = directivity_from_intensity(
        local_intensity[:, np.newaxis],
        metrics.radiated_power,
    )
    local_directivity = local_directivity[:, 0]
    local_directivity_dbi = local_directivity_dbi[:, 0]
    update = np.isfinite(local_directivity) & (local_directivity > metrics.maximum_directivity)
    maximum_directivity = np.array(metrics.maximum_directivity, copy=True)
    maximum_directivity_dbi = np.array(metrics.maximum_directivity_dbi, copy=True)
    maximum_theta = np.array(metrics.maximum_theta, copy=True)
    maximum_phi = np.array(metrics.maximum_phi, copy=True)
    maximum_directivity[update] = local_directivity[update]
    maximum_directivity_dbi[update] = local_directivity_dbi[update]
    maximum_theta[update] = theta[local_index[update]]
    maximum_phi[update] = phi[local_index[update]]
    exterior = metrics.exterior
    if exterior is not None:
        directions = spherical_directions(theta, phi, degrees=True)
        normal = directions[:, "xyz".index(exterior.axis)]
        maximum_intensity = np.array(exterior.maximum_intensity, copy=True)
        exterior_theta = np.array(exterior.maximum_theta, copy=True)
        exterior_phi = np.array(exterior.maximum_phi, copy=True)
        for region, region_mask in enumerate((normal > 0, normal < 0)):
            if not np.any(region_mask):
                continue
            region_indices = np.flatnonzero(region_mask)
            region_values = intensity[:, region_indices]
            region_local_index = np.argmax(region_values, axis=1)
            region_intensity = region_values[np.arange(region_values.shape[0]), region_local_index]
            region_update = region_intensity > maximum_intensity[region]
            selected = region_indices[region_local_index]
            maximum_intensity[region, region_update] = region_intensity[region_update]
            exterior_theta[region, region_update] = theta[selected[region_update]]
            exterior_phi[region, region_update] = phi[selected[region_update]]
        exterior_directivity, exterior_directivity_dbi = directivity_from_intensity(
            maximum_intensity.T,
            metrics.radiated_power,
        )
        exterior = replace(
            exterior,
            maximum_intensity=_readonly(maximum_intensity),
            maximum_directivity=_readonly(exterior_directivity.T),
            maximum_directivity_dbi=_readonly(exterior_directivity_dbi.T),
            maximum_theta=_readonly(exterior_theta),
            maximum_phi=_readonly(exterior_phi),
        )

    if not np.any(update) and exterior is metrics.exterior:
        return metrics
    return replace(
        metrics,
        maximum_directivity=_readonly(maximum_directivity),
        maximum_directivity_dbi=_readonly(maximum_directivity_dbi),
        maximum_theta=_readonly(maximum_theta),
        maximum_phi=_readonly(maximum_phi),
        exterior=exterior,
    )


@dataclass(frozen=True)
class KSIRPortMetrics:
    """Exact-frequency powers for one coherently excited antenna port set."""

    port_ids: tuple[str, ...]
    source_types: tuple[str, ...]
    port_representations: tuple[str, ...]
    reference_impedances: npt.NDArray[np.floating]
    incident_voltage_per_port: npt.NDArray[np.complexfloating]
    terminal_voltage_per_port: npt.NDArray[np.complexfloating]
    terminal_current_per_port: npt.NDArray[np.complexfloating]
    incident_power_per_port: npt.NDArray[np.floating]
    accepted_power_per_port: npt.NDArray[np.floating]
    incident_power: npt.NDArray[np.floating]
    accepted_power: npt.NDArray[np.floating]
    reflected_power: npt.NDArray[np.floating]
    incident_relative_db: npt.NDArray[np.floating]
    mesh_valid: npt.NDArray[np.bool_]
    terminal_valid: npt.NDArray[np.bool_]
    gain_valid: npt.NDArray[np.bool_]
    realized_gain_valid: npt.NDArray[np.bool_]
    port_spectra: tuple[object, ...]


def combine_port_spectra(
    spectra, real_dtype, complex_dtype, *, floor_db=-40.0, image_count=1
):
    """Use a common power scale for Yee and DG antenna metrics. Mesh sampling is advisory."""
    incident_voltage_per_port = np.stack([item.incident_voltage for item in spectra])
    terminal_voltage_per_port = np.stack([item.terminal_voltage for item in spectra])
    terminal_current_per_port = np.stack([item.terminal_current for item in spectra])
    incident_per_port = image_count * np.stack([item.incident_power for item in spectra])
    accepted_per_port = image_count * np.stack([item.accepted_power for item in spectra])
    incident_power = np.sum(incident_per_port, axis=0, dtype=real_dtype)
    accepted_power = np.sum(accepted_per_port, axis=0, dtype=real_dtype)
    reflected_power = np.asarray(
        incident_power - accepted_power,
        dtype=real_dtype,
    )
    mesh_valid = np.logical_and.reduce([item.mesh_valid for item in spectra])
    terminal_valid = np.logical_and.reduce([item.terminal_valid for item in spectra])
    terminal_valid &= np.isfinite(incident_power) & np.isfinite(accepted_power)

    incident_relative_db = np.full(
        incident_power.shape,
        -np.inf,
        dtype=real_dtype,
    )
    incident_peak = max(
        image_count * max(item.incident_power_peak for item in spectra),
        np.max(incident_power, where=np.isfinite(incident_power), initial=0.0),
    )
    if incident_peak > 0:
        nonzero = np.isfinite(incident_power) & (incident_power > 0)
        incident_relative_db[nonzero] = np.asarray(
            10 * np.log10(incident_power[nonzero] / incident_peak),
            dtype=real_dtype,
        )
    source_valid = incident_relative_db >= floor_db
    scale = max(
        incident_peak,
        float(np.max(np.abs(accepted_power), where=np.isfinite(accepted_power), initial=0.0)),
    )
    threshold = 64 * np.finfo(real_dtype).eps * scale
    common_valid = terminal_valid & source_valid
    gain_valid = common_valid & (accepted_power > threshold)
    realized_gain_valid = common_valid & (incident_power > threshold)
    return KSIRPortMetrics(
        port_ids=tuple(item.port_id for item in spectra),
        source_types=tuple(item.source_type for item in spectra),
        port_representations=tuple(item.representation for item in spectra),
        reference_impedances=_readonly(
            [item.reference_impedance for item in spectra],
            real_dtype,
        ),
        incident_voltage_per_port=_readonly(
            incident_voltage_per_port,
            complex_dtype,
        ),
        terminal_voltage_per_port=_readonly(
            terminal_voltage_per_port,
            complex_dtype,
        ),
        terminal_current_per_port=_readonly(
            terminal_current_per_port,
            complex_dtype,
        ),
        incident_power_per_port=_readonly(incident_per_port, real_dtype),
        accepted_power_per_port=_readonly(accepted_per_port, real_dtype),
        incident_power=_readonly(incident_power, real_dtype),
        accepted_power=_readonly(accepted_power, real_dtype),
        reflected_power=_readonly(reflected_power, real_dtype),
        incident_relative_db=_readonly(incident_relative_db, real_dtype),
        mesh_valid=_readonly(mesh_valid, bool),
        terminal_valid=_readonly(terminal_valid, bool),
        gain_valid=_readonly(gain_valid, bool),
        realized_gain_valid=_readonly(realized_gain_valid, bool),
        port_spectra=tuple(spectra),
    )


def write_far_field_geometry(group, theta, phi, directions, outputs, *, layered):
    """Write the observation angles and range convention for frequency-domain cuts."""
    group.attrs["coordinate_system"] = "spherical"
    group.attrs["range_normalized"] = True
    if layered:
        group.attrs["normalization"] = "r * exp(+j*k_observation_halfspace*r) * field"
        group.attrs["observation_medium"] = (
            "positive-axis exterior for positive direction cosine; negative-axis exterior otherwise"
        )
    else:
        group.attrs["normalization"] = "r * exp(+j*k*r) * field"
    group.attrs["outputs"] = np.asarray(outputs, dtype="S20")
    group["theta"] = theta
    group["phi"] = phi
    group["directions"] = directions


def write_radiation_metrics(group, metrics):
    """Store sphere-integrated power and sampled directivity maxima for Yee and DGTD."""
    group.attrs["radiation_quadrature"] = "Gauss-Legendre theta, periodic phi"
    group.attrs["radiation_spectral_power_units"] = "W s^2"
    group.attrs["radiation_quadrature_theta_order"] = metrics.theta_order
    group.attrs["radiation_quadrature_phi_order"] = metrics.phi_order
    group.attrs["maximum_directivity_sampling"] = "full-sphere quadrature plus requested directions"
    group.attrs["radiation_enclosure_radius"] = metrics.enclosure_radius
    group.attrs["radiation_enclosure_radius_units"] = "m"
    group["radiated_power"] = metrics.radiated_power
    group["maximum_directivity"] = metrics.maximum_directivity
    group["maximum_directivity_dbi"] = metrics.maximum_directivity_dbi
    group["maximum_directivity_theta"] = metrics.maximum_theta
    group["maximum_directivity_phi"] = metrics.maximum_phi


def write_port_metrics(group, metrics, *, floor_db=-40.0, mask_dtype=np.uint8):
    """Store the measured waves and the reasons each normalization is valid."""
    power_group = group.create_group("port_power")
    has_modal_ports = any(
        spectrum.representation == "modal_power_waves" for spectrum in metrics.port_spectra
    )
    if has_modal_ports:
        power_group.attrs["accepted_power_definition"] = (
            "sum per port: 0.5*Re(Vterminal*conj(Iterminal)) for "
            "terminal ports; Re((a-b)^H*G_E*(a+b)) for modal ports"
        )
        power_group.attrs["incident_power_definition"] = (
            "sum externally driven power: abs(Vincident)**2/(2*Z0) "
            "for terminal ports; excitation-mode a^H*W*a for modal "
            "sources; zero for passive modal ports"
        )
        power_group["representations"] = np.asarray(metrics.port_representations, dtype="S32")
    else:
        power_group.attrs["accepted_power_definition"] = "sum(0.5*Re(Vterminal*conj(Iterminal)))"
        power_group.attrs["incident_power_definition"] = "sum(abs(Vincident)**2/(2*Z0))"
    power_group.attrs["incident_floor_db"] = floor_db
    power_group.attrs["voltage_spectrum_units"] = "V s"
    power_group.attrs["current_spectrum_units"] = "A s"
    power_group.attrs["spectral_power_units"] = "W s^2"
    power_group["port_ids"] = np.asarray(metrics.port_ids, dtype="S64")
    power_group["source_types"] = np.asarray(metrics.source_types, dtype="S40")
    power_group["reference_impedances"] = metrics.reference_impedances
    power_group["incident_voltage_per_port"] = metrics.incident_voltage_per_port
    power_group["terminal_voltage_per_port"] = metrics.terminal_voltage_per_port
    power_group["terminal_current_per_port"] = metrics.terminal_current_per_port
    power_group["incident_power_per_port"] = metrics.incident_power_per_port
    power_group["accepted_power_per_port"] = metrics.accepted_power_per_port
    power_group["mesh_valid_per_port"] = np.asarray(
        [s.mesh_valid for s in metrics.port_spectra], dtype=mask_dtype,
    )
    power_group["terminal_valid_per_port"] = np.asarray(
        [s.terminal_valid for s in metrics.port_spectra], dtype=mask_dtype,
    )
    power_group["incident_power"] = metrics.incident_power
    power_group["accepted_power"] = metrics.accepted_power
    power_group["reflected_power"] = metrics.reflected_power
    power_group["incident_relative_db"] = metrics.incident_relative_db
    power_group["source_valid"] = (metrics.incident_relative_db >= floor_db).astype(mask_dtype)
    power_group["mesh_valid"] = metrics.mesh_valid.astype(mask_dtype)
    power_group["terminal_valid"] = metrics.terminal_valid.astype(mask_dtype)
    power_group["gain_valid"] = metrics.gain_valid.astype(mask_dtype)
    power_group["realized_gain_valid"] = metrics.realized_gain_valid.astype(mask_dtype)
    if has_modal_ports:
        modal_group = power_group.create_group("modal_ports")
        for port_number, spectrum in enumerate(metrics.port_spectra, start=1):
            if spectrum.representation != "modal_power_waves":
                continue
            port_group = modal_group.create_group(f"port{port_number}")
            port_group.attrs["port_id"] = spectrum.port_id
            port_group.attrs["amplitude_units"] = "sqrt(W) s"
            port_group.attrs["power_matrix_units"] = "dimensionless"
            port_group.attrs["cross_power_matrix_units"] = "dimensionless"
            port_group["mode_indices"] = np.asarray(spectrum.mode_indices, dtype=np.int64)
            port_group["incident"] = spectrum.incident_modal_amplitudes
            port_group["outgoing"] = spectrum.outgoing_modal_amplitudes
            port_group["power_matrix"] = spectrum.mode_power_matrix
            port_group["electric_cross_power_matrix"] = spectrum.mode_cross_power_matrix
            port_group["valid"] = spectrum.modal_valid.astype(mask_dtype)


@dataclass(frozen=True)
class _CompiledSurface:
    spec: NTFFSurfaceSpec
    closure: object
    surfaces: Mapping[str, object]
    origin: npt.NDArray[np.floating]
    pml_limits: tuple[tuple[int, int], ...]


def _resolve_surface_closure(spec: NTFFSurfaceSpec, grid, real_dtype):
    lower = np.asarray(spec.lower)
    upper = np.asarray(spec.upper)
    domain_size = np.asarray(getattr(grid, "global_size", grid.size))
    touches_symmetry = any(
        (face.endswith("0") and lower["xyz".index(face[0])] == 0)
        or (face.endswith("max") and upper["xyz".index(face[0])] == domain_size["xyz".index(face[0])])
        for face in grid.symmetry_boundaries
    )
    if spec.omit_faces:
        if touches_symmetry:
            raise ValueError(f"open Huygens surface {spec.surface_id!r} cannot also use " "symmetry completion")
        policy = HuygensOpenSurface(spec.omit_faces)
    else:
        policy = SymmetryCompletion() if touches_symmetry else "closed"
    return resolve_closure(
        policy,
        grid.symmetry_boundaries,
        spec.lower,
        spec.upper,
        domain_size,
        grid.dl,
        real_dtype=real_dtype,
        grid_origin=domain_origin(grid),
    )


def _completed_bounds(lower, upper, closure):
    lower = np.asarray(lower).copy()
    upper = np.asarray(upper).copy()
    for plane in closure.symmetry_planes:
        reflected_lower = 2 * plane.coordinate - upper[plane.axis]
        reflected_upper = 2 * plane.coordinate - lower[plane.axis]
        lower[plane.axis] = min(lower[plane.axis], reflected_lower)
        upper[plane.axis] = max(upper[plane.axis], reflected_upper)
    return lower, upper


def surface_reference_origin(spec: NTFFSurfaceSpec, grid, real_dtype) -> npt.NDArray:
    """Return the configured origin or centre of the completed surface."""

    if spec.origin is not None:
        return _readonly(spec.origin, real_dtype)
    closure = _resolve_surface_closure(spec, grid, real_dtype)
    lower, upper = _completed_bounds(
        world_position(grid, spec.lower),
        world_position(grid, spec.upper),
        closure,
    )
    return _readonly(0.5 * (lower + upper), real_dtype)


def _surface_pml_limits(grid) -> tuple[tuple[int, int], ...]:
    pml = dict(grid.pmls["thickness"])
    if hasattr(grid, "comm"):
        gathered = grid.comm.allgather(pml)
        pml = {face: max(int(item[face]) for item in gathered) for face in ("x0", "xmax", "y0", "ymax", "z0", "zmax")}
        size = np.asarray(grid.global_size, dtype=np.int64)
    else:
        size = np.asarray((grid.nx, grid.ny, grid.nz), dtype=np.int64)
    return (
        (pml["x0"], size[0] if pml["xmax"] == 0 else size[0] - pml["xmax"] - 1),
        (pml["y0"], size[1] if pml["ymax"] == 0 else size[1] - pml["ymax"] - 1),
        (pml["z0"], size[2] if pml["zmax"] == 0 else size[2] - pml["zmax"] - 1),
    )


def _validate_pml_samples(surface_id: str, surfaces: Mapping, limits) -> None:
    for surface in surfaces.values():
        for face in surface.faces:
            samples = np.concatenate((face.inside_indices, face.outside_indices))
            for axis, (minimum, maximum) in enumerate(limits):
                if np.any(samples[:, axis] < minimum) or np.any(samples[:, axis] > maximum):
                    raise ValueError(
                        f"NTFF surface {surface_id!r} {surface.component} samples "
                        f"enter the PML on the {'xyz'[axis]}-axis"
                    )


def _surface_material_id(surfaces: Mapping, closure, grid) -> int:
    sampled_ids = []
    real_dtype = np.dtype(config.sim_config.dtypes["float_or_double"])
    for component, surface in surfaces.items():
        component_ids = grid.ID[grid.IDlookup[component]]
        for face in surface.faces:
            keep = closure.material_validation_mask(
                surface,
                face,
                real_dtype,
            )
            if np.any(keep):
                sampled_ids.append(component_ids[tuple(face.inside_indices[keep].T)])
                sampled_ids.append(component_ids[tuple(face.outside_indices[keep].T)])
    if hasattr(grid, "comm"):
        from gprMax.ntff.mpi import distributed_unique

        local = np.concatenate(sampled_ids) if sampled_ids else np.empty(0, dtype=np.int64)
        unique = distributed_unique(local, grid.comm)
    elif not sampled_ids:
        raise ValueError("NTFF surface has no off-symmetry samples for material validation")
    else:
        unique = np.unique(np.concatenate(sampled_ids))
    if unique.size != 1:
        raise ValueError(f"NTFF surface straddles multiple material IDs: {unique.tolist()}")
    return int(unique[0])


def _background_properties(surfaces: Mapping, closure, grid):
    material_id = _surface_material_id(surfaces, closure, grid)
    material = next((item for item in grid.materials if item.numID == material_id), None)
    if material is None:
        raise ValueError(f"cannot resolve NTFF background material ID {material_id}")
    if (
        not np.isfinite(material.er)
        or not np.isfinite(material.mr)
        or material.er <= 0
        or material.mr <= 0
        or material.se != 0
        or material.sm != 0
        or getattr(material, "poles", 0) != 0
    ):
        raise ValueError("NTFF requires a homogeneous, lossless, non-dispersive background; " f"got {material.ID!r}")
    wave_speed = c / np.sqrt(float(material.er) * float(material.mr))
    impedance = np.sqrt(mu_0 * float(material.mr) / (epsilon_0 * float(material.er)))
    return material_id, wave_speed, impedance


def _validate_external_points(points: npt.NDArray, surfaces: Mapping, closure) -> None:
    for component, surface in surfaces.items():
        lower = np.asarray(surface.physical_lower).copy()
        upper = np.asarray(surface.physical_upper).copy()
        for plane in closure.symmetry_planes:
            if plane.face.endswith("0"):
                lower[plane.axis] = plane.coordinate
            else:
                upper[plane.axis] = plane.coordinate

        corners = np.asarray(
            [(x, y, z) for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])],
            dtype=points.dtype,
        )
        image_positions = []
        for image in closure.component_images(component):
            positions, _ = image.transform(corners, np.zeros_like(corners))
            image_positions.append(positions)
        completed = np.concatenate(image_positions)
        lower = np.min(completed, axis=0)
        upper = np.max(completed, axis=0)
        scale = max(1.0, np.max(np.abs(lower)), np.max(np.abs(upper)))
        tolerance = 10 * np.finfo(points.dtype).eps * scale
        on_or_inside = np.all((points >= lower - tolerance) & (points <= upper + tolerance), axis=1)
        if np.any(on_or_inside):
            raise ValueError("KSIR observation points must be strictly outside the completed " f"{component} surface")


def _completed_logical_bounds(surface, closure):
    """Return the physical bounds of a closed or symmetry-completed box."""

    spacing = np.asarray(surface.grid_spacing, dtype=np.float64)
    lower = surface.grid_origin + np.asarray(surface.lower, dtype=np.float64) * spacing
    upper = surface.grid_origin + np.asarray(surface.upper, dtype=np.float64) * spacing
    return _completed_bounds(lower, upper, closure)


def _subgrid_outer_bounds(subgrid, main_grid, *, physical=False):
    """Return the HSG outer-surface bounds in the main-grid frame."""

    lower = np.asarray((subgrid.i0, subgrid.j0, subgrid.k0), dtype=np.float64)
    upper = np.asarray((subgrid.i1, subgrid.j1, subgrid.k1), dtype=np.float64)
    lower -= subgrid.is_os_sep
    upper += subgrid.is_os_sep
    if physical:
        lower = world_position(main_grid, lower)
        upper = world_position(main_grid, upper)
    return lower, upper


def _boxes_overlap(lower_a, upper_a, lower_b, upper_b):
    """Return whether two closed axis-aligned boxes touch or overlap."""

    return bool(np.all(lower_a <= upper_b) and np.all(upper_a >= lower_b))


def _box_enters_through_open_face(box_lower, box_upper, lower, upper, face):
    """Return whether a source box is outside only through an omitted face."""

    axis = "xyz".index(face[0])
    transverse = tuple(item for item in range(3) if item != axis)
    within_opening = all(box_lower[item] > lower[item] and box_upper[item] < upper[item] for item in transverse)
    if face.endswith("0"):
        beyond_face = box_upper[axis] <= lower[axis]
    else:
        beyond_face = box_lower[axis] >= upper[axis]
    return bool(within_opening and beyond_face)


def validate_tfsf_subgrid_enclosure(model) -> None:
    """Prevent a main-grid TFSF correction surface cutting an HSG region.

    A subgrid may be wholly inside or wholly outside a TFSF box. If their
    extents touch or overlap, the TFSF box must strictly enclose the HSG
    outer surface, leaving its correction stencil on the main grid.
    """

    for index, plane_wave in enumerate(getattr(model.G, "discreteplanewaves", ())):
        corners = np.asarray(plane_wave.corners, dtype=np.float64)
        box_lower, box_upper = corners[:3], corners[3:]
        for subgrid in model.subgrids:
            outer_lower, outer_upper = _subgrid_outer_bounds(subgrid, model.G)
            if not _boxes_overlap(box_lower, box_upper, outer_lower, outer_upper):
                continue
            if not (np.all(box_lower < outer_lower) and np.all(box_upper > outer_upper)):
                raise ValueError(
                    f"DiscretePlaneWave[{index}] TFSF box must strictly enclose "
                    f"the complete outer coupling surface of subgrid {subgrid.name!r}, "
                    "or be disjoint from it."
                )


def _check_subgrid_bounds(surface_id, lower, upper, name, outer_lower, outer_upper):
    if _boxes_overlap(lower, upper, outer_lower, outer_upper) and not (
        np.all(lower < outer_lower) and np.all(upper > outer_upper)
    ):
        raise ValueError(
            f"NTFF surface {surface_id!r} must strictly enclose the "
            f"complete outer coupling surface of subgrid {name!r}, "
            "or be disjoint from it."
        )


def _validate_ntff_subgrid_enclosure(model, compiled_surfaces) -> None:
    """Keep main-grid NTFF surfaces clear of Yee subgrid coupling boundaries."""
    boxes = [(sg.name, *_subgrid_outer_bounds(sg, model.G, physical=True)) for sg in model.subgrids]
    for surface_id, compiled in compiled_surfaces.items():
        sample_surface = next(iter(compiled.surfaces.values()))
        lower, upper = _completed_logical_bounds(sample_surface, compiled.closure)
        for box in boxes:
            _check_subgrid_bounds(surface_id, lower, upper, *box)


def active_yee_drive(source, waveforms):
    """A bound study case may disable a drive or select a different waveform."""
    wave = waveforms.get(getattr(source, "waveformID", None), getattr(source, "waveform", None))
    return getattr(source, "study_scale", 1.0) != 0 and getattr(wave, "amp", 1.0) != 0


def _active_plane_waves(grid):
    """Keep declaration indices stable when a case mutes an illumination."""
    waveforms = {w.ID: w for w in getattr(grid, "waveforms", ())}
    return {
        i: wave for i, wave in enumerate(getattr(grid, "discreteplanewaves", ()))
        if active_yee_drive(wave, waveforms)
    }


def validate_ntff_source_enclosure(model, grid) -> None:
    """Require every active NTFF monitor to enclose impressed sources.

    This is called after ``#src_steps`` has moved simple sources for the
    current model, so the check covers the actual source positions used by
    the solve rather than only their original scene coordinates.
    """

    from gprMax.terminal_geometry import terminal_edges

    source_groups = (
        ("networkterminals", "E"),
        ("voltagesources", "E"),
        ("hertziandipoles", "E"),
        ("magneticdipoles", "H"),
        ("transmissionlines", "E"),
        ("magneticfrillsources", "E"),
    )
    for monitor in grid.ntff_monitors:
        surfaces = getattr(monitor, "surfaces", None)
        if not surfaces:
            continue
        surface = next(iter(surfaces.values()))
        closure = monitor.closure
        lower, upper = _completed_logical_bounds(surface, closure)
        open_faces = getattr(monitor, "external_source_faces", ())
        external = getattr(monitor, "allow_external_sources", False) and not open_faces
        if getattr(monitor, "associated_plane_wave", None) is not None:
            from gprMax.dgtd.radiation_sources import has_external_drive, has_yee_drive

            waveforms = {w.ID: w for w in grid.waveforms}
            additional = has_external_drive(grid, waveforms, host_monitor=True) or any(
                has_yee_drive(sg, {w.ID: w for w in sg.waveforms}) for sg in model.subgrids
            )
            if hasattr(grid, "comm"):
                additional = any(grid.comm.allgather(additional))
            monitor.single_source = len(_active_plane_waves(grid)) == 1 and not additional
            if monitor.requests_rcs and not monitor.single_source:
                raise ValueError("Coupled RCS requires one enclosed TF/SF source and no other excitation")
        # Imported Gmsh volumes need not specify p1/p2. Check the actual
        # coupling box once the mesh is available, even for scattering runs.
        if getattr(grid, "dgtd_geometry", None) is not None:
            link = grid.dgtd_geometry.link
            region = grid.dgtd_region
            lo, hi = world_position(grid, link.lo), world_position(grid, link.hi)
            _check_subgrid_bounds(monitor.name, lower, upper, region.id, lo, hi)
            from gprMax.dgtd.radiation_sources import active_drives

            waveforms = {w.ID: w for w in grid.waveforms}
            # Native sources do not appear in the Yee source lists below.
            children = getattr(grid, "dgtd_case_children", region.runtime_children)
            if any(active_drives(children, waveforms, include_planes=True)):
                if getattr(monitor, "requests_port_metrics", False):
                    raise ValueError("Yee antenna gain cannot include an unmeasured DGTD drive")
                if not external and not _boxes_overlap(lower, upper, lo, hi) and not any(
                    _box_enters_through_open_face(lo, hi, lower, upper, face)
                    for face in open_faces
                ):
                    raise ValueError(
                        f"NTFF monitor {monitor.name!r} must enclose driven DGTD subgrid {region.id!r}."
                    )
        if external:
            continue
        offenders = []
        for source_grid in (model.G, *model.subgrids):
            grid_name = "main grid" if source_grid is model.G else f"subgrid {source_grid.name!r}"
            waveforms = {w.ID: w for w in getattr(source_grid, "waveforms", ())}
            for collection_name, field_prefix in source_groups:
                for source in getattr(source_grid, collection_name, ()):
                    if collection_name == "networkterminals" and not source.excited:
                        continue
                    if not active_yee_drive(source, waveforms):
                        continue
                    component = f"{field_prefix}{source.polarisation}"
                    for coord in terminal_edges(source):
                        local_position = np.asarray(coord, dtype=np.float64) + np.asarray(
                            COMPONENT_OFFSETS[component], dtype=np.float64
                        )
                        if source_grid is model.G:
                            if hasattr(source_grid, "global_size"):
                                local_position = source_grid.local_to_global_coordinate(
                                    local_position
                                )
                            position = world_position(source_grid, local_position)
                        else:
                            position = np.asarray(
                                source_grid.local_to_global(local_position), dtype=np.float64
                            )
                        enclosed = np.all((position > lower) & (position < upper))
                        admitted = any(
                            _box_enters_through_open_face(
                                position, position, lower, upper, open_face
                            )
                            for open_face in open_faces
                        )
                        if not enclosed and not admitted:
                            source_id = getattr(source, "ID", source.__class__.__name__)
                            offenders.append(
                                f"{source.__class__.__name__} {source_id!r} on {grid_name} at "
                                f"({position[0]:g}, {position[1]:g}, {position[2]:g}) m"
                            )

            for index, plane_wave in _active_plane_waves(source_grid).items():
                corners = np.asarray(plane_wave.corners, dtype=np.float64)
                if source_grid is model.G:
                    box_lower = world_position(source_grid, corners[:3])
                    box_upper = world_position(source_grid, corners[3:])
                else:
                    box_lower = source_grid.local_to_global(corners[:3])
                    box_upper = source_grid.local_to_global(corners[3:])
                if not (np.all(lower < box_lower) and np.all(upper > box_upper)):
                    offenders.append(
                        f"DiscretePlaneWave[{index}] on {grid_name} TFSF box from "
                        f"{tuple(box_lower)} m to {tuple(box_upper)} m"
                    )

            for index, source in enumerate(getattr(source_grid, "eigenmodesources", ())):
                transverse_axes = np.asarray(source.transverse_axes, dtype=np.intp)
                local_lower = np.zeros(3, dtype=np.float64)
                local_upper = np.zeros(3, dtype=np.float64)
                if source_grid is model.G and hasattr(source_grid, "global_size"):
                    plane_index = getattr(source, "global_plane_index", source.plane_index)
                    transverse_start = getattr(source, "global_transverse_start", source.transverse_start)
                    transverse_stop = getattr(source, "global_transverse_stop", source.transverse_stop)
                else:
                    plane_index = source.plane_index
                    transverse_start = source.transverse_start
                    transverse_stop = source.transverse_stop
                local_lower[source.normal_axis] = plane_index
                local_upper[source.normal_axis] = plane_index
                local_lower[transverse_axes] = transverse_start
                local_upper[transverse_axes] = transverse_stop
                if source_grid is model.G:
                    box_lower = world_position(source_grid, local_lower)
                    box_upper = world_position(source_grid, local_upper)
                else:
                    box_lower = np.asarray(source_grid.local_to_global(local_lower), dtype=np.float64)
                    box_upper = np.asarray(source_grid.local_to_global(local_upper), dtype=np.float64)
                enclosed = np.all(lower < box_lower) and np.all(upper > box_upper)
                admitted = any(
                    _box_enters_through_open_face(box_lower, box_upper, lower, upper, open_face)
                    for open_face in open_faces
                )
                if not enclosed and not admitted:
                    offenders.append(
                        f"EigenmodePort[{index}] on {grid_name} injection plane from "
                        f"{tuple(box_lower)} m to {tuple(box_upper)} m"
                    )

        if hasattr(grid, "comm"):
            offenders = [item for rank_offenders in grid.comm.allgather(offenders) for item in rank_offenders]
            offenders = list(dict.fromkeys(offenders))
        if offenders:
            details = "; ".join(offenders)
            raise ValueError(
                f"NTFF monitor {monitor.name!r} integration surface must "
                f"strictly enclose every impressed source, except through its "
                f"configured omitted faces; outside or "
                f"boundary source(s): {details}."
            )


def _project_time_fields(
    cartesian: Mapping[str, npt.NDArray],
    outputs: Sequence[str],
    theta: npt.NDArray,
    phi: npt.NDArray,
) -> Mapping[str, npt.NDArray]:
    radial, polar, azimuthal = spherical_basis(theta, phi, degrees=True)
    basis = {"r": radial, "theta": polar, "phi": azimuthal}
    result = {}
    for output in outputs:
        if output in CARTESIAN_OUTPUTS:
            result[output] = _readonly(cartesian[output])
            continue
        prefix = output[0]
        components = ELECTRIC_COMPONENTS if prefix == "E" else MAGNETIC_COMPONENTS
        vector = np.stack([cartesian[item] for item in components], axis=-1)
        projected = np.sum(vector * basis[output[1:]][:, np.newaxis, :], axis=-1)
        result[output] = _readonly(projected)
    return MappingProxyType(result)


def _project_frequency_fields(
    cartesian: Mapping[str, npt.NDArray],
    outputs: Sequence[str],
    theta: npt.NDArray,
    phi: npt.NDArray,
) -> dict[str, npt.NDArray]:
    result = {}
    for output in outputs:
        if output in CARTESIAN_OUTPUTS:
            result[output] = _readonly(cartesian[output])
    for prefix, components in (("E", ELECTRIC_COMPONENTS), ("H", MAGNETIC_COMPONENTS)):
        requested = [item for item in outputs if item.startswith(prefix) and item not in components]
        if not requested:
            continue
        vector = np.stack([cartesian[item] for item in components], axis=-1)
        spherical = project_cartesian_to_spherical(vector, theta, phi, degrees=True)
        for output in requested:
            axis = {f"{prefix}r": 0, f"{prefix}theta": 1, f"{prefix}phi": 2}[output]
            result[output] = _readonly(spherical[:, :, axis])
    return result


class NTFFCompiledOutputs:
    """Own grouped monitors and expose per-command results/HDF5 output."""

    def __init__(
        self,
        model,
        grid,
        surfaces,
        transforms,
        time_requests,
        frequency_requests,
        far_requests,
        antenna_port_specs,
        time_far_requests=(),
        layered_media=None,
        layered_time_transforms=None,
        layered_time_media=None,
    ):
        self.model = model
        self.grid = grid
        self.surfaces = surfaces
        self.transforms = transforms
        self.time_requests = {item.key: item for item in time_requests}
        self.frequency_requests = {item.key: item for item in frequency_requests}
        self.far_requests = {item.key: item for item in far_requests}
        self.time_far_requests = {item.key: item for item in time_far_requests}
        self.antenna_port_specs = dict(antenna_port_specs)
        self.layered_media = {} if layered_media is None else dict(layered_media)
        self.layered_time_transforms = {} if layered_time_transforms is None else dict(layered_time_transforms)
        self.layered_time_media = {} if layered_time_media is None else dict(layered_time_media)
        self.time_bindings = {}
        self.time_far_bindings = {}
        self.frequency_monitors = {}
        self._results = {}
        self._radiation_cache = {}
        self._port_cache = {}

    def _radiation_quadrature(self, transform_id: str):
        monitor = self.frequency_monitors[transform_id]
        transform = self.transforms[transform_id]
        compiled = self.surfaces[transform.surface_id]
        radius = self._enclosure_radius(compiled)
        medium = self.layered_media.get(transform_id)
        if medium is None:
            maximum_wavenumber = 2 * np.pi * float(np.max(monitor.frequencies, initial=0)) / monitor.wave_speed
        else:
            if medium.termination is None:
                exterior_indices = (0, -1)
            else:
                exterior_indices = (-1,) if medium.termination.side == "positive" else (0,)
            exterior_eps = np.real(medium.relative_permittivity[:, exterior_indices])
            exterior_mu = np.real(medium.relative_permeability[:, exterior_indices])
            maximum_wavenumber = float(
                np.max(
                    2
                    * np.pi
                    * monitor.frequencies[:, np.newaxis]
                    * np.sqrt(epsilon_0 * exterior_eps * mu_0 * exterior_mu),
                    initial=0,
                )
            )
        quadrature = spherical_quadrature(
            radius,
            maximum_wavenumber,
            monitor.real_dtype,
            include_equator=medium is None,
        )
        if medium is None or medium.termination is None:
            return quadrature
        directions = spherical_directions(quadrature.theta, quadrature.phi, degrees=True)
        normal = directions[:, "xyz".index(medium.axis)]
        keep = normal < 0 if medium.termination.side == "positive" else normal > 0
        return SphericalQuadrature(
            theta=_readonly(quadrature.theta[keep]),
            phi=_readonly(quadrature.phi[keep]),
            weights=_readonly(quadrature.weights[keep]),
            theta_order=quadrature.theta_order,
            phi_order=quadrature.phi_order,
            enclosure_radius=quadrature.enclosure_radius,
        )

    def linear_far_field_basis(self, key: str) -> NTFFLinearFarFieldBasis:
        """Return electric far fields required for coherent modal synthesis."""

        if key not in self.far_requests:
            raise KeyError(key)
        spec = self.far_requests[key]
        monitor = self.frequency_monitors[spec.transform_id]
        medium = self.layered_media.get(spec.transform_id)
        if medium is not None:
            if medium.termination is None:
                exterior_indices = (0, -1)
            else:
                exterior_indices = (-1,) if medium.termination.side == "positive" else (0,)
            exterior_eps = np.real(medium.relative_permittivity[:, exterior_indices])
            exterior_mu = np.real(medium.relative_permeability[:, exterior_indices])
            exterior_impedance = np.sqrt(mu_0 * exterior_mu / (epsilon_0 * exterior_eps))
            if not np.allclose(exterior_impedance, exterior_impedance[0, 0]):
                raise ValueError(
                    "coherent far-field codebook synthesis currently requires equal, "
                    "frequency-independent impedances in the two layered exterior media"
                )

        requested_directions = spherical_directions(spec.theta, spec.phi, degrees=True)
        requested_cartesian = self._far_cartesian(
            spec.transform_id,
            requested_directions,
            ELECTRIC_COMPONENTS,
        )
        requested_electric = np.stack([requested_cartesian[item] for item in ELECTRIC_COMPONENTS], axis=-1)
        requested_spherical = project_cartesian_to_spherical(
            requested_electric,
            spec.theta,
            spec.phi,
            degrees=True,
        )

        quadrature = self._radiation_quadrature(spec.transform_id)
        shape = (monitor.frequencies.size, quadrature.theta.size)
        sphere_etheta = np.empty(shape, dtype=monitor.complex_dtype)
        sphere_ephi = np.empty(shape, dtype=monitor.complex_dtype)
        complex_bytes = np.dtype(monitor.complex_dtype).itemsize
        real_bytes = np.dtype(monitor.real_dtype).itemsize
        bytes_per_direction = max(1, monitor.frequencies.size) * (8 * complex_bytes + 2 * real_bytes)
        direction_block_size = max(
            1,
            min(
                MAX_FAR_ZONE_DIRECTION_BLOCK,
                FAR_ZONE_TARGET_WORKING_SET_BYTES // bytes_per_direction,
            ),
        )
        for start in range(0, quadrature.theta.size, direction_block_size):
            stop = min(start + direction_block_size, quadrature.theta.size)
            theta = quadrature.theta[start:stop]
            phi = quadrature.phi[start:stop]
            directions = spherical_directions(theta, phi, degrees=True)
            cartesian = self._far_cartesian(spec.transform_id, directions, ELECTRIC_COMPONENTS)
            electric = np.stack([cartesian[item] for item in ELECTRIC_COMPONENTS], axis=-1)
            spherical = project_cartesian_to_spherical(electric, theta, phi, degrees=True)
            sphere_etheta[:, start:stop] = spherical[:, :, 1]
            sphere_ephi[:, start:stop] = spherical[:, :, 2]

        return NTFFLinearFarFieldBasis(
            transform_id=spec.transform_id,
            output_id=spec.output_id,
            frequencies=_readonly(monitor.frequencies),
            theta=_readonly(spec.theta),
            phi=_readonly(spec.phi),
            etheta=_readonly(requested_spherical[:, :, 1]),
            ephi=_readonly(requested_spherical[:, :, 2]),
            sphere_theta=_readonly(quadrature.theta),
            sphere_phi=_readonly(quadrature.phi),
            sphere_weights=_readonly(quadrature.weights),
            sphere_etheta=_readonly(sphere_etheta),
            sphere_ephi=_readonly(sphere_ephi),
            impedance=(float(monitor.impedance) if medium is None else float(exterior_impedance[0, 0])),
            theta_order=quadrature.theta_order,
            phi_order=quadrature.phi_order,
            enclosure_radius=quadrature.enclosure_radius,
        )

    def result_for(self, key: str):
        if key not in self._results:
            if key in self.time_requests:
                self._results[key] = self._time_result(self.time_requests[key])
            elif key in self.frequency_requests:
                self._results[key] = self._frequency_result(self.frequency_requests[key])
            elif key in self.far_requests:
                self._results[key] = self._far_result(self.far_requests[key])
            elif key in self.time_far_requests:
                self._results[key] = self._time_far_result(self.time_far_requests[key])
            else:
                raise KeyError(key)
        return self._results[key]

    def transform_monitor(self, transform_id: str):
        return self.frequency_monitors[transform_id]

    @staticmethod
    def _enclosure_radius(compiled: _CompiledSurface) -> float:
        radius = 0.0
        for component, surface in compiled.surfaces.items():
            for image in compiled.closure.component_images(component):
                positions, _ = image.transform(
                    surface.patch_positions,
                    surface.normals,
                )
                radius = max(
                    radius,
                    float(
                        np.max(
                            np.linalg.norm(
                                positions - compiled.origin[np.newaxis, :],
                                axis=1,
                            )
                        )
                    ),
                )
        if radius <= 0:
            raise RuntimeError("NTFF surface has no finite angular extent")
        return radius

    def _radiation_metrics(self, transform_id: str) -> KSIRRadiationMetrics:
        """Integrate a temporary full sphere without retaining its fields."""

        if transform_id in self._radiation_cache:
            return self._radiation_cache[transform_id]
        monitor = self.frequency_monitors[transform_id]
        quadrature = self._radiation_quadrature(transform_id)
        logger.info(
            f"NTFF transform {transform_id!r}: evaluating {quadrature.theta.size} "
            f"temporary full-sphere directions ({quadrature.theta_order} x "
            f"{quadrature.phi_order}) for radiation normalisation"
        )
        nfrequencies = monitor.frequencies.size
        radiated_power = np.zeros(nfrequencies, dtype=monitor.real_dtype)
        maximum_intensity = np.full(nfrequencies, -np.inf, dtype=monitor.real_dtype)
        maximum_theta = np.full(nfrequencies, np.nan, dtype=monitor.real_dtype)
        maximum_phi = np.full(nfrequencies, np.nan, dtype=monitor.real_dtype)
        medium = self.layered_media.get(transform_id)
        exterior_power = None
        exterior_maximum_intensity = None
        exterior_maximum_theta = None
        exterior_maximum_phi = None
        if medium is not None and medium.termination is None:
            exterior_power = np.zeros((2, nfrequencies), dtype=monitor.real_dtype)
            exterior_maximum_intensity = np.full(
                (2, nfrequencies),
                -np.inf,
                dtype=monitor.real_dtype,
            )
            exterior_maximum_theta = np.full(
                (2, nfrequencies),
                np.nan,
                dtype=monitor.real_dtype,
            )
            exterior_maximum_phi = np.full_like(exterior_maximum_theta, np.nan)

        complex_bytes = np.dtype(monitor.complex_dtype).itemsize
        real_bytes = np.dtype(monitor.real_dtype).itemsize
        bytes_per_direction = max(1, nfrequencies) * (8 * complex_bytes + 2 * real_bytes)
        direction_block_size = max(
            1,
            min(
                MAX_FAR_ZONE_DIRECTION_BLOCK,
                FAR_ZONE_TARGET_WORKING_SET_BYTES // bytes_per_direction,
            ),
        )
        for start in range(0, quadrature.theta.size, direction_block_size):
            stop = min(start + direction_block_size, quadrature.theta.size)
            theta = quadrature.theta[start:stop]
            phi = quadrature.phi[start:stop]
            directions = spherical_directions(theta, phi, degrees=True)
            cartesian = self._far_cartesian(transform_id, directions, ELECTRIC_COMPONENTS)
            impedance = self._far_impedance(transform_id, directions)
            intensity = radiation_intensity(
                np.stack(
                    [cartesian[component] for component in ELECTRIC_COMPONENTS],
                    axis=-1,
                ),
                theta,
                phi,
                impedance,
            )
            radiated_power += np.sum(
                intensity * quadrature.weights[np.newaxis, start:stop],
                axis=1,
            )
            if medium is not None and medium.termination is None:
                normal = directions[:, "xyz".index(medium.axis)]
                for region, region_mask in enumerate((normal > 0, normal < 0)):
                    region_indices = np.flatnonzero(region_mask)
                    if region_indices.size == 0:
                        continue
                    region_intensity = intensity[:, region_indices]
                    exterior_power[region] += np.sum(
                        region_intensity * quadrature.weights[np.newaxis, start:stop][:, region_indices],
                        axis=1,
                    )
                    region_local_index = np.argmax(region_intensity, axis=1)
                    region_maximum = region_intensity[np.arange(nfrequencies), region_local_index]
                    region_update = region_maximum > exterior_maximum_intensity[region]
                    selected = region_indices[region_local_index]
                    exterior_maximum_intensity[region, region_update] = region_maximum[region_update]
                    exterior_maximum_theta[region, region_update] = theta[selected[region_update]]
                    exterior_maximum_phi[region, region_update] = phi[selected[region_update]]
            local_index = np.argmax(intensity, axis=1)
            local_maximum = intensity[np.arange(nfrequencies), local_index]
            update = local_maximum > maximum_intensity
            maximum_intensity[update] = local_maximum[update]
            maximum_theta[update] = theta[local_index[update]]
            maximum_phi[update] = phi[local_index[update]]

        maximum_directivity, maximum_directivity_dbi = directivity_from_intensity(
            maximum_intensity[:, np.newaxis],
            radiated_power,
        )
        valid_pattern = np.isfinite(radiated_power) & (radiated_power > 0)
        maximum_theta[~valid_pattern] = np.nan
        maximum_phi[~valid_pattern] = np.nan
        exterior = None
        if medium is not None and medium.termination is None:
            # The layered quadrature deliberately excludes exact grazing, so
            # every direction belongs unambiguously to one exterior region.
            radiated_power = np.sum(exterior_power, axis=0, dtype=monitor.real_dtype)
            valid_pattern = np.isfinite(radiated_power) & (radiated_power > 0)
            exterior_fraction = np.full_like(exterior_power, np.nan)
            exterior_fraction[:, valid_pattern] = exterior_power[:, valid_pattern] / radiated_power[valid_pattern]
            exterior_directivity, exterior_directivity_dbi = directivity_from_intensity(
                exterior_maximum_intensity.T,
                radiated_power,
            )
            invalid_region = ~(np.isfinite(exterior_power) & (exterior_power > 0))
            exterior_maximum_theta[invalid_region] = np.nan
            exterior_maximum_phi[invalid_region] = np.nan
            exterior_eps = np.stack((medium.relative_permittivity[:, 0], medium.relative_permittivity[:, -1]))
            exterior_mu = np.stack((medium.relative_permeability[:, 0], medium.relative_permeability[:, -1]))
            exterior_impedance = np.sqrt(mu_0 * np.real(exterior_mu) / (epsilon_0 * np.real(exterior_eps)))
            exterior = ExteriorRadiationMetrics(
                axis=medium.axis,
                material_ids=(medium.material_ids[0], medium.material_ids[-1]),
                relative_permittivity=_readonly(exterior_eps, monitor.complex_dtype),
                relative_permeability=_readonly(exterior_mu, monitor.complex_dtype),
                impedance=_readonly(exterior_impedance, monitor.real_dtype),
                radiated_power=_readonly(exterior_power),
                radiated_fraction=_readonly(exterior_fraction),
                maximum_intensity=_readonly(exterior_maximum_intensity),
                maximum_directivity=_readonly(exterior_directivity.T),
                maximum_directivity_dbi=_readonly(exterior_directivity_dbi.T),
                maximum_theta=_readonly(exterior_maximum_theta),
                maximum_phi=_readonly(exterior_maximum_phi),
            )
        result = KSIRRadiationMetrics(
            radiated_power=_readonly(radiated_power),
            maximum_directivity=_readonly(maximum_directivity[:, 0]),
            maximum_directivity_dbi=_readonly(maximum_directivity_dbi[:, 0]),
            maximum_theta=_readonly(maximum_theta),
            maximum_phi=_readonly(maximum_phi),
            theta_order=quadrature.theta_order,
            phi_order=quadrature.phi_order,
            enclosure_radius=quadrature.enclosure_radius,
            exterior=exterior,
        )
        self._radiation_cache[transform_id] = result
        return result

    def _port_metrics(self, transform_id: str) -> KSIRPortMetrics:
        if transform_id in self._port_cache:
            return self._port_cache[transform_id]
        if transform_id not in self.antenna_port_specs:
            raise RuntimeError(f"NTFF transform {transform_id!r} has no antenna-port association")
        spec = self.antenna_port_specs[transform_id]
        monitor = self.frequency_monitors[transform_id]
        registry = model_port_output_registry(self.model)
        missing = set(spec.port_ids) - set(registry)
        if missing:
            raise RuntimeError(f"NTFF antenna ports were not finalised: {sorted(missing)}")
        spectra = []
        for port_id in spec.port_ids:
            binding = registry[port_id]
            spectrum = evaluate_port_power_spectrum(
                binding.output,
                binding.grid,
                monitor.frequencies,
                window=self.transforms[transform_id].window,
            )
            spectra.append(replace(spectrum, port_id=port_id))
        result = combine_port_spectra(spectra, monitor.real_dtype, monitor.complex_dtype)
        self._port_cache[transform_id] = result
        return result

    def _time_result(self, spec: KSIRTimeRequestSpec) -> KSIRTimeReceiverResult:
        monitor, point_slice = self.time_bindings[spec.key]
        source = monitor.result
        cartesian = {component: values[point_slice] for component, values in source.fields.items()}
        if spec.coordinate_system == "spherical":
            coordinates = spec.spherical_coordinates
            fields = _project_time_fields(cartesian, spec.outputs, coordinates[:, 1], coordinates[:, 2])
        else:
            fields = MappingProxyType({output: _readonly(cartesian[output]) for output in spec.outputs})
        return KSIRTimeReceiverResult(
            output_id=spec.output_id,
            points=spec.points,
            times=source.times,
            time_origins=_readonly(source.time_origins[point_slice]),
            valid_lengths=_readonly(source.valid_lengths[point_slice], np.int64),
            fully_supported_lengths=_readonly(source.fully_supported_lengths[point_slice], np.int64),
            terminal_field_ratios=_readonly(source.terminal_field_ratios[point_slice]),
            terminal_decay_ok=_readonly(source.terminal_decay_ok[point_slice], bool),
            terminal_decay_threshold=source.terminal_decay_threshold,
            terminal_decay_window_samples=source.terminal_decay_window_samples,
            fields=fields,
            coordinate_system=spec.coordinate_system,
            time_origin=spec.time_origin,
            spherical_coordinates=spec.spherical_coordinates,
        )

    def _exact_cartesian(self, spec: KSIRFrequencyRequestSpec) -> dict:
        monitor = self.frequency_monitors[spec.transform_id]
        transform = self.transforms[spec.transform_id]
        compiled_surface = self.surfaces[transform.surface_id]
        dependencies = component_dependencies(spec.outputs)
        _validate_external_points(
            spec.points,
            {item: compiled_surface.surfaces[item] for item in dependencies},
            compiled_surface.closure,
        )
        values = {}
        for component in dependencies:
            data = monitor.surface_data[component]
            total = np.zeros(
                (monitor.frequencies.size, spec.points.shape[0]),
                dtype=monitor.complex_dtype,
            )
            for (
                _,
                positions,
                normals,
                areas,
                field,
                derivative,
            ) in compiled_surface.closure.transformed_faces(data.surface, data.field, data.normal_derivative):
                total += evaluate_exact_points_patches(
                    positions,
                    normals,
                    areas,
                    monitor.frequencies,
                    spec.points,
                    field,
                    derivative,
                    wave_speed=monitor.wave_speed,
                )
            values[component] = _readonly(total)
        return values

    def _frequency_result(self, spec: KSIRFrequencyRequestSpec):
        monitor = self.frequency_monitors[spec.transform_id]
        cartesian = self._exact_cartesian(spec)
        if spec.coordinate_system == "spherical":
            coordinates = spec.spherical_coordinates
            fields = MappingProxyType(
                _project_frequency_fields(cartesian, spec.outputs, coordinates[:, 1], coordinates[:, 2])
            )
        else:
            fields = MappingProxyType({output: _readonly(cartesian[output]) for output in spec.outputs})
        return KSIRFrequencyReceiverResult(
            output_id=spec.output_id,
            frequencies=monitor.frequencies,
            points=spec.points,
            fields=fields,
            coordinate_system=spec.coordinate_system,
            spherical_coordinates=spec.spherical_coordinates,
        )

    def _far_cartesian(self, transform_id, directions, components):
        """Evaluate requested far-zone Cartesian components by formulation."""

        monitor = self.frequency_monitors[transform_id]
        transform = self.transforms[transform_id]
        compiled_surface = self.surfaces[transform.surface_id]
        if transform.formulation == "planar_layered_equivalent_current":
            result = evaluate_layered_equivalent_current_far_zone(
                monitor.surface_data,
                monitor.frequencies,
                directions,
                self.layered_media[transform_id],
                origin=compiled_surface.origin,
                nthreads=monitor.nthreads,
            )
            vectors = {"E": result.electric, "H": result.magnetic}
            return {
                component: _readonly(vectors[component[0]][:, :, "xyz".index(component[1].lower())])
                for component in components
            }
        if transform.formulation == "equivalent_current":
            electric = evaluate_equivalent_current_far_zone(
                monitor.surface_data,
                monitor.frequencies,
                directions,
                origin=compiled_surface.origin,
                wave_speed=monitor.wave_speed,
                impedance=monitor.impedance,
                nthreads=monitor.nthreads,
            )
            magnetic = np.asarray(
                np.cross(directions[np.newaxis, :, :], electric) / monitor.impedance,
                dtype=monitor.complex_dtype,
            )
            vectors = {"E": electric, "H": magnetic}
            return {
                component: _readonly(vectors[component[0]][:, :, "xyz".index(component[1].lower())])
                for component in components
            }

        result = {}
        for component in components:
            data = monitor.surface_data[component]
            values, _ = _evaluate_component_with_closure(
                data.surface,
                data.field,
                data.normal_derivative,
                compiled_surface.closure,
                monitor.frequencies,
                directions,
                monitor.wave_speed,
                compiled_surface.origin,
                monitor.nthreads,
            )
            result[component] = values
        return result

    def _far_impedance(self, transform_id, directions):
        medium = self.layered_media.get(transform_id)
        if medium is None:
            return self.frequency_monitors[transform_id].impedance
        impedance, _ = observation_properties(
            self.frequency_monitors[transform_id].frequencies,
            directions,
            medium,
        )
        return np.asarray(impedance, dtype=self.frequency_monitors[transform_id].real_dtype)

    def _time_far_result(self, spec: NTFFTimeFarFieldRequestSpec):
        monitor, direction_slice = self.time_far_bindings[spec.key]
        source = monitor.result
        electric_theta = source.fields["Etheta"][direction_slice]
        electric_phi = source.fields["Ephi"][direction_slice]
        theta_basis = monitor.theta_basis[direction_slice]
        phi_basis = monitor.phi_basis[direction_slice]
        electric = (
            electric_theta[:, :, np.newaxis] * theta_basis[:, np.newaxis, :]
            + electric_phi[:, :, np.newaxis] * phi_basis[:, np.newaxis, :]
        )
        impedance = np.asarray(monitor.impedance)
        if impedance.ndim == 0:
            impedance_values = impedance
        else:
            impedance_values = impedance[direction_slice, np.newaxis]
        magnetic_theta = -electric_phi / impedance_values
        magnetic_phi = electric_theta / impedance_values
        magnetic = (
            magnetic_theta[:, :, np.newaxis] * theta_basis[:, np.newaxis, :]
            + magnetic_phi[:, :, np.newaxis] * phi_basis[:, np.newaxis, :]
        )
        fields = {}
        for output in spec.outputs:
            if output == "Etheta":
                values = electric_theta
            elif output == "Ephi":
                values = electric_phi
            elif output == "Htheta":
                values = magnetic_theta
            elif output == "Hphi":
                values = magnetic_phi
            elif output in ("Er", "Hr"):
                values = np.zeros_like(electric_theta)
            else:
                vector = electric if output.startswith("E") else magnetic
                values = vector[:, :, "xyz".index(output[1].lower())]
            fields[output] = _readonly(values, monitor.real_dtype)
        return NTFFTimeFarFieldResult(
            output_id=spec.output_id,
            times=source.times,
            theta=spec.theta,
            phi=spec.phi,
            directions=source.directions[direction_slice],
            fields=MappingProxyType(fields),
            terminal_field_ratios=_readonly(source.terminal_field_ratios[direction_slice], monitor.real_dtype),
            terminal_decay_ok=_readonly(source.terminal_decay_ok[direction_slice], bool),
            terminal_decay_threshold=source.terminal_decay_threshold,
            terminal_decay_window_samples=source.terminal_decay_window_samples,
        )

    def _far_result(self, spec: KSIRFarFieldRequestSpec):
        monitor = self.frequency_monitors[spec.transform_id]
        transform = self.transforms[spec.transform_id]
        compiled_surface = self.surfaces[transform.surface_id]
        directions = _readonly(
            spherical_directions(spec.theta, spec.phi, degrees=True),
            monitor.real_dtype,
        )
        dependencies = component_dependencies(spec.outputs)
        cartesian = self._far_cartesian(spec.transform_id, directions, dependencies)
        ordinary_outputs = [item for item in spec.outputs if item not in FAR_METRICS]
        fields = _project_frequency_fields(cartesian, ordinary_outputs, spec.theta, spec.phi)
        radiation_metrics = None
        port_metrics = None
        if any(item in spec.outputs for item in FAR_METRICS):
            electric = np.stack([cartesian[item] for item in ELECTRIC_COMPONENTS], axis=-1)
            impedance = self._far_impedance(spec.transform_id, directions)
            intensity = radiation_intensity(
                electric,
                spec.theta,
                spec.phi,
                impedance,
            )
            if "radiation_intensity" in spec.outputs:
                fields["radiation_intensity"] = _readonly(intensity, monitor.real_dtype)
            if any(item in spec.outputs for item in RADIATION_SUMMARY_OUTPUTS):
                radiation_metrics = self._radiation_metrics(spec.transform_id)
            if any(item in spec.outputs for item in DIRECTIVITY_OUTPUTS):
                directivity, directivity_dbi = directivity_from_intensity(
                    intensity,
                    radiation_metrics.radiated_power,
                )
                if "directivity" in spec.outputs:
                    fields["directivity"] = _readonly(directivity, monitor.real_dtype)
                if "directivity_dbi" in spec.outputs:
                    fields["directivity_dbi"] = _readonly(
                        directivity_dbi,
                        monitor.real_dtype,
                    )
            if any(item in spec.outputs for item in PORT_METRICS):
                port_metrics = self._port_metrics(spec.transform_id)
                if any(item in spec.outputs for item in GAIN_OUTPUTS):
                    gain, gain_dbi = directivity_from_intensity(
                        intensity,
                        port_metrics.accepted_power,
                    )
                    gain[~port_metrics.gain_valid] = np.nan
                    gain_dbi[~port_metrics.gain_valid] = np.nan
                    realized_gain, realized_gain_dbi = directivity_from_intensity(
                        intensity,
                        port_metrics.incident_power,
                    )
                    realized_gain[~port_metrics.realized_gain_valid] = np.nan
                    realized_gain_dbi[~port_metrics.realized_gain_valid] = np.nan
                    for name, values in (
                        ("gain", gain),
                        ("gain_dbi", gain_dbi),
                        ("realized_gain", realized_gain),
                        ("realized_gain_dbi", realized_gain_dbi),
                    ):
                        if name in spec.outputs:
                            fields[name] = _readonly(values, monitor.real_dtype)
                if any(item in spec.outputs for item in EFFICIENCY_OUTPUTS):
                    if radiation_metrics is None:
                        radiation_metrics = self._radiation_metrics(spec.transform_id)
                    radiation_efficiency = np.full(
                        monitor.frequencies.shape,
                        np.nan,
                        dtype=monitor.real_dtype,
                    )
                    total_efficiency = np.full_like(radiation_efficiency, np.nan)
                    radiation_efficiency[port_metrics.gain_valid] = (
                        radiation_metrics.radiated_power[port_metrics.gain_valid]
                        / port_metrics.accepted_power[port_metrics.gain_valid]
                    )
                    total_efficiency[port_metrics.realized_gain_valid] = (
                        radiation_metrics.radiated_power[port_metrics.realized_gain_valid]
                        / port_metrics.incident_power[port_metrics.realized_gain_valid]
                    )
                    efficiency_tolerance = max(
                        0.02,
                        512 * np.finfo(monitor.real_dtype).eps,
                    )
                    if np.any(radiation_efficiency[np.isfinite(radiation_efficiency)] > 1 + efficiency_tolerance):
                        logger.warning(
                            "NTFF radiation efficiency exceeds unity for output %s; "
                            "check the integration surface, time window, mesh, and "
                            "port definitions",
                            spec.output_id,
                        )
                    if "radiation_efficiency" in spec.outputs:
                        fields["radiation_efficiency"] = _readonly(radiation_efficiency)
                    if "total_efficiency" in spec.outputs:
                        fields["total_efficiency"] = _readonly(total_efficiency)
            if radiation_metrics is not None:
                radiation_metrics = _refine_radiation_maximum(
                    radiation_metrics,
                    intensity,
                    spec.theta,
                    spec.phi,
                )
            if "rcs" in spec.outputs:
                incident = monitor.result.incident_electric
                if incident is None:
                    raise RuntimeError("RCS output requires an NTFF surface enclosing one TFSF plane wave")
                incident_power = np.sum(np.abs(incident) ** 2, axis=1)
                tangential_squared = 2 * impedance * intensity
                rcs = np.full(tangential_squared.shape, np.nan, dtype=monitor.real_dtype)
                valid = monitor.rcs_valid if monitor.rcs_valid is not None else incident_power > 0
                rcs[valid] = 4 * np.pi * tangential_squared[valid] / incident_power[valid, np.newaxis]
                fields["rcs"] = _readonly(rcs)
        return KSIRFarFieldResult(
            output_id=spec.output_id,
            frequencies=monitor.frequencies,
            theta=spec.theta,
            phi=spec.phi,
            directions=directions,
            fields=MappingProxyType(fields),
            origin=compiled_surface.origin,
            radiation_metrics=radiation_metrics,
            port_metrics=port_metrics,
            rcs_valid=monitor.rcs_valid if "rcs" in spec.outputs else None,
        )

    def _write_surface_metadata(self, group, compiled: _CompiledSurface):
        first = next(iter(compiled.surfaces.values()))
        group.attrs["formulation"] = "shared_ntff_surface"
        group.attrs["logical_bounds"] = (*first.lower, *first.upper)
        group.attrs["physical_origin"] = compiled.origin
        group.attrs["closure"] = compiled.closure.name
        group.attrs["mathematically_closed"] = compiled.closure.mathematically_closed
        group.attrs["closure_exact"] = compiled.closure.exact
        group.attrs["omitted_faces"] = np.asarray(compiled.closure.omitted_faces, dtype="S5")
        group.attrs["symmetry_plane_faces"] = np.asarray(
            [plane.face for plane in compiled.closure.symmetry_planes], dtype="S5"
        )
        group.attrs["symmetry_plane_types"] = np.asarray(
            [plane.boundary_type for plane in compiled.closure.symmetry_planes],
            dtype="S3",
        )
        group.attrs["symmetry_plane_coordinates"] = np.asarray(
            [plane.coordinate for plane in compiled.closure.symmetry_planes],
            dtype=config.sim_config.dtypes["float_or_double"],
        )
        group.attrs["symmetry_image_count"] = compiled.closure.image_count

    @staticmethod
    def _write_fields(group, result):
        field_group = group.create_group("fields")
        for output, values in result.fields.items():
            field_group[output] = values

    @staticmethod
    def _write_exterior_regions(group, exterior, port_metrics, outputs):
        """Write requested planar-layered exterior-region summaries."""

        exterior_group = group.create_group("exterior_regions")
        exterior_group.attrs["stack_axis"] = exterior.axis
        exterior_group.attrs["region_order"] = np.asarray(
            ("positive_axis", "negative_axis"),
            dtype="S16",
        )
        exterior_group.attrs["directivity_normalization"] = "4*pi*U/P_radiated_total; not hemisphere normalized"
        exterior_group.attrs["spectral_power_units"] = "W s^2"
        exterior_group.attrs["impedance_units"] = "ohm"

        if "exterior_power" in outputs:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = exterior.radiated_power[0] / exterior.radiated_power[1]
                ratio_db = 10 * np.log10(ratio)
            exterior_group["positive_to_negative_power_ratio"] = ratio
            exterior_group["positive_to_negative_power_ratio_db"] = ratio_db

        for region, name in enumerate(("positive_axis", "negative_axis")):
            region_group = exterior_group.create_group(name)
            region_group.attrs["material_id"] = exterior.material_ids[region]
            region_group["relative_permittivity"] = exterior.relative_permittivity[region]
            region_group["relative_permeability"] = exterior.relative_permeability[region]
            region_group["impedance"] = exterior.impedance[region]

            if "exterior_power" in outputs:
                region_group["radiated_power"] = exterior.radiated_power[region]
                region_group["radiated_fraction"] = exterior.radiated_fraction[region]

            if "exterior_maximum" in outputs:
                region_group["maximum_radiation_intensity"] = exterior.maximum_intensity[region]
                region_group["maximum_directivity"] = exterior.maximum_directivity[region]
                region_group["maximum_directivity_dbi"] = exterior.maximum_directivity_dbi[region]
                region_group["maximum_theta"] = exterior.maximum_theta[region]
                region_group["maximum_phi"] = exterior.maximum_phi[region]

            if "exterior_efficiency" in outputs:
                accepted_efficiency = np.full_like(
                    exterior.radiated_power[region],
                    np.nan,
                )
                realized_efficiency = np.full_like(accepted_efficiency, np.nan)
                accepted_efficiency[port_metrics.gain_valid] = (
                    exterior.radiated_power[region, port_metrics.gain_valid]
                    / port_metrics.accepted_power[port_metrics.gain_valid]
                )
                realized_efficiency[port_metrics.realized_gain_valid] = (
                    exterior.radiated_power[region, port_metrics.realized_gain_valid]
                    / port_metrics.incident_power[port_metrics.realized_gain_valid]
                )
                maximum_gain, maximum_gain_dbi = directivity_from_intensity(
                    exterior.maximum_intensity[region, :, np.newaxis],
                    port_metrics.accepted_power,
                )
                maximum_realized_gain, maximum_realized_gain_dbi = directivity_from_intensity(
                    exterior.maximum_intensity[region, :, np.newaxis],
                    port_metrics.incident_power,
                )
                maximum_gain[~port_metrics.gain_valid] = np.nan
                maximum_gain_dbi[~port_metrics.gain_valid] = np.nan
                maximum_realized_gain[~port_metrics.realized_gain_valid] = np.nan
                maximum_realized_gain_dbi[~port_metrics.realized_gain_valid] = np.nan
                region_group["accepted_coupling_efficiency"] = accepted_efficiency
                region_group["realized_coupling_efficiency"] = realized_efficiency
                region_group["accepted_coupling_valid"] = port_metrics.gain_valid.astype(np.uint8)
                region_group["realized_coupling_valid"] = port_metrics.realized_gain_valid.astype(np.uint8)
                region_group["maximum_gain"] = maximum_gain[:, 0]
                region_group["maximum_gain_dbi"] = maximum_gain_dbi[:, 0]
                region_group["maximum_realized_gain"] = maximum_realized_gain[:, 0]
                region_group["maximum_realized_gain_dbi"] = maximum_realized_gain_dbi[:, 0]

    def write_hdf5(self, base_group) -> None:
        ntff_group = base_group.require_group("ntff")
        for surface_id, compiled in self.surfaces.items():
            if surface_id in ntff_group:
                raise ValueError(f"duplicate NTFF output group {surface_id!r}")
            surface_group = ntff_group.create_group(surface_id)
            self._write_surface_metadata(surface_group, compiled)

        for key, spec in self.time_requests.items():
            result = self.result_for(key)
            monitor, _ = self.time_bindings[key]
            group = base_group[f"ntff/{spec.surface_id}"].require_group("time").create_group(spec.output_id)
            group.attrs["coordinate_system"] = spec.coordinate_system
            group.attrs["time_origin"] = spec.time_origin
            group.attrs["outputs"] = np.asarray(spec.outputs, dtype="S20")
            group.attrs["solver"] = monitor.device_backend or "cpu"
            group.attrs["collection_backend"] = monitor.collection_backend
            group.attrs["terminal_decay_threshold"] = result.terminal_decay_threshold
            group.attrs["terminal_decay_window_samples"] = result.terminal_decay_window_samples
            group.attrs["raw_tail_policy"] = "stored_for_research_use; use fully_supported_lengths by default"
            group["points"] = result.points
            group["times"] = result.times
            group["time_origins"] = result.time_origins
            group["valid_lengths"] = result.valid_lengths
            group["fully_supported_lengths"] = result.fully_supported_lengths
            group["terminal_field_ratios"] = result.terminal_field_ratios
            group["terminal_decay_ok"] = result.terminal_decay_ok
            if result.spherical_coordinates is not None:
                group["spherical_coordinates"] = result.spherical_coordinates
            self._write_fields(group, result)

        for key, spec in self.time_far_requests.items():
            result = self.result_for(key)
            monitor, _ = self.time_far_bindings[key]
            group = base_group[f"ntff/{spec.surface_id}"].require_group("time_far_field").create_group(spec.output_id)
            layered_transform = self.layered_time_transforms.get(spec.transform_id)
            if layered_transform is None:
                group.attrs["formulation"] = "equivalent_current_1997"
            else:
                group.attrs["formulation"] = layered_transform.formulation
                group.attrs["transform_id"] = layered_transform.transform_id
                group.attrs["background_id"] = layered_transform.background_id
                group.attrs["impulse_tolerance"] = layered_transform.impulse_tolerance
                group.attrs["max_impulses"] = layered_transform.max_impulses
            group.attrs["coordinate_system"] = "spherical"
            group.attrs["range_normalized"] = True
            group.attrs["normalization"] = (
                "r * field at reduced time t - r/c_observation"
                if layered_transform is not None
                else "r * field at reduced time t - r/c"
            )
            group.attrs["interpolation"] = "linear"
            group.attrs["solver"] = monitor.device_backend or "cpu"
            group.attrs["collection_backend"] = monitor.collection_backend
            group.attrs["outputs"] = np.asarray(spec.outputs, dtype="S20")
            group.attrs["terminal_decay_threshold"] = result.terminal_decay_threshold
            group.attrs["terminal_decay_window_samples"] = result.terminal_decay_window_samples
            group.attrs["retarded_window_policy"] = "only bins supported by every integration-surface patch are stored"
            group["times"] = result.times
            group["theta"] = result.theta
            group["phi"] = result.phi
            group["directions"] = result.directions
            group["terminal_field_ratios"] = result.terminal_field_ratios
            group["terminal_decay_ok"] = result.terminal_decay_ok
            if layered_transform is not None:
                medium = self.layered_time_media[layered_transform.transform_id]
                layered_group = group.create_group("layered_background")
                layered_group.attrs["axis"] = medium.axis
                layered_group.attrs[
                    "ordering"
                ] = "materials and descending interfaces run from positive to negative axis"
                layered_group["interfaces"] = medium.interfaces
                layered_group["material_ids"] = np.asarray(medium.material_ids, dtype="S64")
                layered_group["relative_permittivity"] = np.real(medium.relative_permittivity[0])
                layered_group["relative_permeability"] = np.real(medium.relative_permeability[0])
                if medium.termination is not None:
                    termination_group = layered_group.create_group("termination")
                    termination_group.attrs["kind"] = medium.termination.kind
                    termination_group.attrs["side"] = medium.termination.side
                    termination_group.attrs["position"] = medium.termination.position
                group["observation_material_index"] = monitor.observation_material_index
                group["observation_impedance"] = monitor.impedance
                group["observation_wave_speed"] = monitor.wave_speed
                impulse_counts = group.create_dataset("impulse_counts", data=monitor.impulse_counts)
                discarded_sums = group.create_dataset(
                    "discarded_path_amplitude_sums",
                    data=monitor.discarded_path_amplitude_sums,
                )
                response_order = np.asarray(("Vi_e", "Vv_e", "Vi_h", "Vv_h"), dtype="S8")
                impulse_counts.attrs["response_order"] = response_order
                discarded_sums.attrs["response_order"] = response_order
            self._write_fields(group, result)

        for transform_id, transform in self.transforms.items():
            monitor = self.frequency_monitors[transform_id]
            group = base_group[f"ntff/{transform.surface_id}"].require_group("frequency").create_group(transform_id)
            group.attrs["window"] = transform.window
            if transform.window == "hann_end":
                group.attrs["window_taper_fraction"] = HANN_END_FRACTION
            group.attrs["formulation"] = transform.formulation
            group.attrs["phasor_time_sign"] = PHASOR_TIME_DEPENDENCE
            group.attrs["forward_transform_sign"] = FORWARD_TRANSFORM_KERNEL
            group.attrs["green_radial_sign"] = OUTGOING_GREEN_RADIAL_FACTOR
            group.attrs["wave_speed"] = monitor.wave_speed
            group.attrs["impedance"] = monitor.impedance
            group.attrs["precision"] = monitor.precision
            group.attrs["solver"] = monitor.solver_backend
            group.attrs["collection_backend"] = monitor.collection_backend
            group["frequencies"] = monitor.frequencies
            medium = self.layered_media.get(transform_id)
            if medium is not None:
                layered_group = group.create_group("layered_background")
                layered_group.attrs["background_id"] = transform.background_id
                layered_group.attrs["axis"] = medium.axis
                layered_group.attrs[
                    "ordering"
                ] = "materials and descending interfaces run from positive to negative axis"
                layered_group.attrs[
                    "phasor_convention"
                ] = "exp(+j*omega*t); passive loss has negative imaginary constitutive part"
                layered_group["interfaces"] = medium.interfaces
                layered_group["material_ids"] = np.asarray(medium.material_ids, dtype="S64")
                layered_group["relative_permittivity"] = medium.relative_permittivity
                layered_group["relative_permeability"] = medium.relative_permeability
                if medium.termination is not None:
                    termination_group = layered_group.create_group("termination")
                    termination_group.attrs["kind"] = medium.termination.kind
                    termination_group.attrs["side"] = medium.termination.side
                    termination_group.attrs["position"] = medium.termination.position
            if monitor.plane_wave_metadata is not None:
                monitor.write_rcs_metadata(group)
                plane_wave_group = group.create_group("plane_wave")
                for name, value in monitor.plane_wave_metadata.items():
                    plane_wave_group.attrs[name] = value
            if transform.save_surface_dft:
                dft_group = group.create_group("surface_dft")
                for component, data in monitor.surface_data.items():
                    component_group = dft_group.create_group(component)
                    component_group.attrs["compatibility_signature"] = data.compatibility_signature
                    component_group.attrs["grid_origin"] = data.surface.grid_origin
                    component_group.attrs["logical_lower"] = data.surface.lower
                    component_group.attrs["logical_upper"] = data.surface.upper
                    component_group.attrs["grid_spacing"] = data.surface.grid_spacing
                    component_group.attrs["field_shape"] = data.surface.field_shape
                    component_group["field"] = data.field
                    component_group["normal_derivative"] = data.normal_derivative
                    component_group["patch_positions"] = data.surface.patch_positions
                    component_group["patch_normals"] = data.surface.normals
                    component_group["area_weights"] = data.surface.area_weights

        for key, spec in self.frequency_requests.items():
            result = self.result_for(key)
            transform = self.transforms[spec.transform_id]
            parent = base_group[f"ntff/{transform.surface_id}/frequency/{spec.transform_id}"].require_group("receivers")
            group = parent.create_group(spec.output_id)
            group.attrs["coordinate_system"] = spec.coordinate_system
            group.attrs["range_normalized"] = False
            group.attrs["outputs"] = np.asarray(spec.outputs, dtype="S20")
            group["points"] = result.points
            if result.spherical_coordinates is not None:
                group["spherical_coordinates"] = result.spherical_coordinates
            self._write_fields(group, result)

        for key, spec in self.far_requests.items():
            result = self.result_for(key)
            transform = self.transforms[spec.transform_id]
            parent = base_group[f"ntff/{transform.surface_id}/frequency/{spec.transform_id}"].require_group("far_field")
            group = parent.create_group(spec.output_id)
            if result.rcs_valid is not None:
                group["rcs_valid"] = parent.parent["rcs_valid"]
            write_far_field_geometry(
                group, result.theta, result.phi, result.directions, spec.outputs,
                layered=spec.transform_id in self.layered_media,
            )
            if result.radiation_metrics is not None:
                metrics = result.radiation_metrics
                write_radiation_metrics(group, metrics)
                if any(output in EXTERIOR_OUTPUTS for output in spec.outputs):
                    if metrics.exterior is None:
                        raise RuntimeError("planar-layered exterior metrics were requested but not calculated")
                    self._write_exterior_regions(
                        group,
                        metrics.exterior,
                        result.port_metrics,
                        spec.outputs,
                    )
            if result.port_metrics is not None:
                write_port_metrics(group, result.port_metrics)
            self._write_fields(group, result)


def _associate_plane_wave(monitor, surfaces, lower, upper, grid, requested_index):
    active = _active_plane_waves(grid)
    if requested_index is not None:
        if not isinstance(requested_index, (int, np.integer)):
            raise ValueError("NTFF plane_wave_index must be an integer")
        if requested_index not in active:
            raise ValueError("NTFF plane_wave_index is not valid or selects an inactive source")
        candidates = [(requested_index, active[requested_index])]
    else:
        candidates = []
        for index, plane_wave in active.items():
            corners = np.asarray(plane_wave.corners)
            if np.all(lower < corners[:3]) and np.all(upper > corners[3:]):
                candidates.append((index, plane_wave))
        if len(candidates) > 1:
            raise ValueError(
                "NTFF surface encloses multiple plane waves; select plane_wave_index " "through the Python API"
            )
    if not candidates:
        if active:
            raise ValueError("NTFF surface must enclose the TFSF box of every discrete plane-wave source")
        return
    index, plane_wave = candidates[0]
    corners = np.asarray(plane_wave.corners)
    if not (np.all(lower < corners[:3]) and np.all(upper > corners[3:])):
        raise ValueError("NTFF surface must enclose the selected TFSF box")
    correction_lower = corners[:3] - 1
    correction_upper = corners[3:]
    for surface in surfaces.values():
        for face in surface.faces:
            samples = np.concatenate((face.inside_indices, face.outside_indices))
            coordinates = samples[:, face.normal_axis]
            if face.normal_sign < 0:
                clear = np.all(coordinates < correction_lower[face.normal_axis])
            else:
                clear = np.all(coordinates > correction_upper[face.normal_axis])
            if not clear:
                raise ValueError(
                    f"NTFF {surface.component} {face.face_id} samples touch the "
                    "TFSF correction stencil; move the surface at least one cell away"
                )
    monitor.associate_plane_wave(plane_wave, grid.dl, index)


def compile_ntff_outputs(model, grid) -> Optional[NTFFCompiledOutputs]:
    """Compile declarative NTFF commands after Yee material construction."""

    surface_specs = getattr(grid, "ntff_surface_specs", {})
    ksir_transform_specs = dict(getattr(grid, "ksir_transform_specs", {}))
    equivalent_transform_specs = dict(getattr(grid, "ntff_transform_specs", {}))
    layered_transform_specs = dict(getattr(grid, "ntff_layered_transform_specs", {}))
    layered_time_transform_specs = dict(getattr(grid, "ntff_layered_time_transform_specs", {}))
    layered_background_specs = dict(getattr(grid, "ntff_layered_background_specs", {}))

    def validate_open_observation(background, directions, output_id):
        normal = directions[:, "xyz".index(background.axis)]
        if background.material_ids[0] == "pec" and np.any(normal > 0):
            raise ValueError(
                f"layered NTFF output {output_id!r} cannot observe through the " "positive-axis PEC termination"
            )
        if background.material_ids[-1] == "pec" and np.any(normal < 0):
            raise ValueError(
                f"layered NTFF output {output_id!r} cannot observe through the " "negative-axis PEC termination"
            )

    transform_id_sets = (
        set(ksir_transform_specs),
        set(equivalent_transform_specs),
        set(layered_transform_specs),
        set(layered_time_transform_specs),
    )
    duplicate_transform_ids = set()
    for index, ids in enumerate(transform_id_sets):
        for other in transform_id_sets[index + 1 :]:
            duplicate_transform_ids.update(ids & other)
    if duplicate_transform_ids:
        raise ValueError(f"NTFF transform IDs must be globally unique: {sorted(duplicate_transform_ids)}")
    transform_specs = {
        **ksir_transform_specs,
        **equivalent_transform_specs,
        **layered_transform_specs,
    }
    time_requests = list(getattr(grid, "ksir_time_requests", ()))
    frequency_requests = list(getattr(grid, "ksir_frequency_requests", ()))
    ksir_far_requests = list(getattr(grid, "ksir_far_field_requests", ()))
    equivalent_far_requests = list(getattr(grid, "ntff_far_field_requests", ()))
    far_requests = ksir_far_requests + equivalent_far_requests
    time_far_requests = list(getattr(grid, "ntff_time_far_field_requests", ()))
    ksir_antenna_port_specs = dict(getattr(grid, "ksir_antenna_port_specs", {}))
    equivalent_antenna_port_specs = dict(getattr(grid, "ntff_antenna_port_specs", {}))
    antenna_port_specs = dict(ksir_antenna_port_specs)
    for transform_id, spec in equivalent_antenna_port_specs.items():
        if transform_id in antenna_port_specs:
            raise ValueError(f"NTFF transform {transform_id!r} has duplicate antenna-port associations")
        antenna_port_specs[transform_id] = spec
    if not (
        surface_specs
        or transform_specs
        or time_requests
        or frequency_requests
        or far_requests
        or time_far_requests
        or layered_time_transform_specs
    ):
        return None
    # A surface is a reusable definition, not by itself an output request.
    if not (
        transform_specs
        or layered_time_transform_specs
        or time_requests
        or frequency_requests
        or far_requests
        or time_far_requests
    ):
        return None
    if config.sim_config.general["solver"] not in ("cpu", "cuda", "opencl", "metal"):
        raise ValueError("the reusable NTFF interface supports CPU, CUDA, OpenCL, and Metal solvers")
    if config.get_model_config().mode != "3D":
        raise ValueError("the reusable NTFF interface currently supports only 3-D models")
    for transform in transform_specs.values():
        if transform.surface_id not in surface_specs:
            raise ValueError(
                f"NTFF transform {transform.transform_id!r} refers to unknown surface " f"{transform.surface_id!r}"
            )
    for transform in layered_transform_specs.values():
        if transform.background_id not in layered_background_specs:
            raise ValueError(
                f"layered NTFF transform {transform.transform_id!r} refers to unknown "
                f"background {transform.background_id!r}"
            )
    for transform in layered_time_transform_specs.values():
        if transform.surface_id not in surface_specs:
            raise ValueError(
                f"layered time NTFF transform {transform.transform_id!r} refers to unknown "
                f"surface {transform.surface_id!r}"
            )
        if transform.background_id not in layered_background_specs:
            raise ValueError(
                f"layered time NTFF transform {transform.transform_id!r} refers to unknown "
                f"background {transform.background_id!r}"
            )
    for request in time_requests:
        if request.surface_id not in surface_specs:
            raise ValueError(
                f"KSIR time receiver {request.output_id!r} refers to unknown surface " f"{request.surface_id!r}"
            )
    for request in time_far_requests:
        if request.surface_id not in surface_specs:
            raise ValueError(
                f"NTFF time far field {request.output_id!r} refers to unknown surface " f"{request.surface_id!r}"
            )
        if request.transform_id is not None:
            if request.transform_id not in layered_time_transform_specs:
                raise ValueError(
                    f"layered NTFF time output {request.output_id!r} refers to unknown "
                    f"transform {request.transform_id!r}"
                )
            transform = layered_time_transform_specs[request.transform_id]
            if transform.surface_id != request.surface_id:
                raise ValueError("layered NTFF time request and transform surfaces differ")
            background = layered_background_specs[transform.background_id]
            directions = spherical_directions(request.theta, request.phi, degrees=True)
            validate_open_observation(background, directions, request.output_id)
            normal_axis = "xyz".index(background.axis)
            if np.any(np.abs(directions[:, normal_axis]) <= 1e-8):
                raise ValueError(
                    f"layered NTFF time output {request.output_id!r} contains an exact "
                    f"grazing direction relative to the {background.axis}-axis"
                )
    for request in frequency_requests + far_requests:
        if request.transform_id not in transform_specs:
            raise ValueError(
                f"NTFF output {request.output_id!r} refers to unknown transform " f"{request.transform_id!r}"
            )
        if hasattr(request, "outputs") and any(output in EXTERIOR_OUTPUTS for output in request.outputs):
            if request.transform_id not in layered_transform_specs:
                raise ValueError(
                    f"NTFF output {request.output_id!r} requests planar-layered "
                    "exterior metrics from a non-layered transform"
                )
            exterior_background = layered_background_specs[layered_transform_specs[request.transform_id].background_id]
            if "pec" in exterior_background.material_ids:
                raise ValueError(
                    f"layered NTFF output {request.output_id!r} cannot request two-exterior "
                    "metrics from a PEC-terminated background"
                )
        background = layered_background_specs.get(getattr(transform_specs[request.transform_id], "background_id", None))
        if background is not None and hasattr(request, "theta"):
            directions = spherical_directions(request.theta, request.phi, degrees=True)
            validate_open_observation(background, directions, request.output_id)
            normal_axis = "xyz".index(background.axis)
            if np.any(np.abs(directions[:, normal_axis]) <= 1e-8):
                raise ValueError(
                    f"layered NTFF output {request.output_id!r} contains an exact "
                    f"grazing direction relative to the {background.axis}-axis"
                )

    for transform in ksir_transform_specs.values():
        omit_faces = surface_specs[transform.surface_id].omit_faces
        if omit_faces:
            raise ValueError(
                f"KSIR/Ramahi transform {transform.transform_id!r} requires all six "
                f"physical faces; surface {transform.surface_id!r} omits {omit_faces}"
            )
    for request in time_requests:
        omit_faces = surface_specs[request.surface_id].omit_faces
        if omit_faces:
            raise ValueError(
                f"KSIR/Ramahi time receiver {request.output_id!r} requires all six "
                f"physical faces; surface {request.surface_id!r} omits {omit_faces}"
            )

    port_normalized_transforms = {
        request.transform_id for request in far_requests if any(output in PORT_METRICS for output in request.outputs)
    }
    available_port_ids = model_port_ids(model) if antenna_port_specs else ()
    eigenmode_port_registry = {}
    if equivalent_antenna_port_specs:
        for port_grid in (model.G, *model.subgrids):
            prefix = "" if port_grid is model.G else f"{port_grid.name}/"
            for output in getattr(port_grid, "eigenmodeports", ()):
                eigenmode_port_registry[f"{prefix}{output.output_id}"] = output
    for transform_id, antenna_spec in antenna_port_specs.items():
        unknown = set(antenna_spec.port_ids) - set(available_port_ids)
        if unknown:
            raise ValueError(
                f"NTFF antenna-port group for transform {transform_id!r} refers "
                f"to unknown port IDs {sorted(unknown)}; available ports are "
                f"{list(available_port_ids)}"
            )
    for transform_id, antenna_spec in equivalent_antenna_port_specs.items():
        transform = transform_specs[transform_id]
        for port_id in antenna_spec.port_ids:
            output = eigenmode_port_registry.get(port_id)
            if output is None:
                continue
            try:
                frequency_subset_indices(output.frequency, transform.frequencies)
            except ValueError as exc:
                raise ValueError(
                    f"NTFF transform {transform_id!r} frequencies must be a subset "
                    f"of eigenmode port {port_id!r} DFT frequencies"
                ) from exc
    for transform_id in port_normalized_transforms:
        if transform_id not in antenna_port_specs:
            raise ValueError(
                f"NTFF transform {transform_id!r} requests port-normalized antenna metrics "
                "without an antenna-port association"
            )
        transform = transform_specs[transform_id]
        if transform.window != "rectangular":
            raise ValueError(
                f"NTFF transform {transform_id!r} requests port-normalized antenna metrics "
                f"with window {transform.window!r}; antenna normalization requires rectangular"
            )

        expected_ids = available_port_ids
        requested_ids = set(antenna_port_specs[transform_id].port_ids)
        missing = set(expected_ids) - requested_ids
        if missing:
            raise ValueError(
                f"NTFF antenna-port group for transform {transform_id!r} must "
                f"include every physical port; missing {sorted(missing)}"
            )
        monitored_voltage_sources = set()
        voltage_sources = []
        network_terminals = []
        active_nonport = []
        for source_grid in (model.G, *model.subgrids):
            monitored_voltage_sources.update(monitor.source for monitor in getattr(source_grid, "port_monitors", ()))
            voltage_sources.extend(getattr(source_grid, "voltagesources", ()))
            waveforms = {w.ID: w for w in getattr(source_grid, "waveforms", ())}
            network_terminals.extend(
                t for t in getattr(source_grid, "networkterminals", ())
                if t.excited and active_yee_drive(t, waveforms)
            )
            collections = ("hertziandipoles", "magneticdipoles", "discreteplanewaves")
            if transform.formulation == "ksir":
                collections += ("eigenmodesources",)
            active_nonport.extend(
                source for key in collections for source in getattr(source_grid, key, ())
                if active_yee_drive(source, waveforms)
            )
        unmonitored_voltage_sources = [source for source in voltage_sources if source not in monitored_voltage_sources]
        if unmonitored_voltage_sources:
            raise ValueError(
                "antenna gain requires an automatic port output for every voltage source; "
                f"found {len(unmonitored_voltage_sources)} unmonitored source(s)"
            )

        unmonitored_network_sources = [
            source for source in network_terminals if source not in monitored_voltage_sources
        ]
        if unmonitored_network_sources:
            raise ValueError(
                "antenna gain requires a #network_port for every excited "
                "#network_terminal; found "
                f"{len(unmonitored_network_sources)} unmonitored source(s)"
            )

        if active_nonport:
            raise ValueError(
                "antenna gain cannot be normalised while active non-port sources "
                f"contribute to the field; found {len(active_nonport)} source(s)"
            )

    needed_surface_ids = {item.surface_id for item in transform_specs.values()}
    needed_surface_ids.update(item.surface_id for item in layered_time_transform_specs.values())
    needed_surface_ids.update(item.surface_id for item in time_requests)
    needed_surface_ids.update(item.surface_id for item in time_far_requests)
    real_dtype = config.sim_config.dtypes["float_or_double"]
    mpi_grid = grid if hasattr(grid, "comm") else None
    global_size = grid.global_size if mpi_grid is not None else grid.size
    field_shape = tuple(int(value + 1) for value in global_size)
    compiled_surfaces = {}
    for surface_id in needed_surface_ids:
        spec = surface_specs[surface_id]
        closure = _resolve_surface_closure(spec, grid, real_dtype)
        surfaces = MappingProxyType(
            {
                component: closure.apply_quadrature(
                    build_component_surface(
                        component,
                        spec.lower,
                        spec.upper,
                        grid.dl,
                        field_shape,
                        excluded_faces=closure.omitted_faces,
                        grid_origin=domain_origin(grid),
                        real_dtype=real_dtype,
                    )
                )
                for component in COMPONENTS
            }
        )
        limits = _surface_pml_limits(grid)
        _validate_pml_samples(surface_id, surfaces, limits)
        origin = surface_reference_origin(spec, grid, real_dtype)
        compiled_surfaces[surface_id] = _CompiledSurface(
            spec=spec,
            closure=closure,
            surfaces=surfaces,
            origin=origin,
            pml_limits=limits,
        )

    if mpi_grid is not None:
        from gprMax.ntff.mpi import localise_surfaces

        local_surfaces = {
            surface_id: localise_surfaces(compiled.surfaces, grid) for surface_id, compiled in compiled_surfaces.items()
        }
    else:
        local_surfaces = {surface_id: compiled.surfaces for surface_id, compiled in compiled_surfaces.items()}

    all_equivalent_transform_specs = {
        **equivalent_transform_specs,
        **layered_transform_specs,
    }
    for transform in all_equivalent_transform_specs.values():
        closure = compiled_surfaces[transform.surface_id].closure
        if closure.image_count != 1:
            raise ValueError("equivalent-current NTFF does not yet support symmetry-completed " "surfaces")
    for request in time_far_requests:
        closure = compiled_surfaces[request.surface_id].closure
        if closure.image_count != 1:
            raise ValueError("equivalent-current time-domain NTFF does not support " "symmetry-completed surfaces")
        if closure.omitted_faces:
            transform = layered_time_transform_specs.get(request.transform_id)
            background = layered_background_specs.get(transform.background_id) if transform is not None else None
            if background is None or "pec" not in background.material_ids:
                raise ValueError(
                    "equivalent-current time-domain NTFF may omit only the face "
                    "coincident with a declared PEC layered termination"
                )
            positive_termination = background.material_ids[0] == "pec"
            expected_face = background.axis + ("max" if positive_termination else "0")
            termination_position = float(
                background.interfaces[0] if positive_termination else background.interfaces[-1]
            )
            surface = surface_specs[request.surface_id]
            axis_index = "xyz".index(background.axis)
            surface_index = surface.upper[axis_index] if positive_termination else surface.lower[axis_index]
            surface_position = float(domain_origin(grid)[axis_index] + surface_index * grid.dl[axis_index])
            tolerance = max(1e-12, 64 * np.finfo(real_dtype).eps * max(1.0, abs(surface_position)))
            if closure.omitted_faces != (expected_face,) or not np.isclose(
                surface_position,
                termination_position,
                rtol=0,
                atol=tolerance,
            ):
                raise ValueError(
                    "a PEC-terminated layered time transform may omit exactly its "
                    f"{expected_face!r} face at {termination_position:g} m"
                )

    _validate_ntff_subgrid_enclosure(model, compiled_surfaces)

    open_equivalent_surface_ids = {
        transform.surface_id
        for transform in all_equivalent_transform_specs.values()
        if compiled_surfaces[transform.surface_id].closure.omitted_faces
    }
    for _surface_id in sorted(open_equivalent_surface_ids):
        warnings.warn(OPEN_HUYGENS_SURFACE_WARNING, RuntimeWarning, stacklevel=2)

    material_registry = {material.ID: material for material in grid.materials}

    def resolve_background(background):
        material_ids = list(background.material_ids)
        interfaces = list(background.interfaces)
        termination = None
        if material_ids[0] == "pec":
            termination = LayeredTermination("pec", "positive", float(interfaces[0]))
            material_ids = material_ids[1:]
            interfaces = interfaces[1:]
        elif material_ids[-1] == "pec":
            termination = LayeredTermination("pec", "negative", float(interfaces[-1]))
            material_ids = material_ids[:-1]
            interfaces = interfaces[:-1]
        materials = [material_registry[material_id] for material_id in material_ids]
        return tuple(material_ids), tuple(interfaces), termination, materials

    layered_media = {}
    for transform_id, transform in layered_transform_specs.items():
        background = layered_background_specs[transform.background_id]
        material_ids, interfaces, termination, materials = resolve_background(background)
        eps, mu = material_constitutive_arrays(materials, transform.frequencies)
        medium = LayeredMedium(
            axis=background.axis,
            interfaces=np.asarray(interfaces, dtype=real_dtype),
            material_ids=material_ids,
            relative_permittivity=np.asarray(eps, dtype=config.sim_config.dtypes["complex"]),
            relative_permeability=np.asarray(mu, dtype=config.sim_config.dtypes["complex"]),
            termination=termination,
        )
        medium.validate(np.asarray(transform.frequencies))
        layered_media[transform_id] = medium

    layered_time_media = {}
    for transform_id, transform in layered_time_transform_specs.items():
        background = layered_background_specs[transform.background_id]
        material_ids, interfaces, termination, materials = resolve_background(background)
        invalid = []
        for material in materials:
            if (
                material.se != 0
                or material.sm != 0
                or getattr(material, "poles", 0) > 0
                or getattr(material, "inclusive_conductivity", 0) != 0
            ):
                invalid.append(material.ID)
        if invalid:
            raise ValueError(
                "direct time-domain layered NTFF requires lossless, nondispersive materials; "
                f"invalid material IDs are {invalid}. Use #ntff_layered_frequency instead."
            )
        eps = np.asarray([[material.er for material in materials]], dtype=np.complex128)
        mu = np.asarray([[material.mr for material in materials]], dtype=np.complex128)
        medium = LayeredMedium(
            axis=background.axis,
            interfaces=np.asarray(interfaces, dtype=real_dtype),
            material_ids=material_ids,
            relative_permittivity=np.asarray(eps, dtype=config.sim_config.dtypes["complex"]),
            relative_permeability=np.asarray(mu, dtype=config.sim_config.dtypes["complex"]),
            termination=termination,
        )
        medium.validate(np.asarray((1.0,)))
        layered_time_media[transform_id] = medium

    writer = NTFFCompiledOutputs(
        model,
        grid,
        compiled_surfaces,
        transform_specs,
        time_requests,
        frequency_requests,
        far_requests,
        antenna_port_specs,
        time_far_requests,
        layered_media=layered_media,
        layered_time_transforms=layered_time_transform_specs,
        layered_time_media=layered_time_media,
    )

    groups = {}
    for request in time_requests:
        groups.setdefault((request.surface_id, request.time_origin), []).append(request)
    for group_index, ((surface_id, time_origin), requests) in enumerate(groups.items()):
        compiled = compiled_surfaces[surface_id]
        dependencies = []
        points = []
        offset = 0
        for request in requests:
            for component in component_dependencies(request.outputs):
                if component not in dependencies:
                    dependencies.append(component)
            points.append(request.points)
            stop = offset + request.points.shape[0]
            writer.time_bindings[request.key] = (None, slice(offset, stop))
            offset = stop
        point_array = _readonly(np.concatenate(points), real_dtype)
        selected_surfaces = {item: local_surfaces[surface_id][item] for item in dependencies}
        _, wave_speed, _ = _background_properties(selected_surfaces, compiled.closure, grid)
        monitor = KSIRTimeDomainMonitor(
            f"_ksir_time_{surface_id}_{group_index}",
            selected_surfaces,
            point_array,
            grid.dt,
            grid.iterations,
            real_dtype=real_dtype,
            wave_speed=wave_speed,
            nthreads=config.get_model_config().ompthreads,
            time_origin=time_origin,
            device_backend=(
                config.sim_config.general["solver"]
                if config.sim_config.general["solver"] in ("cuda", "opencl", "metal")
                else None
            ),
            closure=compiled.closure,
            mpi_comm=None if mpi_grid is None else grid.comm,
        )
        monitor.managed_output = True
        grid.ntff_monitors.append(monitor)
        for request in requests:
            _, point_slice = writer.time_bindings[request.key]
            writer.time_bindings[request.key] = (monitor, point_slice)

    time_far_groups = {}
    for request in time_far_requests:
        grouping_key = (
            ("layered", request.transform_id)
            if request.transform_id is not None
            else ("homogeneous", request.surface_id)
        )
        time_far_groups.setdefault(grouping_key, []).append(request)
    for group_index, (grouping_key, requests) in enumerate(time_far_groups.items()):
        formulation, identifier = grouping_key
        if formulation == "layered":
            time_transform = layered_time_transform_specs[identifier]
            surface_id = time_transform.surface_id
        else:
            time_transform = None
            surface_id = identifier
        compiled = compiled_surfaces[surface_id]
        theta = []
        phi = []
        offset = 0
        for request in requests:
            theta.append(request.theta)
            phi.append(request.phi)
            stop = offset + request.theta.size
            writer.time_far_bindings[request.key] = (None, slice(offset, stop))
            offset = stop
        common = dict(
            name=f"_ntff_time_far_{surface_id}_{group_index}",
            lower=compiled.spec.lower,
            upper=compiled.spec.upper,
            spacing=grid.dl,
            grid_origin=domain_origin(grid),
            field_shape=field_shape,
            dt=grid.dt,
            iterations=grid.iterations,
            theta=np.concatenate(theta),
            phi=np.concatenate(phi),
            origin=compiled.origin,
            real_dtype=real_dtype,
            nthreads=config.get_model_config().ompthreads,
            mpi_grid=mpi_grid,
        )
        if time_transform is None:
            _, wave_speed, impedance = _background_properties(local_surfaces[surface_id], compiled.closure, grid)
            monitor = EquivalentCurrentTimeMonitor(
                **common,
                wave_speed=wave_speed,
                impedance=impedance,
                device_backend=(
                    config.sim_config.general["solver"]
                    if config.sim_config.general["solver"] in ("cuda", "opencl", "metal")
                    else None
                ),
            )
        else:
            monitor = LayeredEquivalentCurrentTimeMonitor(
                **common,
                medium=layered_time_media[time_transform.transform_id],
                impulse_tolerance=time_transform.impulse_tolerance,
                max_impulses=time_transform.max_impulses,
                device_backend=(
                    config.sim_config.general["solver"]
                    if config.sim_config.general["solver"] in ("cuda", "opencl", "metal")
                    else None
                ),
            )
        monitor.surfaces = compiled.surfaces
        monitor.closure = compiled.closure
        grid.ntff_monitors.append(monitor)
        for request in requests:
            _, direction_slice = writer.time_far_bindings[request.key]
            writer.time_far_bindings[request.key] = (monitor, direction_slice)

    for transform_id, transform in transform_specs.items():
        compiled = compiled_surfaces[transform.surface_id]
        dependencies = []
        related = [item for item in frequency_requests if item.transform_id == transform_id] + [
            item for item in far_requests if item.transform_id == transform_id
        ]
        if (
            transform.formulation
            in (
                "equivalent_current",
                "planar_layered_equivalent_current",
            )
            or not related
        ):
            dependencies = list(COMPONENTS)
        else:
            for request in related:
                for component in component_dependencies(request.outputs):
                    if component not in dependencies:
                        dependencies.append(component)
        selected_surfaces = {item: local_surfaces[transform.surface_id][item] for item in dependencies}
        layered_medium = layered_media.get(transform_id)
        if layered_medium is None:
            exterior_wave_speed = None
            exterior_impedance = None
        else:
            exterior_er = float(np.real(layered_medium.relative_permittivity[0, 0]))
            exterior_mr = float(np.real(layered_medium.relative_permeability[0, 0]))
            exterior_wave_speed = c / np.sqrt(exterior_er * exterior_mr)
            exterior_impedance = np.sqrt(mu_0 * exterior_mr / (epsilon_0 * exterior_er))
        monitor = KSIRFrequencyDomainMonitor(
            f"_ntff_frequency_{transform_id}",
            selected_surfaces,
            transform.frequencies,
            (0.0,),
            (0.0,),
            grid.dt,
            grid.iterations,
            real_dtype=real_dtype,
            complex_dtype=config.sim_config.dtypes["complex"],
            nthreads=config.get_model_config().ompthreads,
            solver_backend=config.sim_config.general["solver"],
            origin=compiled.origin,
            window=transform.window,
            save_surface_dft=transform.save_surface_dft,
            rcs_incident_floor_db=transform.rcs_incident_floor_db,
            exterior_index_bounds=compiled.pml_limits,
            closure=compiled.closure,
            wave_speed=exterior_wave_speed,
            impedance=exterior_impedance,
            allow_mixed_materials=layered_medium is not None,
            mpi_comm=None if mpi_grid is None else grid.comm,
            mpi_grid=mpi_grid,
            global_surfaces=(None if mpi_grid is None else {item: compiled.surfaces[item] for item in dependencies}),
        )
        if (
            transform.formulation
            in (
                "equivalent_current",
                "planar_layered_equivalent_current",
            )
            and compiled.closure.omitted_faces
        ):
            monitor.external_source_faces = compiled.closure.omitted_faces
        _associate_plane_wave(
            monitor,
            {item: compiled.surfaces[item] for item in dependencies},
            np.asarray(compiled.spec.lower),
            np.asarray(compiled.spec.upper),
            grid,
            transform.plane_wave_index,
        )
        monitor.managed_output = True
        grid.ntff_monitors.append(monitor)
        monitor.requests_rcs = any("rcs" in request.outputs for request in related)
        monitor.requests_port_metrics = transform_id in port_normalized_transforms
        writer.frequency_monitors[transform_id] = monitor

    for owner in getattr(grid, "ksir_request_owners", {}).values():
        owner._compiled_outputs = writer
    for transform_id, owner in getattr(grid, "ksir_transform_owners", {}).items():
        owner._compiled_outputs = writer
    for owner in getattr(grid, "ntff_request_owners", {}).values():
        owner._compiled_outputs = writer
    for transform_id, owner in getattr(grid, "ntff_transform_owners", {}).items():
        owner._compiled_outputs = writer
    for transform_id, owner in getattr(grid, "ntff_layered_transform_owners", {}).items():
        owner._compiled_outputs = writer
    for transform_id, owner in getattr(grid, "ntff_layered_time_transform_owners", {}).items():
        owner._compiled_outputs = writer
    grid.ntff_output_writers.append(writer)
    return writer
