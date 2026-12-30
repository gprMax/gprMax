"""Resolve planar backgrounds on DG elements and retain them for HDF5 replay."""

from types import SimpleNamespace

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

from gprMax.ntff.antenna import (
    SphericalQuadrature,
    directivity_from_intensity,
    spherical_quadrature,
)
from gprMax.ntff.evaluator import spherical_directions
from gprMax.ntff.frequency_domain import _decoded
from gprMax.ntff.interface import ExteriorRadiationMetrics, NTFFCompiledOutputs
from gprMax.ntff.layered import (
    AXIS_BASES,
    LayeredMedium,
    LayeredTermination,
    material_constitutive_arrays,
    observation_properties,
)

FORMULATION = "planar_layered_equivalent_current"


def resolve(op, backgrounds, transform, *, time=False):
    """Resolve background material names against the actual model's material table."""
    background = backgrounds.get(transform.background_id)
    if background is None:
        raise ValueError(f"Unknown DGTD NTFF layered background {transform.background_id!r}")
    ids = background.material_ids
    interfaces = np.asarray(background.interfaces, dtype=float)
    if not ids or len(interfaces) != len(ids) - 1:
        raise ValueError("DGTD layered background requires one fewer interface than materials")
    termination = None
    if "pec" in ids:
        if len(ids) < 2 or ids.count("pec") != 1 or "pec" not in (ids[0], ids[-1]):
            raise ValueError("DGTD layered NTFF permits a single terminal PEC")
        if ids[0] == "pec":
            termination = LayeredTermination("pec", "positive", interfaces[0])
            ids, interfaces = ids[1:], interfaces[1:]
        else:
            termination = LayeredTermination("pec", "negative", interfaces[-1])
            ids, interfaces = ids[:-1], interfaces[:-1]
    try:
        materials = [op.bulk.materials_by_id[name] for name in ids]
    except KeyError as exc:
        raise ValueError(f"Unknown DGTD layered material {exc.args[0]!r}") from exc
    if any(m.directional_materials or m.is_pec or m.is_pmc for m in materials):
        raise ValueError("DGTD layered NTFF requires isotropic material layers")
    if time:
        if not 0 < float(transform.impulse_tolerance) < 1:
            raise ValueError("DGTD layered impulse_tolerance must lie between zero and one")
        if (
            isinstance(transform.max_impulses, (bool, np.bool_))
            or not isinstance(transform.max_impulses, (int, np.integer))
            or transform.max_impulses < 2
        ):
            raise ValueError("DGTD layered max_impulses must be an integer of at least two")
        if any(
            m.se or m.sm or getattr(m, "poles", 0) or getattr(m, "inclusive_conductivity", 0)
            for m in materials
        ):
            raise ValueError("Direct time layered NTFF requires lossless nondispersive materials")
        frequencies = [1.0]
        eps = np.array([[m.er for m in materials]], dtype=complex)
        mu = np.array([[m.mr for m in materials]], dtype=complex)
    else:
        frequencies = np.asarray(transform.frequencies, dtype=float)
        if (
            frequencies.ndim != 1
            or not frequencies.size
            or not np.all(np.isfinite(frequencies))
            or np.any(frequencies <= 0)
        ):
            raise ValueError("Layered DGTD NTFF requires positive frequencies")
        eps, mu = material_constitutive_arrays(materials, frequencies)
    medium = LayeredMedium(background.axis, interfaces, ids, eps, mu, termination)
    medium.validate(frequencies)
    return medium


def check_trace(op, trace, pairs, outside, physical):
    """Check the declared stack along the integral and in the surrounding mesh."""
    medium = trace.medium
    axis = "xyz".index(medium.axis)
    surface = trace.surface
    lo, hi = surface.lower_bound[axis], surface.upper_bound[axis]
    tol = 64 * np.finfo(float).eps * max(abs(lo), abs(hi), hi - lo)
    terminal = medium.termination
    if terminal is not None:
        positive = terminal.side == "positive"
        delta = terminal.position - hi if positive else lo - terminal.position
        if delta < -tol:
            raise ValueError("DGTD NTFF surface extends beyond the declared PEC termination")
        if trace.omitted:
            face = medium.axis + ("max" if positive else "0")
            if set(trace.omitted) != {face} or abs(delta) > tol:
                raise ValueError("Only the face coincident with the PEC termination may be omitted")
    elif trace.omitted:
        raise ValueError("DGTD layered NTFF needs a closed surface or one terminal PEC face")
    if any(min(abs(interface - lo), abs(interface - hi)) <= tol for interface in medium.interfaces):
        raise ValueError("A DGTD NTFF face cannot coincide with a dielectric interface")

    names = np.asarray([m[0].ID for m in op.bulk.axes])
    layer_ids = np.asarray(medium.material_ids)

    def check(elements, z):
        layer = np.searchsorted(-medium.interfaces, -z)
        if np.any(names[op.bulk.groups[elements]] != layer_ids[layer]):
            raise ValueError(
                "The DGTD mesh on and outside the NTFF surface must match the layered background"
            )

    for elements in (pairs.inside, pairs.outside):
        check(elements[pairs.rows], trace.xyz[:, axis])
    # Classify both extrema just inside each exterior tetrahedron. Nodes exactly
    # on a shared interface belong to both adjacent materials.
    z = physical[outside, :, axis]
    if z.size:
        check(outside, z.min(axis=1) + tol)
        check(outside, z.max(axis=1) - tol)


def quadrature(monitor, radius):
    """Rotate the polar axis onto the layer normal so no node falls at grazing."""
    medium = monitor.medium
    exterior = (-1, 0)
    if medium.termination is not None:
        exterior = (-1,) if medium.termination.side == "positive" else (0,)
    er = medium.relative_permittivity[:, exterior].real
    mr = medium.relative_permeability[:, exterior].real
    kmax = np.max((2 * np.pi / c) * monitor.frequencies[:, None] * np.sqrt(er * mr))
    quad = spherical_quadrature(radius, kmax, float, include_equator=False)
    local = spherical_directions(quad.theta, quad.phi, degrees=True)
    keep = np.ones(len(local), dtype=bool)
    if medium.termination is not None:
        keep = local[:, 2] < 0 if medium.termination.side == "positive" else local[:, 2] > 0
    x, y, z = (local[keep] @ AXIS_BASES[medium.axis]).T
    return SphericalQuadrature(
        np.rad2deg(np.arccos(z)),
        np.rad2deg(np.arctan2(y, x)) % 360,
        quad.weights[keep],
        quad.theta_order,
        quad.phi_order,
        radius,
    )


def check_observation(monitor, theta, phi, outputs):
    medium = monitor.medium
    directions = spherical_directions(theta, phi, degrees=True)
    if np.any(abs(directions[:, "xyz".index(medium.axis)]) < 1e-8):
        raise ValueError("Layered DGTD NTFF does not support exact grazing directions")
    observation_properties(monitor.frequencies, directions, medium)
    if "rcs" in outputs:
        raise ValueError("DGTD RCS requires a homogeneous incident background")


def write_background(group, background_id, medium, *, time=False):
    background = group.create_group("layered_background")
    background.attrs.update(
        background_id=background_id,
        axis=medium.axis,
        ordering="materials and descending interfaces run from positive to negative axis",
    )
    background["interfaces"] = medium.interfaces
    background["material_ids"] = np.asarray([name.encode() for name in medium.material_ids])
    for key in ("relative_permittivity", "relative_permeability"):
        values = getattr(medium, key)
        background[key] = values[0].real if time else values
    terminal = medium.termination
    if terminal is not None:
        background.create_group("termination").attrs.update(
            kind=terminal.kind,
            side=terminal.side,
            position=terminal.position,
        )


def read_background(group, frequencies):
    background = group["layered_background"]
    terminal = None
    if "termination" in background:
        attrs = background["termination"].attrs
        terminal = LayeredTermination(
            _decoded(attrs["kind"]), _decoded(attrs["side"]), attrs["position"]
        )
    medium = LayeredMedium(
        _decoded(background.attrs["axis"]),
        np.asarray(background["interfaces"], dtype=float),
        tuple(_decoded(name) for name in background["material_ids"][:]),
        np.asarray(background["relative_permittivity"], dtype=complex),
        np.asarray(background["relative_permeability"], dtype=complex),
        terminal,
    )
    medium.validate(frequencies)
    return medium


def write_time_metadata(group, monitor, transform):
    group.attrs.update(
        formulation=FORMULATION + "_time",
        transform_id=transform.ID,
        background_id=transform.background_id,
        impulse_tolerance=transform.impulse_tolerance,
        max_impulses=transform.max_impulses,
    )
    write_background(group, transform.background_id, monitor.medium, time=True)
    group["observation_impedance"] = monitor.impedance
    group["observation_wave_speed"] = monitor.wave_speed
    for key in ("observation_material_index", "impulse_counts", "discarded_path_amplitude_sums"):
        group[key] = getattr(monitor, key)


def write_exteriors(far, outputs, medium, quad, quad_intensity, power, theta, phi, intensity):
    """Integrate hemispheres separately, refining maxima with the requested cut."""
    axis = "xyz".index(medium.axis)
    angles = np.concatenate((quad.theta, theta)), np.concatenate((quad.phi, phi))
    positive = spherical_directions(*angles, degrees=True)[:, axis] > 0
    samples = np.concatenate((quad_intensity, intensity), axis=1)
    powers, maxima = [], []
    for region in (positive, ~positive):
        mask = region[: len(quad.weights)]
        powers.append(quad_intensity[:, mask] @ quad.weights[mask])
        maxima.append(np.flatnonzero(region)[np.argmax(samples[:, region], axis=1)])
    powers = np.asarray(powers)
    peaks = samples[np.arange(len(power)), maxima]
    directivity, dbi = directivity_from_intensity(peaks.T, power)
    eps = medium.relative_permittivity[:, [0, -1]].T
    mu = medium.relative_permeability[:, [0, -1]].T
    metrics = ExteriorRadiationMetrics(
        medium.axis,
        (medium.material_ids[0], medium.material_ids[-1]),
        eps,
        mu,
        np.sqrt(mu_0 * mu.real / (epsilon_0 * eps.real)),
        powers,
        powers / np.where(power > 0, power, np.nan),
        peaks,
        directivity.T,
        dbi.T,
        angles[0][maxima],
        angles[1][maxima],
    )
    port = None
    if "exterior_efficiency" in outputs:
        port = SimpleNamespace(**{name: values[:] for name, values in far["port_power"].items()})
    NTFFCompiledOutputs._write_exterior_regions(far, metrics, port, outputs)
