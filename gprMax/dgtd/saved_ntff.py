"""Reevaluate field components from native surface and contour quadrature in HDF5."""

from types import MappingProxyType

import numpy as np

from gprMax.ntff.conventions import (
    FORWARD_TRANSFORM_KERNEL,
    OUTGOING_GREEN_RADIAL_FACTOR,
    PHASOR_TIME_DEPENDENCE,
)
from gprMax.ntff.equivalent_currents import (
    EquivalentCurrentPhasors,
    evaluate_love_currents,
)
from gprMax.ntff.evaluator import spherical_directions
from gprMax.ntff.frequency_domain import KSIRSavedFarField, _angles, _decoded, _readonly
from gprMax.ntff.layered import evaluate_layered_currents

from . import layered_ntff

_SIGNS = {
    "phasor_time_sign": PHASOR_TIME_DEPENDENCE,
    "forward_transform_sign": FORWARD_TRANSFORM_KERNEL,
    "green_radial_sign": OUTGOING_GREEN_RADIAL_FACTOR,
}


def write_conventions(group, origin, omitted=()):
    """Record the original phase reference in metres and closure of the integral."""
    group.attrs.update(
        **_SIGNS,
        origin=origin,
        closure="open" if omitted else "closed",
        range_exponent=0.5 if group.attrs["formulation"] == "cylindrical" else 1.0,
    )
    if omitted:
        group.attrs["omitted_faces"] = omitted


def _array(group, key, shape, dtype=float):
    # The shared compiled quadrature evaluator trusts the shapes supplied by
    # its caller. Check all dimensions, including the phasor axes, on input.
    if key not in group or group[key].shape != shape:
        raise ValueError(f"Invalid saved DGTD {key}, expected shape {shape}")
    data = group[key][:]
    if (
        data.dtype.kind not in "fciu"
        or not np.isfinite(data).all()
        or np.iscomplexobj(data) != (dtype is complex)
    ):
        raise ValueError(f"Invalid saved DGTD {key} values")
    if key in ("area_weights", "length_weights") and np.any(data <= 0):
        raise ValueError(f"Invalid saved DGTD {key}, expected positive weights")
    return np.ascontiguousarray(data, dtype=dtype)


def _cylindrical(surface, k, directions, positions, normals, origin, impedance):
    from .waves2d import cylindrical_electric

    axes = tuple(surface.attrs["axes"])
    if axes not in ((0, 1), (1, 2), (2, 0)):
        raise ValueError("Invalid saved DGTD in-plane axes")
    normal = 3 - sum(axes)
    scalar = _decoded(surface.attrs["scalar_component"])
    if scalar not in ("E" + "xyz"[normal], "H" + "xyz"[normal]):
        raise ValueError("Invalid saved DGTD scalar component")
    shape = (len(k), len(positions))
    return cylindrical_electric(
        k,
        directions,
        axes,
        positions[:, axes] - origin[list(axes)],
        normals[:, axes],
        _array(surface, "length_weights", (len(positions),)),
        _array(surface, "scalar", shape, complex),
        _array(surface, "normal_derivative", shape, complex),
        scalar[0] == "E",
        impedance,
    )


def evaluate_saved_dgtd(group, theta, phi, origin):
    """Return Cartesian E/H for a product of angles in degrees, in frequency-major order."""
    attrs = group.attrs
    for key, expected in _SIGNS.items():
        # Earlier native files had fixed signs and no explicit convention fields.
        if (
            _decoded(attrs.get(key, expected if "range_exponent" not in attrs else None))
            != expected
        ):
            raise ValueError(f"saved surface convention {key!r} is incompatible")
    if origin is None and "origin" not in attrs:
        raise ValueError("Supply origin in metres for a legacy DGTD surface without a phase origin")
    origin = np.array(attrs["origin"] if origin is None else origin, dtype=float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("origin must contain three finite values")
    theta, phi = np.meshgrid(
        _angles("theta", theta, float), _angles("phi", phi, float), indexing="ij"
    )
    theta, phi = _readonly(theta.ravel()), _readonly(phi.ravel())
    directions = _readonly(spherical_directions(theta, phi, degrees=True))
    surface = group["surface_dft"]
    count = len(surface["positions"])
    positions = _array(surface, "positions", (count, 3))
    normals = _array(surface, "normals", (count, 3))
    freq = _array(group, "frequencies", (len(group["frequencies"]),))
    if not count or not freq.size or min(freq) < 0:
        raise ValueError("Empty or invalid saved DGTD quadrature")
    formulation = _decoded(attrs["formulation"])
    expected_exponent = 0.5 if formulation == "cylindrical" else 1.0
    if attrs.get("range_exponent", expected_exponent) != expected_exponent:
        raise ValueError("Incompatible saved DGTD range exponent")
    if formulation != layered_ntff.FORMULATION:
        speed = attrs["wave_speed"]
        impedance = attrs["impedance"]
        if not all(np.isfinite(val) and val > 0 for val in (speed, impedance)):
            raise ValueError("Invalid saved wave speed or impedance")
    if formulation == "ksir":
        from . import ksir

        shape = (len(freq), count, 6)
        traces = tuple(
            _array(surface, key, shape, complex) for key in ("field", "normal_derivative")
        )
        electric, magnetic = ksir.far_fields(
            positions,
            normals,
            _array(surface, "area_weights", (count,)),
            freq,
            directions,
            traces,
            origin,
            speed,
        )
    elif formulation == "cylindrical":
        if min(freq) <= 0:
            raise ValueError("Cylindrical radiation requires positive frequencies")
        electric = _cylindrical(
            surface, 2 * np.pi * freq / speed, directions, positions, normals, origin, impedance
        )
    elif formulation in ("equivalent_current", layered_ntff.FORMULATION):
        shape = (len(freq), count, 3)
        currents = EquivalentCurrentPhasors(
            positions,
            normals,
            _array(surface, "area_weights", (count,)),
            _array(surface, "electric_current", shape, complex),
            _array(surface, "magnetic_current", shape, complex),
        )
        if formulation == layered_ntff.FORMULATION:
            medium = layered_ntff.read_background(group, freq)
            result = evaluate_layered_currents(currents, freq, directions, medium, origin=origin)
            electric, magnetic = result.electric, result.magnetic
        else:
            electric = evaluate_love_currents(
                currents, freq, directions, origin=origin, wave_speed=speed, impedance=impedance
            )
    else:
        raise ValueError(f"Unsupported saved DGTD formulation {formulation!r}")
    if formulation in ("cylindrical", "equivalent_current"):
        magnetic = np.cross(directions, electric) / impedance
    fields = {
        label + axis: _readonly(values[..., j])
        for label, values in (("E", electric), ("H", magnetic))
        for j, axis in enumerate("xyz")
    }
    # Older 3D files may have omitted a face without recording that fact.
    default = "closed" if formulation == "cylindrical" else "unknown"
    closure = _decoded(attrs.get("closure", default))
    return KSIRSavedFarField(
        _readonly(freq),
        theta,
        phi,
        directions,
        _readonly(origin),
        MappingProxyType(fields),
        closure,
        closure in ("closed", "symmetry"),
    )
