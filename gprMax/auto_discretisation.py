"""Estimate Yee spacings from a Python scene before any grid allocation."""

from fractions import Fraction
from math import ceil, isfinite, lcm, prod

import h5py
import numpy as np
import psutil
from scipy.constants import c, mu_0

from .convergence import Convergence
from .dgtd.user_objects import _frequency
from .dispersion import diagnostic_frequencies
from .material_database import load_material_spec
from .materials import DispersiveMaterial
from .user_objects import cmds_multiuse as multi
from .user_objects import cmds_singleuse as single
from .user_objects.cmds_geometry.add_grass import AddGrass
from .user_objects.cmds_geometry.add_surface_water import AddSurfaceWater
from .user_objects.cmds_geometry.box import Box
from .user_objects.cmds_geometry.cone import Cone
from .user_objects.cmds_geometry.cylinder import Cylinder
from .user_objects.cmds_geometry.cylindrical_sector import CylindricalSector
from .user_objects.cmds_geometry.fractal_box import FractalBox
from .user_objects.cmds_geometry.geometry_objects_read import GeometryObjectsRead
from .user_objects.cmds_geometry.plate import Plate
from .user_objects.cmds_geometry.triangle import Triangle


def _voxel_spacing(scene):
    """Preserve the exact pitch of fixed geometry arrays. No resampling is supported."""
    spacing = None
    for obj in scene.geometry_objects:
        if not isinstance(obj, GeometryObjectsRead):
            continue
        path = obj.kwargs["geofile"]
        with h5py.File(path, "r") as geometry:
            raw = geometry.attrs.get("dx_dy_dz")
            if raw is None or isinstance(raw, h5py.Empty):
                raise ValueError(f"Cannot infer Discretisation. Geometry file {path!r} has no dx_dy_dz.")
            value = single.Discretisation(raw).validated_spacing()
        if spacing is not None and spacing != value:
            raise ValueError(
                "GeometryObjectsRead files have conflicting dx_dy_dz spacings. Re-export at one pitch."
            )
        spacing = value
    return spacing


def _database_medium(params):
    spec = load_material_spec(params["database"], params["material"])
    medium = DispersiveMaterial(0, params.get("id") or params["material"])
    medium.er, medium.se = spec.relative_permittivity, spec.electric_conductivity
    medium.mr, medium.sm = spec.relative_permeability, spec.magnetic_conductivity
    medium.type, medium.poles = spec.model, len(spec.poles)
    for pole in spec.poles:
        if spec.model in ("debye", "lorentz"):
            medium.deltaer.append(pole["relative_permittivity_difference"])
        if spec.model == "debye":
            medium.tau.append(pole["relaxation_time_s"])
        elif spec.model == "lorentz":
            medium.tau.append(pole["resonance_frequency_hz"])
            medium.alpha.append(pole["damping_coefficient_per_s"])
        elif spec.model == "drude":
            medium.tau.append(pole["plasma_frequency_hz"])
            medium.alpha.append(pole["collision_frequency_per_s"])
        else:
            medium.inclusive_w.append(pole["w_per_s"])
            medium.inclusive_q.append(pole["q_per_s"])
            medium.inclusive_conductivity = spec.inclusive_conductivity
    return medium


def _media(scene):
    """Construct temporary material laws without requiring or changing a running model."""
    media = {"free_space": DispersiveMaterial(0, "free_space")}
    for obj in scene.grid_objects:
        p = obj.kwargs
        if isinstance(obj, multi.Material):
            m = DispersiveMaterial(0, p["id"])
            m.er, m.se, m.mr, m.sm = (float(p[k]) for k in ("er", "se", "mr", "sm"))
        elif isinstance(obj, multi.MaterialFromDatabase):
            m = _database_medium(p)
        elif isinstance(obj, multi.MaterialRange):
            m = DispersiveMaterial(0, p["id"])
            m.er, m.se = p["er_upper"], p["sigma_upper"]
            m.mr, m.sm = p["mr_upper"], p["ro_upper"]
        else:
            continue
        media[m.ID] = m

    dispersion = (multi.AddDebyeDispersion, multi.AddLorentzDispersion, multi.AddDrudeDispersion)
    for obj in scene.grid_objects:
        if not isinstance(obj, dispersion):
            continue
        p = obj.kwargs
        poles = multi._validate_dispersion_definition(obj, **p)
        for name in p["material_ids"]:
            if name not in media:
                raise ValueError(f"Cannot infer Discretisation for unknown material {name!r}")
            m = media[name]
            m.poles = poles
            m.deltaer = p.get("er_delta", ())
            m.tau = p.get("tau", p.get("omega", ()))
            m.alpha = p.get("delta", p.get("alpha", ()))
            if isinstance(obj, multi.AddDebyeDispersion):
                m.type = "debye"
            elif isinstance(obj, multi.AddLorentzDispersion):
                m.type = "lorentz"
            else:
                m.type = "drude"

    return [m for m in media.values() if not m.is_pec and not m.is_pmc]


def _wavelength_step(scene, maximum_frequency):
    # Sample resonances as well as the upper band edge. Separate electric and
    # magnetic maxima also cover diagonal media assembled from different IDs.
    materials = _media(scene)
    frequencies = diagnostic_frequencies(materials, maximum_frequency)
    permittivity = np.ones_like(frequencies)
    permeability = np.ones_like(frequencies)
    for medium in materials:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            epsilon = medium.calculate_er(frequencies)
            mu = medium.mr + medium.sm / (2j * np.pi * frequencies * mu_0)
        permittivity = np.maximum(permittivity, np.abs(epsilon))
        permeability = np.maximum(permeability, np.abs(mu))
    # Generated soil bins are unavailable until the geometry is built. Use
    # static water as a conservative initial estimate for wet soil and water.
    if any(isinstance(obj, multi.SoilPeplinski) for obj in scene.grid_objects) or any(
        isinstance(obj, AddSurfaceWater) for obj in scene.geometry_objects
    ):
        permittivity = np.maximum(permittivity, DispersiveMaterial.waterer)
    if any(isinstance(obj, AddGrass) for obj in scene.geometry_objects):
        permittivity = np.maximum(permittivity, DispersiveMaterial.grasser)
    peak = np.max(frequencies * np.sqrt(permittivity * permeability))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Cannot infer Discretisation from non-finite material response in the design band")
    return c / (10 * peak)


def _feature_steps(scene, max_step):
    """Keep two cells across a positive extent and four across a diameter."""
    steps = np.full(3, max_step)
    for obj in scene.geometry_objects:
        p = obj.kwargs
        if isinstance(obj, (Box, FractalBox, Plate, Triangle)):
            vertices = [p["p1"], p["p2"]]
            if isinstance(obj, Triangle):
                vertices.append(p["p3"])
            for i, axis in enumerate(zip(*vertices)):
                if not all(isfinite(x) for x in axis):
                    continue
                # Only a triangle's normal needs to resolve its extrusion.
                span = max(axis) - min(axis) or p.get("thickness", 0)
                if span > 0:
                    steps[i] = min(steps[i], span / 2)
            continue

        # An axial cylinder or frustum may be much thinner than its radius.
        axial = None
        if isinstance(obj, (Cylinder, Cone)):
            changed = [i for i, (x, y) in enumerate(zip(p["p1"], p["p2"])) if x != y]
            if len(changed) == 1:
                axial = changed[0]
                span = abs(p["p2"][axial] - p["p1"][axial])
        elif isinstance(obj, CylindricalSector) and p["normal"].lower() in ("x", "y", "z"):
            axial = "xyz".index(p["normal"].lower())
            span = abs(p["extent2"] - p["extent1"])
        if axial is not None and span > 0:
            steps[axial] = min(steps[axial], span / 2)

        # ThinWire.radius is a subcell radius and must not refine the grid.
        for i, key in enumerate(("xr", "yr", "zr")):
            if i == axial:
                continue
            for name in (key, "r", "r1", "r2", "wire_radius"):
                if name in p and p[name] > 0:
                    steps[i] = min(steps[i], p[name] / 2)
    return steps


def _padding(scene):
    widths = np.zeros(6)
    counts = np.full(6, 10)
    for obj in scene.single_use_objects:
        if isinstance(obj, single.PMLProps):
            obj = obj.pml_thickness
        if not isinstance(obj, single.PMLThickness):
            continue
        if obj.thickness_m is not None:
            widths[:] = obj.thickness_m
            counts[:] = 0
        else:
            values = np.atleast_1d(obj.thickness)
            if values.shape not in ((1,), (6,)) or values.dtype.kind not in "iu" or np.any(values < 0):
                raise ValueError("PMLThickness requires one or six non-negative integer cell counts")
            counts[:] = values
    symmetry = (o.kwargs.get("face") for o in scene.grid_objects if isinstance(o, multi.SymmetryBoundary))
    disabled = single.PMLThickness.disabled_indices(None, symmetry)
    widths[disabled] = counts[disabled] = 0
    return widths, counts


def _clear_point_sources(scene, extent, counts, steps):
    # Leave one cell between each point sample and a count-based absorber.
    # A fixed physical PML cannot be moved by changing the discretisation.
    for obj in scene.grid_objects:
        if isinstance(obj, multi.RxArray):
            points = (obj.lower_point, obj.upper_point)
        elif getattr(obj, "point", None) is not None:
            points = (obj.point,) if getattr(obj, "p2", None) is None else (obj.point, obj.p2)
        else:
            continue
        for point in points:
            for i, (x, length) in enumerate(zip(point, extent)):
                if not isfinite(length) or not 0 < x < length:
                    continue
                if counts[i]:
                    steps[i] = min(steps[i], x / (counts[i] + 1))
                if counts[i + 3]:
                    steps[i] = min(steps[i], (length - x) / (counts[i + 3] + 1))


def _check_grid_size(extent, steps):
    # The model's full memory estimate happens after geometry allocation. Even
    # single precision needs six fields, six IDs, one solid ID and 18 flags.
    cells = [ceil(v / step) if isfinite(v) else 1 for v, step in zip(extent, steps)]
    bytes_per_cell = 6 * 4 + 6 * 4 + 4 + 18
    if max(cells) > np.iinfo(np.int32).max or bytes_per_cell * prod(cells) > psutil.virtual_memory().total:
        raise ValueError(
            f"Automatic FDTD Discretisation would require {cells} cells along x, y, z. "
            "Check units, smallest features and PML alignment or supply explicit Discretisation."
        )


def infer_spacing(scene) -> tuple[float, float, float]:
    """Estimate (dx, dy, dz) in metres without mutating the scene.

    Fixed voxel data determines the spacing, otherwise use the same design
    band as automatic DGTD sizing. Round active cell counts up to preserve
    the domain lengths and allow for inside-domain PML.
    The invariant layer uses the finest active spacing. This is a starting
    resolution and the normal dispersion and stability checks still apply.
    """
    domains = [o for o in scene.single_use_objects if isinstance(o, single.Domain)]
    if len(domains) != 1:
        raise ValueError("Automatic Discretisation requires exactly one FDTD Domain")
    extent = single._validate_real_triple(domains[0], domains[0].domain_size, "domain sizes")
    if not all(v > 0 for v in extent) or sum(not isfinite(v) for v in extent) > 1:
        raise ValueError("Automatic Discretisation needs positive extents with at most one infinite axis")

    fixed = _voxel_spacing(scene)
    if fixed is not None:
        _check_grid_size(extent, fixed)
        return fixed

    # A DGTD child can supply the only drive, or the highest frequency on the host.
    children = (obj for region in scene.dgtd_regions for obj in region.children)
    objects = (*scene.grid_objects, *scene.output_objects, *children)
    policy = next((o for o in scene.domain_settings if isinstance(o, Convergence)), None)
    frequency = _frequency(objects, policy)
    if frequency is None or not isfinite(frequency) or frequency <= 0:
        raise ValueError(
            "Cannot infer FDTD Discretisation without a design band. Specify Discretisation(p1=...) "
            "or supply a band-limited Waveform, EigenmodeBand or analysis frequencies."
        )

    steps = _feature_steps(scene, _wavelength_step(scene, frequency))
    widths, counts = _padding(scene)
    _clear_point_sources(scene, extent, counts, steps)
    for i, length in enumerate(extent):
        if not isfinite(length):
            steps[i] = np.inf
            continue
        # Keep twelve interior cells plus any count-based absorbing layers.
        min_cells = int(counts[i]) + int(counts[i + 3]) + 12
        multiple = 1
        for width in widths[i::3]:
            if width > 0:
                # Explicit metric PML faces must lie on grid planes.
                ratio = Fraction(float(width / length)).limit_denominator(1_000_000)
                multiple = lcm(multiple, ratio.denominator)
        n = max(min_cells, ceil(length / steps[i]))
        size = multiple * ((n + multiple - 1) // multiple)
        steps[i] = length / size
        for width in widths[i::3]:
            count = width / steps[i]
            if width > 0 and (round(count) == 0 or abs(count - round(count)) > 1e-7):
                raise ValueError(
                    "Automatic Discretisation cannot fit the metric PML to whole cells. "
                    "Supply explicit Discretisation or PMLThickness in cells."
                )
    _check_grid_size(extent, steps)
    return tuple(float(min(steps) if not isfinite(v) else step) for v, step in zip(extent, steps))
