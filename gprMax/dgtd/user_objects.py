"""Geometry, physics-controlled mesh and time integration for nodal DG."""

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np

from ..convergence import Convergence
from . import (
    MAX_FIELD_ORDER,
    STANDALONE_INTEGRATORS,
    SUBGRID_INTEGRATORS,
    _geometry_origin,
    _MeshSizing,
    _RegionSpec,
    _validate_courant,
    _validate_geometry_order,
    _validate_interface_matching,
    _validate_lts_levels,
    _validate_receiver_trace,
)

from .step_geometry import STEPGeometry

# (elements per material wavelength, interface/bulk ratio, growth, points/circle).
# Preset resolution is calibrated for P2 and is held fixed for polynomial-order studies.
_PRESETS = {
    "extremely_coarse": (2, 0.90, 1.85, 8),
    "extra_coarse": (2.5, 0.85, 1.70, 10),
    "coarser": (3, 0.80, 1.60, 12),
    "coarse": (4, 0.70, 1.50, 16),
    "normal": (5, 0.60, 1.40, 24),
    "fine": (6.5, 0.55, 1.35, 28),
    "finer": (8, 0.50, 1.30, 32),
    "extra_fine": (10, 0.45, 1.25, 40),
    "extremely_fine": (12, 0.40, 1.20, 48),
}


@dataclass(frozen=True)
class GmshGeometry:
    """A named Gmsh CAD model (.geo) or an already meshed model (.msh).

    Physical volumes in 3D and surfaces in 2D select materials. Boundary
    surfaces in 3D and curves in 2D select PEC, PMC, interior interfaces,
    Yee coupling or an opaque surface impedance. Maps override these names.
    An imported .msh retains the linear, quadratic or cubic map stored in the file.
    length_scale converts CAD coordinates to metres. origin places the CAD
    origin in global metres: global_point = origin + length_scale * cad_point.
    """

    path: Path | str
    materials: dict = field(default_factory=dict)
    boundaries: dict = field(default_factory=dict)
    length_scale: float = 1.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "origin", _geometry_origin(self.origin))


@dataclass(frozen=True)
class DGTDMesh:
    """Physics-controlled Gmsh target sizes. Length overrides are in metres.

    Set preset=None to use the sizing fields of an imported Gmsh CAD file.
    Presets adjust the wavelength, wall, curvature and growth controls together.
    Explicit controls override the corresponding preset component. max_frequency
    is in Hz and defaults to the highest source/analysis band declared on the owner.
    min_size floors the requested target; Gmsh may make smaller elements to fit CAD.
    geometry_order="auto" fits the CAD with the field degree up to cubic.
    Supply 1, 2 or 3 to choose the geometry independently of the field order.
    elements_per_attenuation_length optionally limits edge lengths using
    the shortest 1/e amplitude decay length in the sampled material band.
    terrain_intervals fixes the number of roughness intervals along each
    active direction. The moisture field uses twice as many intervals.
    feed_refinement grades native meshes near lines and sheet rims. Standalone
    LTS-AB3 can also try a local refinement near lines and tagged volume gaps.
    """

    preset: str | None = "normal"
    max_frequency: float | None = None
    elements_per_wavelength: float | None = None
    interface_factor: float | None = None
    growth_rate: float | None = None
    curvature_points: int | None = None
    min_size: float | None = None
    max_size: float | None = None
    boundary_size: float | None = None
    match_yee: bool = False
    geometry_order: str | int = "auto"
    terrain_intervals: int = 8
    elements_per_attenuation_length: float | None = None
    feed_refinement: bool = True
    presets = tuple(_PRESETS)

    def __post_init__(self):
        _validate_geometry_order(self.geometry_order)
        if (
            isinstance(self.terrain_intervals, bool)
            or not isinstance(self.terrain_intervals, (int, np.integer))
            or self.terrain_intervals < 2
        ):
            raise ValueError("DGTD terrain_intervals must be an integer of at least two")
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        if not isinstance(self.feed_refinement, bool):
            raise ValueError("DGTD feed_refinement must be a boolean")
        if self.preset is None:
            if any(
                value is not None
                for key, value in vars(self).items()
                if key not in ("preset", "match_yee", "geometry_order", "terrain_intervals", "feed_refinement")
            ):
                raise ValueError(
                    "CAD-only mesh sizing cannot be combined with physics sizing overrides"
                )
            return
        name = str(self.preset).strip().lower().replace("-", "_").replace(" ", "_")
        name = {"very_fine": "extra_fine", "very_coarse": "extra_coarse"}.get(name, name)
        if name not in _PRESETS:
            raise ValueError(f"Unknown DGTD mesh preset {name!r}. Choose from {self.presets}")
        object.__setattr__(self, "preset", name)
        self.sizing(1.0)  # Validate explicit overrides even before a scene exists.

    def sizing(self, inferred_frequency):
        if self.preset is None:
            return None
        count, ratio, growth, curvature = _PRESETS[self.preset]
        frequency = self.max_frequency if self.max_frequency is not None else inferred_frequency
        if frequency is None:
            raise ValueError(
                "DGTD mesh needs max_frequency in Hz, a band-limited Waveform, "
                "an EigenmodeBand, NTFF frequencies or Convergence frequencies"
            )
        return _MeshSizing(
            max_frequency=frequency,
            elements_per_wavelength=(
                count if self.elements_per_wavelength is None else self.elements_per_wavelength
            ),
            interface_factor=ratio if self.interface_factor is None else self.interface_factor,
            growth_rate=growth if self.growth_rate is None else self.growth_rate,
            curvature_points=curvature if self.curvature_points is None else self.curvature_points,
            min_size=self.min_size,
            max_size=self.max_size,
            boundary_size=self.boundary_size,
            elements_per_attenuation_length=self.elements_per_attenuation_length,
            preset=self.preset,
        )


@dataclass(frozen=True)
class DGTDMeshRefinement:
    """Short P1 pilots for local CAD sizing before the requested DG solve.

    Durations are in seconds and target_size is in metres. Each optional
    extra pass repeats the pilot with the accepted local size constraints.
    """

    pilot_preset: str = "extremely_coarse"
    max_passes: int = 1
    pilot_duration: float | None = None
    indicator: str = "auto"
    fraction: float = 0.01
    target_size: float | None = None
    max_work_ratio: float = 2.0

    def __post_init__(self):
        if not isinstance(self.pilot_preset, str):
            raise ValueError("DGTD pilot_preset must name a DGTDMesh preset")
        object.__setattr__(self, "pilot_preset", DGTDMesh(self.pilot_preset).preset)
        if (
            isinstance(self.max_passes, bool)
            or not isinstance(self.max_passes, (int, np.integer))
            or self.max_passes < 1
        ):
            raise ValueError("DGTD max_passes must be a positive integer")
        if self.indicator not in ("auto", "divergence", "gradient"):
            raise ValueError("DGTD indicator must be auto, divergence or gradient")
        for name in ("pilot_duration", "target_size", "fraction", "max_work_ratio"):
            value = getattr(self, name)
            if value is None and name in ("pilot_duration", "target_size"):
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"DGTD {name} must be positive and finite")
        if self.fraction > 1:
            raise ValueError("DGTD fraction must be at most one")
        if self.max_work_ratio < 1:
            raise ValueError("DGTD max_work_ratio must be at least one")


@dataclass(frozen=True)
class DGTDHPRefinement:
    """Static local polynomial degrees, optionally combined with CAD refinement.

    DGTDSolver.field_order is the maximum degree. Pass one integer per
    physical element or a function from (K, 3) centres in metres to degrees.
    With orders omitted, pilot=False uses local optical size alone.
    max_dof_ratio limits field DOFs relative to the maximum-order space.
    With automatic orders, resolve_frequency requests at least ten
    polynomial intervals per wavelength at that frequency in Hz.
    A protect callback can pin extra elements to the maximum degree.
    selector="cost" allocates automatic degrees by estimated squared
    error reduction per unit of work. The default work budget matches
    the legacy selector. Set max_work_ratio to a fraction of predicted
    uniform maximum-degree work on the same mesh to override that budget.
    cost_profile is a measured CUDA or Metal RK4 or LTS-AB3 JSON file. neighbor_weight
    scales mixed-face costs. work_reference="arithmetic" matches the
    original cost-based selector's map under the new prices.
    goal biases error estimates towards receivers
    or port cuts. A pilot_cache directory enables reuse across solves.
    """

    min_order: int | None = None
    orders: object | None = None
    max_dof_ratio: float = 1.0
    smoothness_threshold: float = 0.1
    refine_fraction: float = 0.2
    pilot: bool = True
    resolve_frequency: float | None = None
    protect: object | None = None
    selector: str = "legacy"
    max_work_ratio: float | None = None
    cost_profile: str | Path | None = None
    work_reference: str = "legacy"
    neighbor_weight: float | None = None
    pilot_cache: str | Path | None = None
    pilot_group: str | None = None
    goal: str | None = None
    goal_radius: float | None = None
    goal_strength: float = 8.0
    auto_lts_levels: bool = False

    def minimum(self, maximum):
        """Avoid P1 phase and attenuation errors on automatic runs at P3 and above."""
        if self.min_order is not None:
            return int(self.min_order)
        return 2 if self.orders is None and maximum >= 3 else 1

    def __post_init__(self):
        if self.selector not in ("legacy", "cost"):
            raise ValueError("DGTD hp selector must be 'legacy' or 'cost'")
        if not isinstance(self.auto_lts_levels, bool) or (
            self.auto_lts_levels and self.cost_profile is None
        ):
            raise ValueError("DGTD hp auto_lts_levels needs a boolean and an LTS-AB3 cost_profile")
        if self.selector == "cost" and self.orders is not None:
            raise ValueError("DGTD hp selector='cost' requires automatic orders")
        if self.work_reference not in ("legacy", "arithmetic"):
            raise ValueError("DGTD hp work_reference must be 'legacy' or 'arithmetic'")
        if self.work_reference == "arithmetic" and (
            self.selector != "cost" or self.max_work_ratio is not None
        ):
            raise ValueError(
                "DGTD hp arithmetic work_reference requires cost selection without max_work_ratio"
            )
        for key in ("cost_profile", "pilot_cache"):
            path = getattr(self, key)
            if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()):
                raise ValueError(f"DGTD hp {key} requires a nonempty path")
        if self.pilot_cache is not None and (self.orders is not None or not self.pilot):
            raise ValueError("DGTD hp pilot_cache requires pilot-enabled automatic orders")
        if self.pilot_group is not None and (
            self.pilot_cache is None
            or not isinstance(self.pilot_group, str)
            or not self.pilot_group.strip()
        ):
            raise ValueError("DGTD hp pilot_group requires a nonempty name and pilot_cache")
        if self.selector != "cost" and any(
            x is not None for x in (self.cost_profile, self.neighbor_weight, self.goal)
        ):
            raise ValueError(
                "DGTD hp cost_profile, neighbor_weight and goal require selector='cost'"
            )
        if self.goal not in (None, "receivers", "ports", "s_parameters", "all"):
            raise ValueError("DGTD hp goal must be receivers, ports, s_parameters or all")
        for key in ("neighbor_weight", "goal_radius", "goal_strength"):
            value = getattr(self, key)
            if value is None and key != "goal_strength":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
                or (key != "neighbor_weight" and value == 0)
            ):
                raise ValueError(f"Invalid DGTD hp {key}")
        if self.goal is None and (self.goal_radius is not None or self.goal_strength != 8.0):
            raise ValueError("DGTD hp goal_radius and goal_strength require a goal")
        ratio = self.max_work_ratio
        if ratio is not None and (
            self.selector != "cost"
            or isinstance(ratio, bool)
            or not isinstance(ratio, Real)
            or not 0 < ratio <= 1
        ):
            raise ValueError(
                "DGTD hp max_work_ratio requires selector='cost' and a value in (0, 1]"
            )
        if self.min_order is not None and (
            isinstance(self.min_order, bool)
            or not isinstance(self.min_order, (int, np.integer))
            or not 1 <= self.min_order <= MAX_FIELD_ORDER
        ):
            raise ValueError(
                f"DGTD hp min_order must be an integer from 1 through {MAX_FIELD_ORDER}"
            )
        if not isinstance(self.pilot, bool):
            raise TypeError("DGTD hp pilot must be a boolean")
        if self.protect is not None and not callable(self.protect):
            raise TypeError("DGTD hp protect requires a callable on element centres")
        f = self.resolve_frequency
        if f is not None and (
            self.orders is not None
            or isinstance(f, bool)
            or not isinstance(f, Real)
            or not np.isfinite(f)
            or f <= 0
        ):
            raise ValueError("DGTD hp resolve_frequency requires automatic orders and positive Hz")
        for name in ("max_dof_ratio", "refine_fraction", "smoothness_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
                raise ValueError(f"DGTD hp {name} must be in (0, 1]")
        if self.orders is not None and not callable(self.orders):
            values = np.asarray(self.orders)
            if (
                values.dtype.kind not in "iu"
                or values.ndim != 1
                or not values.size
                or np.any(values < self.minimum(MAX_FIELD_ORDER))
                or np.any(values > MAX_FIELD_ORDER)
                or any(isinstance(v, (bool, np.bool_)) for v in self.orders)
            ):
                raise ValueError(
                    f"DGTD hp orders require integer degrees in [min_order, {MAX_FIELD_ORDER}]"
                )
            object.__setattr__(self, "orders", tuple(map(int, values)))


@dataclass(frozen=True)
class DGTDSolver:
    """Field degree and explicit time integration.

    Standalone domains support P1 through P6 on CPU, CUDA and Metal.
    Yee subgrids support P1 through P4.

    The default selects LTS-AB3 for a standalone domain and LTS-Verlet for a
    DGTD subgrid, independently of the objects in the region. For lts-ab3
    and lts-verlet, lts_levels selects up to four dyadic step sizes (1–4).
    One level gives uniform stepping. Other integrators ignore this option.
    The backend follows the run device. Standalone and subgrid DGTD fields
    use double precision on CPU and CUDA. Metal defaults to native single
    precision. gpu_precision="double" selects hybrid Metal/OpenMP arithmetic.
    Select precision="mixed" for FP32 standalone fields with FP64 operator
    and reduction arithmetic on CPU, CUDA or hybrid Metal/OpenMP.
    Set mesh_refinement=True for a short P1 pilot before solving on a
    locally refined CAD mesh, or supply DGTDMeshRefinement for control.
    hp_refinement=True adds a P2 pilot and selects local field degrees.
    When both are enabled the same P2 pilot guides both decisions.
    receiver_trace="lowest" samples a single containing element
    at a shared trace. "average" uses the same equal weights as a dipole
    in a homogeneous interior, for Rx and RxArray only.
    """

    field_order: int = 2
    time_integrator: str = "auto"
    courant: float | None = None
    backend: str = "auto"
    convergence: Convergence | None = None
    rcs_incident_floor_db: float = -40.0
    lts_levels: int = 4
    mesh_refinement: bool | DGTDMeshRefinement = False
    receiver_trace: str = "lowest"
    precision: str = "native"
    hp_refinement: bool | DGTDHPRefinement | None = None

    def __post_init__(self):
        if (
            isinstance(self.field_order, bool)
            or not isinstance(self.field_order, (int, np.integer))
            or not 1 <= self.field_order <= MAX_FIELD_ORDER
        ):
            raise ValueError(f"DGTD field_order must be an integer from 1 through {MAX_FIELD_ORDER}")
        if self.field_order > 4 and self.time_integrator in SUBGRID_INTEGRATORS:
            raise ValueError("DGTD field orders above 4 require a standalone domain")
        if self.convergence is not None and not isinstance(self.convergence, Convergence):
            raise TypeError("DGTDSolver convergence requires Convergence")
        if self.precision not in ("native", "mixed"):
            raise ValueError("DGTDSolver precision must be native or mixed")
        if self.backend not in ("auto", "cpu", "cython", "cuda", "metal"):
            raise ValueError("DGTD backend must be auto, cython, cpu, cuda or metal")
        if self.time_integrator not in ("auto",) + STANDALONE_INTEGRATORS + SUBGRID_INTEGRATORS:
            raise ValueError(
                "DGTD time_integrator must be auto, rk4, ab3, lts-ab3, verlet or lts-verlet"
            )
        if not isinstance(self.mesh_refinement, (bool, DGTDMeshRefinement)):
            raise TypeError("DGTDSolver mesh_refinement requires a bool or DGTDMeshRefinement")
        hp = self.hp_refinement
        if isinstance(hp, bool):
            hp = DGTDHPRefinement() if hp else None
            object.__setattr__(self, "hp_refinement", hp)
        if hp is not None:
            if not isinstance(hp, DGTDHPRefinement):
                raise TypeError("DGTDSolver hp_refinement requires a bool or DGTDHPRefinement")
            if hp.minimum(self.field_order) > self.field_order:
                raise ValueError("DGTD hp min_order cannot exceed field_order")
            if hp.orders is not None and not callable(hp.orders):
                if max(hp.orders) > self.field_order:
                    raise ValueError("DGTD hp orders cannot exceed field_order")
                if self.mesh_refinement:
                    raise ValueError("Use a callable hp order map when remeshing")
        _validate_lts_levels(self.lts_levels)
        _validate_receiver_trace(self.receiver_trace)
        if self.courant is not None:
            _validate_courant(self.courant)
        if (
            isinstance(self.rcs_incident_floor_db, bool)
            or not isinstance(self.rcs_incident_floor_db, Real)
            or not np.isfinite(self.rcs_incident_floor_db)
            or self.rcs_incident_floor_db > 0
        ):
            raise ValueError("DGTD rcs_incident_floor_db must be finite and at most zero")

    @property
    def _device(self):
        """Map the documented Cython implementation name to its run device."""
        return "cpu" if self.backend == "cython" else self.backend


def _frequency(objects, convergence=None):
    from gprMax.user_objects.cmds_multiuse import EigenmodeBand, Waveform
    from gprMax.user_objects.cmds_output import DGTDVolumeDFT, KSIRFrequencyTransform, Radiometry, SAR

    candidates = list(convergence.frequencies) if convergence is not None else []
    for obj in objects:
        if isinstance(obj, EigenmodeBand):
            candidates.append(obj.kwargs["fmax"])
        elif isinstance(obj, DGTDVolumeDFT):
            candidates.extend(f for f in obj.frequencies if f > 0)
        elif isinstance(obj, (KSIRFrequencyTransform, Radiometry, SAR)):
            candidates.extend(np.atleast_1d(obj.frequencies))
        elif isinstance(obj, Waveform):
            kind = obj.kwargs.get("wave_type", "").lower()
            if kind in ("user", "impulse") or obj.kwargs.get("amp") == 0:
                continue
            # Reserve bandwidth for transients, consistent with gprMax's
            # conservative four-carrier-frequency dispersion check for sinusoids.
            candidates.append(4.0 * obj.kwargs["freq"])
    return max(candidates, default=None)


_SOLIDS = {
    "Box",
    "Cylinder",
    "CylindricalSector",
    "Cone",
    "Sphere",
    "Ellipsoid",
    "ThinWire",
    "Helix",
    "Plate",
    "Triangle",
}


def _solid_definition(obj):
    from .bulk import axis_ids

    kind = type(obj).__name__
    if kind in ("FractalBox", "AddSurfaceRoughness", "AddGrass", "AddSurfaceWater"):
        return kind, {key: np.asarray(value).tolist() for key, value in obj.kwargs.items()}
    if kind not in _SOLIDS:
        raise TypeError(f"{kind} has no native DG geometry implementation")
    kwargs = dict(obj.kwargs)
    if "material_ids" in kwargs:
        if (
            "material_id" in kwargs
            or kind in ("Plate", "ThinWire")
            or (kind == "Triangle" and not kwargs["thickness"])
        ):
            raise ValueError(
                "Directional material_ids requires one bulk solid and three scalar material IDs"
            )
        kwargs["material_id"] = axis_ids(kwargs["material_ids"])
    if kind == "Plate" and kwargs.get("tag") is not None:
        if "material_id" in kwargs:
            raise ValueError("A tagged Plate is a terminal gap. Omit the wall material_id.")
    elif "material_id" not in kwargs and kind != "ThinWire":
        raise ValueError("DG solids require a material ID")
    return kind, {key: np.asarray(value).tolist() for key, value in kwargs.items()}


def _volume_shape(kind, params):
    """Check 3D radii before CAD construction and handle a cone's cylindrical limit."""
    def finite(*keys):
        return all(isinstance(params[k], Real) and np.isfinite(params[k]) for k in keys)

    if kind == "Cone":
        r1, r2 = params["r1"], params["r2"]
        if not finite("r1", "r2") or min(r1, r2) < 0 or max(r1, r2) == 0:
            raise ValueError("Cone radii must be finite and nonnegative, with at least one positive")
        if r1 == r2:
            # OpenCASCADE rejects identical radii. Use the same geometry and
            # axial feed treatment as an explicitly declared cylinder.
            params = params.copy()
            params["r"] = params.pop("r1")
            del params["r2"]
            return "Cylinder", params
    elif kind == "Ellipsoid":
        axes = ("xr", "yr", "zr")
        if not finite(*axes) or any(params[k] <= 0 for k in axes):
            raise ValueError("Ellipsoid semiaxes must be finite and positive")
    elif kind == "Helix":
        if not finite("coil_radius", "wire_radius", "pitch", "turns"):
            raise ValueError("Helix radii, pitch and turns must be finite scalars")
        points = np.asarray([params["p1"], params["p2"]], dtype=float)
        if points.shape != (2, 3) or not np.isfinite(points).all():
            raise ValueError("Helix endpoints must be finite xyz coordinates")
    elif kind in ("Cylinder", "Sphere", "ThinWire", "CylindricalSector"):
        key = "radius" if kind == "ThinWire" else "r"
        if not finite(key) or params[key] <= 0:
            raise ValueError(f"DGTD {kind} requires a positive finite radius")
    return kind, params


def _ordered_solids(objects, sheets):
    """Collect tagged plates separately because they leave the surrounding material intact."""
    solids = []
    for kind, params in objects:
        tag = params.get("tag")
        if kind != "Plate" or tag is None:
            solids.append((kind, params))
            continue
        if not isinstance(tag, str) or not tag.strip() or "\0" in tag:
            raise ValueError("Use a nonempty sheet gap tag")
        if tag in sheets:
            raise ValueError(f"Duplicate sheet gap {tag!r}")
        ends = np.asarray([params.get("p1"), params.get("p2")], dtype=float)
        if (
            ends.shape != (2, 3)
            or not np.isfinite(ends).all()
            or np.count_nonzero(ends[1] != ends[0]) != 2
        ):
            raise ValueError("A DGTD sheet gap needs two finite corners of an axis-aligned rectangle")
        sheets[tag] = (tuple(ends.min(axis=0)), tuple(ends.max(axis=0)))
    return solids


def resolve_dg_mode(requested_mode, bounds, *, host_mode=None):
    """Resolve a single invariant coordinate before passing finite points to CAD."""
    from gprMax.mode2d import mode2d_geometry

    axes = np.flatnonzero(np.isposinf(bounds[1])) if bounds is not None else ()
    if requested_mode not in (None, "3D", "TM", "TE"):
        raise ValueError("DomainMode requires TM, TE or 3D")
    if host_mode is not None:
        host = mode2d_geometry(host_mode)
        if host is not None:
            if len(axes) != 1 or axes[0] != host.invariant_axis or bounds[0][axes[0]] != 0:
                raise ValueError("A 2D SubGridDGTD must span the host invariant axis from 0 to inf")
            return host
        if len(axes):
            raise ValueError("A 2D SubGridDGTD requires a 2D Yee domain")
    if not len(axes):
        if requested_mode in ("TM", "TE"):
            raise ValueError("2D DGTD requires one positive inf in p2")
        return None
    if len(axes) != 1 or requested_mode == "3D":
        raise ValueError("Only a 2D DGTD domain accepts one infinite extent")
    return mode2d_geometry(f"2D {requested_mode or 'TM'}{'xyz'[axes[0]]}")


class _Region:
    interface_matching = "none"

    def __init__(self, p1, p2, id, *, mesh, solver):
        from gprMax.subgrids.user_objects import validate_subgrid_id

        validate_subgrid_id(id)
        self.id = id
        if (p1 is None) != (p2 is None):
            raise ValueError("Supply both DGTD bounding corners, or neither")
        self.p1 = self.p2 = None
        if p1 is not None:
            bounds = np.asarray([p1, p2], dtype=float)
            if (
                bounds.shape != (2, 3)
                or not np.isfinite(bounds[0]).all()
                or np.isposinf(bounds[1]).sum() > 1
                or not np.all(bounds[0] < bounds[1])
            ):
                raise ValueError("DGTD bounds require ordered corners with at most one inf in p2")
            self.p1, self.p2 = (tuple(row) for row in bounds)
        self.geometry = None
        self.step_instances = []
        self.solids = []
        self.mesh = DGTDMesh()
        self.solver = DGTDSolver()
        self.children = []
        self._declarations = set()
        for obj, cls in ((mesh, DGTDMesh), (solver, DGTDSolver)):
            if obj is not None:
                if not isinstance(obj, cls):
                    raise TypeError(
                        f"{type(self).__name__} expected {cls.__name__}, got {type(obj).__name__}"
                    )
                self.add(obj)

    def add(self, obj):
        from gprMax.user_objects.user_objects import GeometryUserObject, UserObject

        from .virtual_guide import reject_legacy_guide

        reject_legacy_guide(obj)
        if isinstance(obj, STEPGeometry) and isinstance(self.geometry, STEPGeometry):
            if obj == self.geometry or obj in self.step_instances:
                raise ValueError("Duplicate STEPGeometry placement")
            self.step_instances.append(obj)
            return
        declarations = (
            ((GmshGeometry, STEPGeometry), "geometry"),
            (DGTDMesh, "mesh"),
            (DGTDSolver, "solver"),
        )
        for cls, name in declarations:
            if isinstance(obj, cls):
                if name in self._declarations:
                    raise ValueError(f"Duplicate DGTD {name} on {self.id!r}")
                self._declarations.add(name)
                setattr(self, name, obj)
                return
        if isinstance(obj, GeometryUserObject):
            self.solids.append(_solid_definition(obj))
            return
        if not isinstance(obj, UserObject):
            raise TypeError(
                "DGTD regions take GmshGeometry, STEPGeometry, DGTDMesh, DGTDSolver or a model object"
            )
        self.children.append(obj)

    def step_materials(self, objects, existing=()):
        if not isinstance(self.geometry, STEPGeometry):
            return []
        declared = {
            o.kwargs.get("id") or o.kwargs.get("material")
            for o in objects
            if type(o).__name__ in ("Material", "MaterialFromDatabase", "SurfaceImpedance")
        }
        definitions = {}
        for assembly in (self.geometry, *self.step_instances):
            for obj in assembly.material_objects(declared.union(existing)):
                name = obj.kwargs["id"]
                if definitions.setdefault(name, obj).kwargs != obj.kwargs:
                    raise ValueError(f"Conflicting STEP material definitions for {name!r}")
        return list(definitions.values())

    def make_spec(self, objects=(), *, scene_geometry=(), mode=None, host_mode=None):
        from gprMax.user_objects import cmds_multiuse as multi

        from .native_ports import validate_modal_options
        from .plane_wave import PLANE_WAVES, box_planes

        bounds = None if self.p1 is None else (self.p1, self.p2)
        plane = resolve_dg_mode(mode, bounds, host_mode=host_mode)
        _validate_receiver_trace(self.solver.receiver_trace)
        integrator = self._time_integrator()
        port_objects = (*objects, *self.children) if isinstance(self, DGTDDomain) else self.children
        for obj in port_objects:
            if isinstance(obj, (multi.HertzianDipole, multi.MagneticDipole)):
                multi._require_complete_source_time_window(obj, obj.start, obj.stop)
                if obj.start is not None and not 0 <= obj.start < obj.stop:
                    raise ValueError("DGTD dipoles require 0 <= start < stop")
        if self.solver.convergence is not None and isinstance(self, SubGridDGTD):
            raise ValueError(
                "DGTD convergence stopping requires a standalone domain; the Yee host owns the subgrid clock"
            )
        virtual = {}
        if plane is None:
            validate_modal_options(port_objects, self.solver.field_order)
        else:
            from gprMax.user_objects.cmds_output import DGTDVolumeDFT, NetworkPort, NTFFAntennaPorts

            from .virtual_line import line_guides

            if self.interface_matching == "broadband-phase":
                raise ValueError("DGTD interface_matching='broadband-phase' is only available in 3D")
            unsupported = (
                multi.SymmetryBoundary,
                multi.MagneticFrillSource,
                multi.TransmissionLine,
                multi.RationalNetwork,
                multi.NetworkTerminal,
                multi.NetworkExcitation,
                DGTDVolumeDFT,
                NetworkPort,
                NTFFAntennaPorts,
            )
            for obj in port_objects:
                if isinstance(obj, unsupported) or type(obj) in _volume_radiation():
                    raise ValueError(f"{type(obj).__name__} requires 3D DGTD")
                if (
                    isinstance(obj, multi.EigenmodePort)
                    and obj.kwargs.get("mode_polarizations") is not None
                ):
                    raise ValueError("A line aperture has no 2D irrep for mode_polarizations")
            virtual = line_guides(port_objects, plane)
        step = self.geometry if isinstance(self.geometry, STEPGeometry) else None
        if step is not None and bounds is None:
            raise ValueError("STEPGeometry needs DGTD bounding corners p1 and p2")
        geo = None if step is not None else self.geometry
        cad = None
        sheets = {}
        solids = _ordered_solids(self.solids, sheets)
        scene_solids = _ordered_solids(map(_solid_definition, scene_geometry), sheets)
        if solids and scene_solids:
            raise ValueError(
                "Declare ordered solids together on the scene or together on the DG region"
            )
        solids = solids or scene_solids
        if plane is None:
            solids = [_volume_shape(kind, params) for kind, params in solids]
        if bounds is not None:
            axes = [i for i in range(3) if plane is None or i != plane.invariant_axis]
            for kind, params in solids:
                if kind != "Box":
                    continue
                corners = np.asarray([params["p1"], params["p2"]], dtype=float)
                if corners.shape != (2, 3) or not np.isfinite(corners[:, axes]).all():
                    raise ValueError("DGTD Box requires finite coordinates on every active axis")
                lo, hi = corners[:, axes]
                if np.any(hi <= lo):
                    raise ValueError("DGTD Box requires strictly ordered p1 and p2 on each active axis")
                lower, upper = np.asarray(bounds)[:, axes]
                if np.any((hi <= lower) | (lo >= upper)):
                    raise ValueError(f"DGTD Box {corners.tolist()} lies outside the domain")
        if solids:
            from .solid_aliases import resolve_solid_walls

            solids = resolve_solid_walls(solids, (*objects, *self.children))
        if any(kind in ("FractalBox", "AddSurfaceRoughness", "AddSurfaceWater", "AddGrass")
               for kind, _ in solids):
            from .terrain import prepare_shapes

            solids = prepare_shapes(solids, plane, int(self.mesh.terrain_intervals))
        incident = [obj for obj in port_objects if isinstance(obj, PLANE_WAVES)]
        laws = [
            obj.kwargs["id"]
            for obj in (*objects, *self.children)
            if type(obj).__name__ == "SurfaceImpedance"
        ]
        tags = {}
        if any(p.get("tag") is not None for _, p in solids):
            opaque = {"pec", "pmc", "yee", "interface", *laws}
            used = {p.get("material_id") for _, p in solids} | opaque | {"free_space"}
            solids = [(kind, dict(p)) for kind, p in solids]
            for kind, p in solids:
                tag = p.get("tag")
                if tag is None:
                    continue
                name = p.get("material_id", "pec")
                if (
                    kind in ("FractalBox", "Plate", "ThinWire")
                    or (kind == "Triangle" and not p["thickness"])
                    or (plane is None and kind == "CylindricalSector" and p["extent1"] == p["extent2"])
                    or name in opaque
                ):
                    raise ValueError("DGTD geometry tags require a single bulk volume material")
                if not isinstance(tag, str) or not tag.strip() or tag in used or "\0" in tag:
                    raise ValueError("Use a nonempty DGTD tag distinct from material and wall IDs")
                if tags.setdefault(tag, name) != name:
                    raise ValueError(f"DGTD tag {tag!r} maps to conflicting material IDs")
                p["material_id"] = tag
        if plane is not None and geo is None:
            from .waves2d import embedded_lines

            cad = dict(
                bounds=bounds,
                solids=solids,
                planes=embedded_lines(port_objects, plane),
                impedance_walls=laws,
                outer="yee" if isinstance(self, SubGridDGTD) else "pec",
            )
        elif solids or (geo is None and (incident or self.p1 is not None)):
            if geo is not None or self.p1 is None:
                raise ValueError(
                    "Native DG solids require region bounds and cannot be mixed with imported CAD"
                )
            from gprMax.user_objects.cmds_output import NTFFSurface

            from .flux_ntff import surface_planes

            planes = [plane for obj in incident for plane in box_planes(obj)]
            seen = {(tuple(a), tuple(b)) for a, b in planes}
            for obj in port_objects:
                if isinstance(obj, NTFFSurface):
                    for _, axis, _, a, b in surface_planes(obj):
                        rectangle = (tuple(a), tuple(b))
                        # Symmetry cuts are already part of the outer boundary.
                        if rectangle not in seen and a[axis] not in (self.p1[axis], self.p2[axis]):
                            planes.append((a.tolist(), b.tolist()))
                            seen.add(rectangle)
            for obj in port_objects:
                if type(obj).__name__ != "EigenmodePort":
                    continue
                p = obj.kwargs
                a, b = np.asarray(p["p1"]), np.asarray(p["p2"])
                planes.append((a.tolist(), b.tolist()))
                if p.get("open_aperture"):
                    from .port_verification import padded_windows

                    for _, lower, upper in padded_windows(np.minimum(a, b), np.maximum(a, b)):
                        planes.append((lower.tolist(), upper.tolist()))
                if p.get("launch_offset", 0):
                    shift = (
                        (a == b) * float(p["launch_offset"]) * (1 if p["direction"] == "+" else -1)
                    )
                    planes.append(((a - shift).tolist(), (b - shift).tolist()))
            cad = dict(
                bounds=(self.p1, self.p2),
                solids=solids,
                planes=planes,
                impedance_walls=laws,
                outer="yee" if isinstance(self, SubGridDGTD) else "pec",
            )
        from .pml_profiles import embed_slabs

        if sheets:
            if plane is not None:
                raise ValueError("A sheet gap requires a 3D DGTD region")
            names = set(geo.materials if geo else tags)
            names.update(solid.get("material_id") for _, solid in solids if isinstance(solid.get("material_id"), str))
            names.update(("free_space", "pec", "pmc"))
            # Include modal planes added after the NTFF surfaces. Imported
            # meshes have no new CAD planes but still need unique sheet tags
            # and rectangles.
            fitted = () if cad is None else cad["planes"]
            seen = {
                (tuple(np.minimum(a, b)), tuple(np.maximum(a, b))) for a, b in fitted
            }
            for tag, rectangle in sheets.items():
                if tag in names:
                    raise ValueError(f"Sheet gap {tag!r} conflicts with a volume group")
                if rectangle in seen:
                    raise ValueError(f"Sheet gap {tag!r} coincides with another fitted surface")
                seen.add(rectangle)
                if cad is not None:
                    cad["planes"].append(rectangle)
        terminal_columns = ()
        feed_frequency = None
        if plane is None:
            from .feed import columns

            terminals = (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)
            automatic = [o for o in port_objects if isinstance(o, terminals) and o.gap is None]
            if automatic:
                if hasattr(self, "_pilot_columns"):
                    terminal_columns, feed_frequency = self._pilot_columns
                else:
                    # Probes and convergence bins must not change a physical source.
                    explicit = getattr(self, "_feed_max_frequency", self.mesh.max_frequency)
                    feed_frequency = explicit or _frequency(
                        o for o in (*objects, *self.children)
                        if isinstance(o, (multi.Waveform, multi.EigenmodeBand))
                    )
                    terminal_columns = columns(cad, automatic, feed_frequency, sheets.values())
        embed_slabs(port_objects, cad, plane)
        if step is not None:
            step.configure(cad, plane, self.step_instances)
        if geo is None and cad is None:
            raise ValueError(f"DGTD region {self.id!r} requires GmshGeometry")
        imported = geo is not None and Path(geo.path).suffix.lower() == ".msh"
        if self.solver.mesh_refinement and (imported or self.mesh.preset is None):
            raise ValueError("DGTD mesh_refinement needs native solids or .geo with a mesh preset")
        if imported and "mesh" in self._declarations and self.mesh.preset is not None:
            raise ValueError(
                "DGTDMesh controls CAD generation; supply .geo to remesh an imported .msh"
            )
        if self.mesh.match_yee and not isinstance(self, SubGridDGTD):
            raise ValueError("match_yee requires a Yee host")
        sizing = None
        if self.mesh.preset is None and geo is None and step is None:
            raise ValueError("CAD-only mesh sizing requires a GmshGeometry file")
        if not imported and self.mesh.preset is not None:
            frequency = (
                None
                if self.mesh.max_frequency is not None
                else _frequency((*objects, *self.children), self.solver.convergence)
            )
            sizing = self.mesh.sizing(frequency)
            linear = self.mesh.geometry_order == 1 or (
                self.mesh.geometry_order == "auto" and self.solver.field_order == 1
            )
            if linear and plane is None and tags:
                # A fitted linear cylinder can have oblique side facets. For an
                # axial feed, extrude the same polygon all the way between caps.
                feed_axes = {
                    (obj.gap, "xyz".index(obj.polarisation.lower()))
                    for obj in port_objects
                    if isinstance(obj, terminals) and obj.gap in tags
                }
                for kind, params in solids:
                    if kind != "Cylinder" or params.get("tag") not in tags:
                        continue
                    axes = np.flatnonzero(np.subtract(params["p2"], params["p1"]))
                    if len(axes) == 1 and (params["tag"], axes[0]) in feed_axes:
                        params["axial_feed_sides"] = int(sizing.curvature_points)
        return _RegionSpec(
            geometry=geo.path if geo else None,
            solid_cad=cad,
            length_scale=geo.length_scale if geo else (0.001 if step is not None else 1.0),
            origin=geo.origin if geo else (0.0, 0.0, 0.0),
            materials=geo.materials if geo else tags,
            boundaries=geo.boundaries if geo else {},
            order=self.solver.field_order,
            time_integrator=integrator,
            lts_levels=int(self.solver.lts_levels),
            courant=self.solver.courant,
            mesh_sizing=sizing,
            match_yee=self.mesh.match_yee,
            geometry_order=self.mesh.geometry_order,
            interface_matching=self.interface_matching,
            receiver_trace=self.solver.receiver_trace,
            bounds=bounds,
            mode=plane,
            virtual_lines=virtual,
            grade_feeds=self.mesh.feed_refinement,
            terminal_columns=terminal_columns,
            terminal_sheets=sheets,
            feed_frequency=feed_frequency,
            precision=self.solver.precision,
            hp_refinement=self.solver.hp_refinement,
        )

    @property
    def host_children(self):
        """Boundary fits and waveforms shared with the owning Yee grid."""
        types = _host_types()
        return [obj for obj in self.children if isinstance(obj, types)]

    @property
    def bulk_children(self):
        types = _bulk_types()
        return sorted(
            (obj for obj in self.children if isinstance(obj, types)), key=lambda obj: obj.order
        )

    @property
    def runtime_children(self):
        # Classify each declaration once. Searching the definition lists for
        # each receiver compares every pair of objects in a large scan.
        definitions = _host_types() + _bulk_types()
        return [obj for obj in self.children if not isinstance(obj, definitions)]

    def attach(self, grid, backend, objects, *, host_mode=None):
        requested = self.solver._device
        if requested not in ("auto", backend):
            raise ValueError(f"DGTD region {self.id!r} requests {requested} on a {backend} host")
        grid.dgtd_region = self
        grid.dgtd = self.make_spec(objects, host_mode=host_mode)


def _host_types():
    from gprMax.user_objects.cmds_multiuse import ExcitationFile, SurfaceImpedance, Waveform

    return (ExcitationFile, SurfaceImpedance, Waveform)


def _bulk_types():
    from gprMax.user_objects import cmds_multiuse as multi

    return (
        multi.Material,
        multi.MaterialFromDatabase,
        multi.MaterialDensity,
        multi.AddDebyeDispersion,
        multi.AddLorentzDispersion,
        multi.AddDrudeDispersion,
        *mixing_types(),
    )


def mixing_types():
    from gprMax.user_objects import cmds_multiuse as multi

    return (multi.MaterialRange, multi.MaterialList, multi.SoilPeplinski, multi.MaterialCrim)


def _volume_radiation():
    """3D requests, checked by exact type because the cylindrical API shares base classes."""
    from gprMax.user_objects import cmds_output as output

    return (
        output.NTFFLayeredBackground,
        output.NTFFLayeredFrequencyTransform,
        output.NTFFLayeredTimeTransform,
        output.NTFFTimeFarField,
        output.NTFFTimeFarFieldArray,
        output.NTFFLayeredTimeFarField,
        output.NTFFLayeredTimeFarFieldArray,
        output.KSIRFrequencyTransform,
        output.KSIRFrequencyRx,
        output.KSIRFrequencyRxArray,
        output.KSIRFrequencyRxSpherical,
        output.KSIRTimeRx,
        output.KSIRTimeRxArray,
        output.KSIRTimeRxSpherical,
        output.KSIRFarField,
        output.KSIRFarFieldArray,
        output.KSIRAntennaPorts,
    )


def native_objects():
    """Runtime declarations shared by tetrahedral domains and subgrids."""
    from gprMax.user_objects import cmds_multiuse as multi
    from gprMax.user_objects import cmds_output as output
    from gprMax.user_objects.cmds_singleuse import PMLFormulation

    from .plane_wave import PLANE_WAVES

    return (
        *PLANE_WAVES,
        *_volume_radiation(),
        PMLFormulation,
        multi.PMLCFS,
        multi.HertzianDipole,
        multi.MagneticDipole,
        multi.VoltageSource,
        multi.TransmissionLine,
        multi.MagneticFrillSource,
        multi.EigenmodePort,
        multi.RationalNetwork,
        multi.NetworkTerminal,
        multi.NetworkExcitation,
        output.NetworkPort,
        multi.EigenmodeExcitation,
        multi.EigenmodeBand,
        output.NTFFAntennaPorts,
        output.NTFFSurface,
        output.NTFFFrequencyTransform,
        output.NTFFFarField,
        output.NTFFFarFieldArray,
        output.EigenmodeFieldOutput,
        multi.Rx,
        multi.RxArray,
        output.Snapshot,
        output.DGTDVolumeDFT,
        output.Radiometry,
        output.SAR,
    )


class DGTDDomain(_Region):
    """Standalone DGTD domain in global metres.

    Like Domain, one argument gives the size from the origin. With two
    arguments, p1 and p2 are the lower and upper corners. One infinite
    upper extent selects triangles. Omit both corners for a Gmsh file.

    Keep a scene-level Discretisation when switching a Yee model to DGTD
    to retain cell-based source and absorber conventions. Without it,
    native DGTD source moments and mesh-based sizing apply. Optional mesh
    and solver settings are equivalent to adding them to the domain.
    """

    def __init__(self, p1=None, p2=None, id="dgtd", *, mesh=None, solver=None):
        if p1 is not None and p2 is None:
            from gprMax.user_objects.cmds_singleuse import _validate_real_triple

            p1, p2 = (0.0, 0.0, 0.0), _validate_real_triple("DGTDDomain", p1, "domain sizes")
        super().__init__(p1, p2, id, mesh=mesh, solver=solver)

    def _time_integrator(self):
        choice = self.solver.time_integrator
        if choice in SUBGRID_INTEGRATORS:
            raise ValueError("Verlet integration requires a DGTD subgrid")
        return "lts-ab3" if choice == "auto" else choice


class _DefaultPatchID(str):
    """Distinguish an omitted ID from an explicit request for 'dgtd'."""


_DEFAULT_PATCH_ID = _DefaultPatchID("dgtd")


class SubGridDGTD(_Region):
    """Couple a triangular plane or tetrahedral volume to the main Yee grid.

    Add each DGTD subgrid to the same Scene. Omitted IDs are assigned in
    declaration order starting at "dgtd", then "dgtd2", skipping explicit names.

    For TM and TE, span the invariant axis from zero to inf. On a square
    in-plane Yee grid at full Courant, a P2 Verlet subgrid has separate
    "compact" (three rows) and "broadband" (four rows) profiles for each
    polarization. They support vacuum and nonmagnetic, nondispersive
    er=4 media with se * dx <= 5e-5 S. "auto" tries broadband, compact,
    then geometric coupling ("none") as material and clearance permit.

    Boundary electric edges and adjacent exterior magnetic samples share the
    fine clock. Use an isotropic background with finite, nonnegative
    conductivities. Parallel grid-aligned planes can separate multiple
    dispersive or ordinary media inside the box. Extend all layers across the
    Yee grid and match them on every DG coupling facet. For a Debye,
    Lorentz or Drude background, repeat the same constitutive law on every
    DG coupling face. Both "auto" and "none" use geometric Whitney coupling
    with the full electric polarization response in that case.

    In 3D vacuum interface_matching="auto" tries "broadband" (four Yee rows, transverse
    correction and distinct edge and corner weights), then "compact"
    (three rows of diagonal masses), then "none" (geometric Whitney).
    "broadband-phase" adds a projected transmission delay to "broadband"
    for near-axial propagation through a finite box. It is opt-in.
    For nondispersive conductive P2 cubes, "auto" tries four- and three-row
    profiles for the medium and size, falling back to "none". Explicit
    matched 3D profiles require vacuum. The 3D fits require cubic cells, the
    full Yee Courant step and a Verlet integrator. The rows remain on their usual
    host and interface clocks under LTS. Explicit selections never fall back.
    With geometry_fixed=True, "auto-scan" chooses the widest automatic
    profile that fits every requested shot. Ordinary "auto" selects
    independently per shot. A multi-shot fixed geometry preview also
    writes a .dgtd.scan.json report with the clearance at each position.
    DGTDMesh(match_yee=...) controls boundary triangulation independently.
    """

    def __init__(
        self, p1=None, p2=None, id=_DEFAULT_PATCH_ID, *, interface_matching="auto", mesh=None, solver=None
    ):
        self._automatic_id = id is _DEFAULT_PATCH_ID
        super().__init__(p1, p2, str(id) if self._automatic_id else id, mesh=mesh, solver=solver)
        _validate_interface_matching(interface_matching)
        self.interface_matching = interface_matching

    @property
    def has_implicit_id(self):
        """A name assigned by the caller after construction is also explicit."""
        return self._automatic_id and self.id == _DEFAULT_PATCH_ID

    def _time_integrator(self):
        choice = self.solver.time_integrator
        if choice not in ("auto",) + SUBGRID_INTEGRATORS:
            raise ValueError("A DGTD subgrid supports Verlet or LTS-Verlet")
        accepted = native_objects()
        for obj in self.runtime_children:
            if type(obj) not in accepted:
                raise ValueError(f"Unsupported object in coupled DGTD region: {type(obj).__name__}")
        return "lts-verlet" if choice == "auto" else choice
