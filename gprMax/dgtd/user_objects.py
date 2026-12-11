"""Geometry, physics-controlled mesh and time integration declarations for tetrahedral DG."""

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np

from . import _MeshSizing, _RegionSpec, _geometry_origin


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

    Physical volume names select materials. Physical surface names select PEC,
    PMC, SIBC, interior interfaces or Yee coupling. Maps override these names.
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
    presets = tuple(_PRESETS)

    def __post_init__(self):
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        if self.preset is None:
            if any(value is not None for key, value in vars(self).items() if key not in ("preset", "match_yee")):
                raise ValueError("CAD-only mesh sizing cannot be combined with physics sizing overrides")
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
                "an EigenmodeBand or NTFF analysis frequencies"
            )
        return _MeshSizing(
            max_frequency=frequency,
            elements_per_wavelength=(count if self.elements_per_wavelength is None else self.elements_per_wavelength),
            interface_factor=ratio if self.interface_factor is None else self.interface_factor,
            growth_rate=growth if self.growth_rate is None else self.growth_rate,
            curvature_points=curvature if self.curvature_points is None else self.curvature_points,
            min_size=self.min_size,
            max_size=self.max_size,
            boundary_size=self.boundary_size,
            preset=self.preset,
        )


@dataclass(frozen=True)
class DGTDConvergence:
    """Stop a standalone transient after its field energy and complex spectra settle."""

    dft_tolerance: float = 1e-3
    energy_tolerance: float = 1e-6
    interval: float | None = None
    consecutive: int = 3
    min_time: float = 0.0
    frequencies: tuple[float, ...] = ()

    def __post_init__(self):
        for name in ("dft_tolerance", "energy_tolerance"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be a fraction between zero and one")
        if self.interval is not None and not (np.isfinite(self.interval) and self.interval > 0):
            raise ValueError("DGTD convergence interval must be positive seconds")
        if not np.isfinite(self.min_time) or self.min_time < 0:
            raise ValueError("DGTD convergence min_time must be nonnegative seconds")
        if isinstance(self.consecutive, bool) or not isinstance(self.consecutive, (int, np.integer)) or self.consecutive < 1:
            raise ValueError("DGTD convergence consecutive must be a positive integer")
        f = np.asarray(self.frequencies, dtype=float)
        if f.ndim != 1 or not np.isfinite(f).all() or np.any(f <= 0):
            raise ValueError("DGTD convergence frequencies must be positive frequencies in Hz")
        object.__setattr__(self, "frequencies", tuple(np.unique(f)))


@dataclass(frozen=True)
class DGTDSolver:
    """Field degree (P2 by default, P1 through P4) and explicit time integration."""

    field_order: int = 2
    time_integrator: str = "rk4"
    courant: float | None = None
    backend: str = "auto"
    convergence: DGTDConvergence | None = None
    rcs_incident_floor_db: float = -40.0

    def __post_init__(self):
        if (
            isinstance(self.field_order, bool)
            or not isinstance(self.field_order, (int, np.integer))
            or not 1 <= self.field_order <= 4
        ):
            raise ValueError("DGTD field_order must be an integer from 1 through 4")
        if self.convergence is not None and not isinstance(self.convergence, DGTDConvergence):
            raise TypeError("DGTDSolver convergence requires DGTDConvergence")
        if self.backend not in ("auto", "cpu", "cython", "cuda"):
            raise ValueError("DGTD backend must be auto, cython, cpu or cuda")
        if self.time_integrator not in ("rk4", "ab3", "lts-ab3"):
            raise ValueError("DGTD time_integrator must be rk4, ab3 or lts-ab3")
        if self.courant is not None and not 0 < self.courant <= 1:
            raise ValueError("DGTD courant must lie in (0, 1]")
        if (isinstance(self.rcs_incident_floor_db, bool) or not isinstance(self.rcs_incident_floor_db, Real)
                or not np.isfinite(self.rcs_incident_floor_db) or self.rcs_incident_floor_db > 0):
            raise ValueError("DGTD rcs_incident_floor_db must be finite and at most zero")


def _frequency(objects):
    from gprMax.user_objects.cmds_multiuse import EigenmodeBand, Waveform
    from gprMax.user_objects.cmds_output import NTFFFrequencyTransform

    candidates = []
    for obj in objects:
        if isinstance(obj, EigenmodeBand):
            candidates.append(obj.kwargs["fmax"])
        elif isinstance(obj, NTFFFrequencyTransform):
            candidates.extend(np.atleast_1d(obj.frequencies))
        elif isinstance(obj, Waveform):
            kind = obj.kwargs.get("wave_type", "").lower()
            if kind in ("user", "impulse"):
                continue
            # Reserve bandwidth for transients, consistent with gprMax's
            # conservative four-carrier-frequency dispersion check for sinusoids.
            candidates.append(4.0 * obj.kwargs["freq"])
    return max(candidates, default=None)


_SOLIDS = {
    "Box", "Cylinder", "CylindricalSector", "Cone", "Sphere", "Ellipsoid",
    "ThinWire", "Helix", "Plate", "Triangle",
}


def _solid_definition(obj):
    from .bulk import axis_ids

    kind = type(obj).__name__
    if kind not in _SOLIDS:
        raise TypeError(f"{kind} has no native DG geometry implementation")
    kwargs = dict(obj.kwargs)
    if "material_ids" in kwargs:
        if "material_id" in kwargs or kind in ("Plate", "ThinWire") or (kind == "Triangle" and not kwargs["thickness"]):
            raise ValueError("Directional material_ids requires one bulk solid and three scalar material IDs")
        kwargs["material_id"] = axis_ids(kwargs["material_ids"])
    if "material_id" not in kwargs and kind != "ThinWire":
        raise ValueError("DG solids require a material ID")
    if obj.kwargs.get("tag"):
        raise ValueError("Voxel geometry tags are unavailable on DG solids")
    return kind, {key: np.asarray(value).tolist() for key, value in kwargs.items()}


class _Region:
    def __init__(self, p1, p2, id):
        from gprMax.subgrids.user_objects import validate_subgrid_id

        validate_subgrid_id(id)
        self.id = id
        if (p1 is None) != (p2 is None):
            raise ValueError("Supply both DGTD bounding corners, or neither")
        self.p1 = self.p2 = None
        if p1 is not None:
            bounds = np.asarray([p1, p2], dtype=float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
                raise ValueError("DGTD bounds require two finite, strictly ordered 3-D corners")
            self.p1, self.p2 = (tuple(row) for row in bounds)
        self.geometry = None
        self.solids = []
        self.mesh = DGTDMesh()
        self.solver = DGTDSolver()
        self.children = []
        self._declarations = set()

    def add(self, obj):
        from gprMax.user_objects.user_objects import GeometryUserObject, UserObject

        for cls, name in ((GmshGeometry, "geometry"), (DGTDMesh, "mesh"), (DGTDSolver, "solver")):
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
            raise TypeError("DGTD regions take GmshGeometry, DGTDMesh, DGTDSolver or a model object")
        self.children.append(obj)

    def make_spec(self, objects=(), *, scene_geometry=()):
        from .native_ports import validate_modal_options
        from .plane_wave import PLANE_WAVES, box_planes

        port_objects = (*objects, *self.children) if isinstance(self, DGTDDomain) else self.children
        if self.solver.convergence is not None and isinstance(self, SubGridDGTD):
            raise ValueError("DGTD convergence stopping requires a standalone domain; the Yee host owns the subgrid clock")
        validate_modal_options(port_objects)
        geo = self.geometry
        cad = None
        if self.solids and scene_geometry:
            raise ValueError("Declare ordered solids together on the scene or together on the DG region")
        solids = self.solids or [_solid_definition(obj) for obj in scene_geometry]
        incident = [obj for obj in port_objects if isinstance(obj, PLANE_WAVES)]
        if solids or (
            geo is None and (incident or isinstance(self, SubGridDGTD) and self.p1 is not None)
        ):
            if geo is not None or self.p1 is None:
                raise ValueError("Native DG solids require region bounds and cannot be mixed with imported CAD")
            planes = [plane for obj in incident for plane in box_planes(obj)]
            for obj in port_objects:
                if type(obj).__name__ != "EigenmodePort":
                    continue
                p = obj.kwargs
                a, b = np.asarray(p["p1"]), np.asarray(p["p2"])
                planes.append((a.tolist(), b.tolist()))
                if p.get("launch_offset", 0):
                    shift = (a == b) * float(p["launch_offset"]) * (1 if p["direction"] == "+" else -1)
                    planes.append(((a - shift).tolist(), (b - shift).tolist()))
            laws = [obj.kwargs["id"] for obj in (*objects, *self.children) if type(obj).__name__ == "SurfaceImpedance"]
            cad = dict(
                bounds=(self.p1, self.p2), solids=solids, planes=planes, impedance_walls=laws,
                outer="yee" if isinstance(self, SubGridDGTD) else "pec",
            )
        if geo is None and cad is None:
            raise ValueError(f"DGTD region {self.id!r} requires GmshGeometry")
        imported = geo is not None and Path(geo.path).suffix.lower() == ".msh"
        if imported and "mesh" in self._declarations and self.mesh.preset is not None:
            raise ValueError("DGTDMesh controls CAD generation; supply .geo to remesh an imported .msh")
        if self.mesh.match_yee and not isinstance(self, SubGridDGTD):
            raise ValueError("match_yee requires a Yee host")
        sizing = None
        if self.mesh.preset is None and geo is None:
            raise ValueError("CAD-only mesh sizing requires a GmshGeometry file")
        if not imported and self.mesh.preset is not None:
            frequency = None if self.mesh.max_frequency is not None else _frequency((*objects, *self.children))
            sizing = self.mesh.sizing(frequency)
        return _RegionSpec(
            geometry=geo.path if geo else None,
            solid_cad=cad,
            length_scale=geo.length_scale if geo else 1.0,
            origin=geo.origin if geo else (0.0, 0.0, 0.0),
            materials=geo.materials if geo else {},
            boundaries=geo.boundaries if geo else {},
            order=self.solver.field_order,
            time_integrator=self.solver.time_integrator,
            courant=self.solver.courant,
            mesh_sizing=sizing,
            match_yee=self.mesh.match_yee,
            bounds=None if self.p1 is None else (self.p1, self.p2),
        )

    @property
    def host_children(self):
        """Boundary fits and waveforms shared with the owning Yee grid."""
        from gprMax.user_objects.cmds_multiuse import SurfaceImpedance, Waveform

        return [obj for obj in self.children if isinstance(obj, (SurfaceImpedance, Waveform))]

    @property
    def bulk_children(self):
        from gprMax.user_objects import cmds_multiuse as multi

        types = (
            multi.Material,
            multi.MaterialFromDatabase,
            multi.AddDebyeDispersion,
            multi.AddLorentzDispersion,
            multi.AddDrudeDispersion,
        )
        return sorted((obj for obj in self.children if isinstance(obj, types)), key=lambda obj: obj.order)

    @property
    def runtime_children(self):
        definitions = self.host_children + self.bulk_children
        return [obj for obj in self.children if obj not in definitions]

    def attach(self, grid, backend, objects):
        requested = self.solver.backend
        if requested == "cython":
            requested = "cpu"
        if requested not in ("auto", backend):
            raise ValueError(f"DGTD region {self.id!r} requests {requested} on a {backend} host")
        grid.dgtd_region = self
        grid.dgtd = self.make_spec(objects)


class DGTDDomain(_Region):
    """Standalone geometry-first domain. Optional signed bounds are in global metres."""

    def __init__(self, p1=None, p2=None, id="dgtd"):
        super().__init__(p1, p2, id)


class SubGridDGTD(_Region):
    """Couple a tetrahedral volume to the main Yee grid.

    Direct coupling uses alternating flux and symmetric time exchange. For
    experimental Huygens coupling, p1 and p2 locate the inner surface.
    The fitted outer surface is at least two host cells away. Its automatic
    termination is a graded electric and magnetic loss layer.
    """

    def __init__(
        self,
        p1=None,
        p2=None,
        id="dgtd",
        *,
        coupling="direct",
        is_os_sep=None,
        pml_separation_m=None,
        absorber=None,
    ):
        super().__init__(p1, p2, id)
        if coupling not in ("direct", "huygens"):
            raise ValueError("DGTD coupling must be 'direct' or 'huygens'")
        if coupling == "direct" and any(value is not None for value in (is_os_sep, pml_separation_m, absorber)):
            raise ValueError("is_os_sep, pml_separation_m and absorber require Huygens coupling")
        if coupling == "huygens":
            if p1 is None:
                raise ValueError("DGTD Huygens coupling requires inner-surface corners p1 and p2")
            if absorber is not None and (not isinstance(absorber, str) or absorber != "auto"):
                raise ValueError("The DGTD Huygens absorber must be 'auto'")
            absorber = "auto"
            if is_os_sep is None:
                is_os_sep = 2
        if is_os_sep is not None and (
            isinstance(is_os_sep, bool)
            or not isinstance(is_os_sep, (int, np.integer))
            or is_os_sep < 2
        ):
            raise ValueError("is_os_sep must be an integer of at least two main-grid cells")
        if pml_separation_m is not None and (
            isinstance(pml_separation_m, bool)
            or not isinstance(pml_separation_m, Real)
            or not np.isfinite(pml_separation_m)
            or pml_separation_m <= 0
        ):
            raise ValueError("pml_separation_m must be a positive finite length in metres")
        self.coupling = coupling
        self.is_os_sep = is_os_sep
        self.absorber = absorber
        self.pml_separation_m = pml_separation_m
        self.absorber_thickness_m = None

    def add(self, obj):
        from gprMax.user_objects.cmds_singleuse import PMLThickness

        if isinstance(obj, PMLThickness):
            if self.coupling != "huygens" or self.absorber_thickness_m is not None:
                raise ValueError("Specify one local PMLThickness on a Huygens DGTD subgrid")
            if obj.thickness_m is None or np.any(np.asarray(obj.thickness_m) <= 0):
                raise ValueError("The DGTD Huygens absorber requires positive thickness_m on all six sides")
            self.absorber_thickness_m = obj.thickness_m
        else:
            super().add(obj)

    def make_spec(self, objects=(), *, scene_geometry=()):
        from gprMax.user_objects.cmds_multiuse import (
            EigenmodePort,
            NetworkTerminal,
            TransmissionLine,
            VoltageSource,
        )
        from .plane_wave import PLANE_WAVES

        if self.coupling == "huygens":
            if self.solver.time_integrator != "rk4":
                raise ValueError("DGTD Huygens coupling requires time_integrator='rk4'")
            if self.mesh.match_yee:
                raise ValueError(
                    "match_yee applies to direct flux. Huygens requires fitted inner and outer surfaces."
                )
        if self.solver.time_integrator != "rk4":
            rk_objects = (
                EigenmodePort,
                NetworkTerminal,
                TransmissionLine,
                VoltageSource,
                *PLANE_WAVES,
            )
            for obj in self.children:
                if isinstance(obj, rk_objects):
                    raise ValueError(
                        f"{type(obj).__name__} inside a DGTD subgrid requires time_integrator='rk4'"
                    )
        return super().make_spec(objects, scene_geometry=scene_geometry)
