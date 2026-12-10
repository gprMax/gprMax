"""Geometry, physics-controlled mesh and time integration declarations for tetrahedral DG."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import DGTDMeshSizing, DGTDPatch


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
    length_scale converts CAD coordinates to metres.
    """

    path: Path | str
    materials: dict = field(default_factory=dict)
    boundaries: dict = field(default_factory=dict)
    length_scale: float = 1.0


@dataclass(frozen=True)
class DGTDMesh:
    """Physics-controlled Gmsh target sizes. Length overrides are in metres.

    Presets adjust the wavelength, wall, curvature and growth controls together.
    Explicit controls override the corresponding preset component. max_frequency
    is in Hz and defaults to the highest source/analysis band declared on the owner.
    min_size floors the requested target; Gmsh may make smaller elements to fit CAD.
    """

    preset: str = "normal"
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
        name = str(self.preset).strip().lower().replace("-", "_").replace(" ", "_")
        name = {"very_fine": "extra_fine", "very_coarse": "extra_coarse"}.get(name, name)
        if name not in _PRESETS:
            raise ValueError(f"Unknown DGTD mesh preset {name!r}. Choose from {self.presets}")
        object.__setattr__(self, "preset", name)
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        self.sizing(1.0)  # Validate explicit overrides even before a scene exists.

    def sizing(self, inferred_frequency):
        count, ratio, growth, curvature = _PRESETS[self.preset]
        frequency = self.max_frequency if self.max_frequency is not None else inferred_frequency
        if frequency is None:
            raise ValueError(
                "DGTD mesh needs max_frequency in Hz, a band-limited Waveform, "
                "an EigenmodeBand or NTFF analysis frequencies"
            )
        return DGTDMeshSizing(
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
class DGTDSolver:
    """Polynomial degree (1 through 4) and explicit time integration on the run backend."""

    field_order: int = 2
    time_integrator: str = "rk4"
    courant: float | None = None
    backend: str = "auto"

    def __post_init__(self):
        if (
            isinstance(self.field_order, bool)
            or not isinstance(self.field_order, (int, np.integer))
            or not 1 <= self.field_order <= 4
        ):
            raise ValueError("DGTD field_order must be an integer from 1 through 4")
        if self.backend not in ("auto", "cpu", "cython", "cuda"):
            raise ValueError("DGTD backend must be auto, cython, cpu or cuda")
        if self.time_integrator not in ("rk4", "ab3", "lts-ab3"):
            raise ValueError("DGTD time_integrator must be rk4, ab3 or lts-ab3")
        if self.courant is not None and not 0 < self.courant <= 1:
            raise ValueError("DGTD courant must lie in (0, 1]")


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
        if not isinstance(obj, UserObject) or isinstance(obj, GeometryUserObject):
            raise TypeError("DGTD regions take GmshGeometry, DGTDMesh, DGTDSolver or a model object")
        self.children.append(obj)

    def make_spec(self, objects=()):
        from .native_ports import validate_modal_options

        validate_modal_options((*objects, *self.children) if isinstance(self, DGTDDomain) else self.children)
        geo = self.geometry
        if geo is None:
            raise ValueError(f"DGTD region {self.id!r} requires GmshGeometry")
        imported = Path(geo.path).suffix.lower() == ".msh"
        if imported and "mesh" in self._declarations:
            raise ValueError("DGTDMesh controls CAD generation; supply .geo to remesh an imported .msh")
        if self.mesh.match_yee and not isinstance(self, SubGridDGTD):
            raise ValueError("match_yee requires a Yee host")
        sizing = None
        if not imported:
            frequency = None if self.mesh.max_frequency is not None else _frequency((*objects, *self.children))
            sizing = self.mesh.sizing(frequency)
        return DGTDPatch(
            geometry=geo.path,
            length_scale=geo.length_scale,
            materials=geo.materials,
            boundaries=geo.boundaries,
            order=self.solver.field_order,
            time_integrator=self.solver.time_integrator,
            courant=self.solver.courant,
            mesh_sizing=sizing,
            match_yee=self.mesh.match_yee,
            interface_flux=getattr(self, "interface_flux", "alternating"),
            interface_time=getattr(self, "interface_time", "held"),
            bounds=None if self.p1 is None else (self.p1, self.p2),
        )

    @property
    def host_children(self):
        """Declarations shared with the coupled grid's material and waveform tables."""
        from gprMax.user_objects.cmds_multiuse import (
            Material,
            MaterialFromDatabase,
            Rx,
            SurfaceImpedance,
            Waveform,
        )

        return [
            obj
            for obj in self.children
            if isinstance(obj, (Material, MaterialFromDatabase, Rx, SurfaceImpedance, Waveform))
        ]

    @property
    def runtime_children(self):
        host = self.host_children
        return [obj for obj in self.children if obj not in host]

    def attach(self, grid, backend, objects):
        requested = self.solver.backend
        if requested == "cython":
            requested = "cpu"
        if requested not in ("auto", backend):
            raise ValueError(f"DGTD region {self.id!r} requests {requested} on a {backend} host")
        grid.dgtd_region = self
        grid.dgtd = self.make_spec(objects)

    @property
    def patch(self):
        return self.make_spec()


class DGTDDomain(_Region):
    """Standalone geometry-first domain. Optional signed bounds are in global metres."""

    def __init__(self, p1=None, p2=None, id="dgtd"):
        super().__init__(p1, p2, id)


class SubGridDGTD(_Region):
    """Geometry-first patch on a main Yee grid or in the working volume of a SubGridHSG."""

    def __init__(self, p1=None, p2=None, id="dgtd", *, interface_flux="alternating", interface_time="held"):
        super().__init__(p1, p2, id)
        self.interface_flux = interface_flux
        self.interface_time = interface_time
