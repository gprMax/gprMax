"""Geometry-first tetrahedral Maxwell solver for standalone domains and Yee-coupled DGTD subgrids."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def _geometry_origin(value):
    point = np.asarray(value)
    if point.shape != (3,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all():
        raise ValueError("Gmsh origin requires three finite coordinates in global metres")
    return tuple(map(float, point))


@dataclass(frozen=True)
class DGTDMeshSizing:
    """Size Gmsh tetrahedra at max_frequency (Hz), using the material's phase wavelength.

    elements_per_wavelength defaults to 10 / field order. interface_factor scales
    the smaller adjacent bulk target at a material jump or an opaque wall.
    growth_rate controls the transition away from fitted curves and surfaces.
    curvature_points is Gmsh's minimum requested resolution per circle.
    """

    max_frequency: float
    elements_per_wavelength: float | None = None
    interface_factor: float = 0.6
    growth_rate: float = 1.4
    curvature_points: int = 24
    min_size: float | None = None
    max_size: float | None = None
    boundary_size: float | None = None
    preset: str | None = None

    def __post_init__(self):
        for name in ("max_frequency", "elements_per_wavelength", "interface_factor", "growth_rate"):
            value = getattr(self, name)
            if name == "elements_per_wavelength" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"DGTD mesh {name} must be positive and finite")
        if self.interface_factor > 1 or self.growth_rate < 1:
            raise ValueError("DGTD interface_factor must be at most 1 and growth_rate at least 1")
        for name in ("min_size", "max_size", "boundary_size"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0
            ):
                raise ValueError(f"DGTD {name} must be a positive finite length in metres")
        if self.min_size is not None and any(
            cap is not None and self.min_size > cap for cap in (self.max_size, self.boundary_size)
        ):
            raise ValueError("DGTD min_size exceeds the specified size cap")
        if (
            isinstance(self.curvature_points, bool)
            or not isinstance(self.curvature_points, Integral)
            or self.curvature_points < 3
        ):
            raise ValueError("DGTD curvature_points must be an integer of at least 3 per circle")

    def resolution(self, order):
        return self.elements_per_wavelength or 10.0 / order


@dataclass(frozen=True)
class DGTDRegionSpec:
    """Geometry, mesh sizing and solver settings for a tetrahedral Maxwell domain.

    For a DGTD subgrid, tag its rectangular exterior 'yee' and add the specification
    to a Scene for direct coupling, or pass it to a SubGridHSG. Physical volume
    names refer to materials in the model. The optional materials mapping
    overrides these names. Physical surfaces may be 'pec', 'pmc',
    'yee', or mapped through boundaries to one of those names or a SurfaceImpedanceModel.
    length_scale converts Gmsh coordinates to metres. origin places the Gmsh
    coordinate origin in global metres. order is the field polynomial degree.
    Set match_yee to triangulate rectangular CAD sides on the owning Yee lattice.
    time_integrator selects low-storage RK4, uniform AB3, or two-rate LTS-AB3.
    The characteristic interface flux damps the tangential electric jump.
    Symmetric interface timing pairs the two edge impulses with the exterior leapfrog work.
    Supply mesh_sizing to generate a wavelength- and interface-graded mesh from CAD.
    """

    geometry: Path | str | None
    order: int = 2
    materials: dict = field(default_factory=dict)
    boundaries: dict = field(default_factory=dict)
    length_scale: float = 1.0
    courant: float | None = None
    match_yee: bool = False
    time_integrator: str = "rk4"
    mesh_sizing: DGTDMeshSizing | None = None
    interface_flux: str = "alternating"
    interface_time: str = "held"
    bounds: tuple | None = None
    solid_cad: dict | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "origin", _geometry_origin(self.origin))
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, Integral)
            or not 1 <= self.order <= 4
        ):
            raise ValueError("DGTD order must be an integer from 1 through 4")
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("DGTD length_scale must be positive and finite")
        if self.time_integrator not in ("rk4", "ab3", "lts-ab3"):
            raise ValueError("DGTD time_integrator must be rk4, ab3, or lts-ab3")
        if self.interface_flux not in ("alternating", "characteristic"):
            raise ValueError("DGTD interface_flux must be alternating or characteristic")
        if self.interface_time not in ("held", "symmetric"):
            raise ValueError("DGTD interface_time must be held or symmetric")
        if self.courant is None:
            object.__setattr__(self, "courant", 0.75 if self.time_integrator == "rk4" else 0.25)
        if not 0 < self.courant <= 1:
            raise ValueError("DGTD courant must lie in (0, 1]")
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        if self.mesh_sizing is not None and not isinstance(self.mesh_sizing, DGTDMeshSizing):
            raise TypeError("mesh_sizing must be a DGTDMeshSizing")
        if self.solid_cad is not None:
            if any(self.origin):
                raise ValueError("Gmsh origin applies to imported geometry; native solids use global coordinates")
            if self.geometry is not None:
                raise ValueError("Choose one DG geometry source, native solids or a Gmsh file")
            return
        if self.geometry is None:
            raise ValueError("DGTD requires a Gmsh file or native solid geometry")
        path = Path(self.geometry).resolve()
        if path.suffix.lower() not in {".geo", ".msh"} or not path.is_file():
            raise ValueError(f"DGTD requires an existing Gmsh .geo or .msh file: {path}")
        object.__setattr__(self, "geometry", path)
