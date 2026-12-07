"""Geometry-first tetrahedral Maxwell patch for a Huygens subgrid."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np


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
        if (
            isinstance(self.curvature_points, bool)
            or not isinstance(self.curvature_points, Integral)
            or self.curvature_points < 3
        ):
            raise ValueError("DGTD curvature_points must be an integer of at least 3 per circle")

    def resolution(self, order):
        return self.elements_per_wavelength or 10.0 / order


@dataclass(frozen=True)
class DGTDPatch:
    """Gmsh geometry in global coordinates, with a rectangular physical surface named 'yee'.

    Physical volume names refer to materials on the owning SubGridHSG. The optional
    materials mapping overrides these names. Physical surfaces may be 'pec', 'pmc',
    'yee', or mapped through boundaries to one of those names or a SurfaceImpedanceModel.
    length_scale converts Gmsh coordinates to metres. order is the field polynomial degree.
    Set match_yee to triangulate rectangular CAD sides on the fine Yee lattice.
    time_integrator selects low-storage RK4, uniform AB3, or two-rate LTS-AB3.
    Supply mesh_sizing to generate a wavelength- and interface-graded mesh from CAD.
    """

    geometry: Path | str
    order: int = 2
    materials: dict = field(default_factory=dict)
    boundaries: dict = field(default_factory=dict)
    length_scale: float = 1.0
    courant: float | None = None
    match_yee: bool = False
    time_integrator: str = "rk4"
    mesh_sizing: DGTDMeshSizing | None = None

    def __post_init__(self):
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
        if self.courant is None:
            object.__setattr__(self, "courant", 0.75 if self.time_integrator == "rk4" else 0.25)
        if not 0 < self.courant <= 1:
            raise ValueError("DGTD courant must lie in (0, 1]")
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        if self.mesh_sizing is not None and not isinstance(self.mesh_sizing, DGTDMeshSizing):
            raise TypeError("mesh_sizing must be a DGTDMeshSizing")
        path = Path(self.geometry).resolve()
        if path.suffix.lower() not in {".geo", ".msh"} or not path.is_file():
            raise ValueError(f"DGTD requires an existing Gmsh .geo or .msh file: {path}")
        object.__setattr__(self, "geometry", path)
