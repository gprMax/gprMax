"""Geometry-first tetrahedral Maxwell patch for a Huygens subgrid."""

from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DGTDPatch:
    """Gmsh geometry in global coordinates, with a rectangular physical surface named 'yee'.

    Physical volume names refer to materials on the owning SubGridHSG. The optional
    materials mapping overrides these names. Physical surfaces may be 'pec', 'pmc',
    'yee', or mapped through boundaries to one of those names or a SurfaceImpedanceModel.
    length_scale converts Gmsh coordinates to metres. order is the field polynomial degree.
    Set match_yee to triangulate rectangular CAD sides on the fine Yee lattice.
    """

    geometry: Path | str
    order: int = 2
    materials: dict = field(default_factory=dict)
    boundaries: dict = field(default_factory=dict)
    length_scale: float = 1.0
    courant: float = 0.75
    match_yee: bool = False

    def __post_init__(self):
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, Integral)
            or not 1 <= self.order <= 4
        ):
            raise ValueError("DGTD order must be an integer from 1 through 4")
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("DGTD length_scale must be positive and finite")
        if not 0 < self.courant <= 1:
            raise ValueError("DGTD courant must lie in (0, 1]")
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        path = Path(self.geometry).resolve()
        if path.suffix.lower() not in {".geo", ".msh"} or not path.is_file():
            raise ValueError(f"DGTD requires an existing Gmsh .geo or .msh file: {path}")
        object.__setattr__(self, "geometry", path)
