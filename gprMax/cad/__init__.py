# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact CAD in metres and degrees. OpenCASCADE loads at first construction."""

from .assembly import Assembly
from .geometry import CADGeometry, decode_shape
from .io.exchange import read_brep, read_stl
from .io.step import read_step
from .sketch import Sketch
from .visualization import save_preview
from .wcs import WCS

Box = CADGeometry.box
Cylinder = CADGeometry.cylinder
Disk = CADGeometry.disk
Polygon = CADGeometry.polygon
loft = CADGeometry.loft
