"""Triangular and tetrahedral Maxwell solvers for standalone and Yee-coupled DGTD."""

from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from gprMax.mode2d import Mode2DGeometry

from .matching import PROFILES

MAX_FIELD_ORDER = 6
STANDALONE_INTEGRATORS = ("rk4", "ab3", "lts-ab3")
SUBGRID_INTEGRATORS = ("verlet", "lts-verlet")
BROADBAND_PROFILES = tuple(p.name for p in PROFILES.values() if p.transverse)
INTERFACE_MATCHING = ("auto", "auto-scan", *PROFILES)


def require_gmsh() -> None:
    """Check availability without starting a native Gmsh session in the caller."""
    from importlib.util import find_spec

    if find_spec("gmsh") is None:
        raise ImportError(
            "DGTD requires the Gmsh Python module. Install gprMax[dgtd] from PyPI "
            "or your platform's Gmsh SDK. FDTD runs without Gmsh."
        )


def check_mesh_worker(result, context):
    """Distinguish a missing Linux GLU runtime from an invalid geometry."""
    if not result.returncode:
        return
    detail = result.stderr.strip() or f"worker exited with status {result.returncode}"
    if "OSError:" in detail and "libGLU.so" in detail:
        raise ImportError(
            "DGTD could not load Gmsh because the GLU runtime (libGLU.so) is unavailable. "
            "Install your distribution's GLU package (libglu1-mesa on Debian/Ubuntu). "
            "FDTD runs without Gmsh."
        )
    raise ValueError(f"{context}: {detail}")


def _validate_interface_matching(value):
    if not isinstance(value, str) or value not in INTERFACE_MATCHING:
        raise ValueError(f"DGTD interface_matching must be one of {INTERFACE_MATCHING}")


def _validate_receiver_trace(value):
    if not isinstance(value, str) or value not in ("lowest", "average"):
        raise ValueError("DGTD receiver_trace must be 'lowest' or 'average'")


def _validate_lts_levels(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= 4:
        raise ValueError("DGTD lts_levels must be an integer from 1 through 4")


def _default_courant(integrator):
    return 0.25 if integrator in ("ab3", "lts-ab3") else 0.75


def _validate_courant(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
        raise ValueError("DGTD courant must lie in (0, 1]")


def _validate_geometry_order(value):
    if isinstance(value, str) and value == "auto":
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value not in (1, 2, 3):
        raise ValueError("DGTD geometry_order must be 'auto', 1, 2 or 3")


def _geometry_origin(value):
    point = np.asarray(value)
    if point.shape != (3,) or point.dtype.kind not in "iuf" or not np.isfinite(point).all():
        raise ValueError("Gmsh origin requires three finite coordinates in global metres")
    return tuple(map(float, point))


@dataclass(frozen=True)
class _MeshSizing:
    """Size Gmsh elements at max_frequency (Hz), using the material's phase wavelength.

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
    elements_per_attenuation_length: float | None = None

    def __post_init__(self):
        for name in (
            "max_frequency", "elements_per_wavelength", "elements_per_attenuation_length",
            "interface_factor", "growth_rate",
        ):
            value = getattr(self, name)
            if name.startswith("elements_per_") and value is None:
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
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0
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
class _RegionSpec:
    """Geometry, mesh sizing and solver settings for a DG Maxwell domain.

    Physical volume names refer to materials in the model. The materials
    mapping overrides these names. Physical surfaces may be 'pec', 'pmc',
    'yee', or mapped through boundaries to one of those names or a SurfaceImpedanceModel.
    length_scale converts Gmsh coordinates to metres. origin places the Gmsh
    coordinate origin in global metres. order is the field polynomial degree.
    geometry_order specifies the degree of the generated Gmsh coordinate map.
    In 2D, mode records the invariant axis and the three active field components.
    Physical surfaces carry material names and curves carry boundary conditions.
    Set match_yee to mesh rectangular CAD sides on the owning Yee lattice.
    Subgrids use Verlet or LTS-Verlet. Standalone domains use RK4, AB3 or LTS-AB3.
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
    lts_levels: int = 4
    mesh_sizing: _MeshSizing | None = None
    bounds: tuple | None = None
    solid_cad: dict | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    interface_matching: str = "none"
    geometry_order: str | int = "auto"
    mode: Mode2DGeometry | None = None
    receiver_trace: str = "lowest"
    virtual_lines: dict = field(default_factory=dict)
    precision: str = "native"
    hp_refinement: object | None = None
    hp_reference: bool = False
    hp_pml_widths: tuple[float, ...] | None = None
    grade_feeds: bool = True
    terminal_columns: tuple = ()
    terminal_sheets: dict = field(default_factory=dict)
    feed_frequency: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "origin", _geometry_origin(self.origin))
        _validate_geometry_order(self.geometry_order)
        _validate_receiver_trace(self.receiver_trace)
        if self.precision == "mixed" and self.time_integrator in SUBGRID_INTEGRATORS:
            raise ValueError("Mixed DGTD precision requires a standalone domain")
        if (
            isinstance(self.order, bool)
            or not isinstance(self.order, Integral)
            or not 1 <= self.order <= MAX_FIELD_ORDER
        ):
            raise ValueError(f"DGTD order must be an integer from 1 through {MAX_FIELD_ORDER}")
        if self.order > 4 and self.time_integrator in SUBGRID_INTEGRATORS:
            raise ValueError("DGTD field orders above 4 require a standalone domain")
        imported = self.geometry is not None and Path(self.geometry).suffix.lower() == ".msh"
        if self.geometry_order == "auto" and not imported:
            object.__setattr__(self, "geometry_order", min(self.order, 3))
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("DGTD length_scale must be positive and finite")
        if self.time_integrator not in STANDALONE_INTEGRATORS + SUBGRID_INTEGRATORS:
            raise ValueError("DGTD time_integrator must be rk4, ab3, lts-ab3, verlet or lts-verlet")
        if self.courant is None:
            object.__setattr__(self, "courant", _default_courant(self.time_integrator))
        _validate_courant(self.courant)
        _validate_lts_levels(self.lts_levels)
        _validate_interface_matching(self.interface_matching)
        if (
            self.interface_matching not in ("none", "auto", "auto-scan")
            and self.time_integrator not in SUBGRID_INTEGRATORS
        ):
            raise ValueError("Interface matching requires a Verlet subgrid")
        if not isinstance(self.match_yee, bool):
            raise ValueError("DGTD match_yee must be a boolean")
        if self.mesh_sizing is not None and not isinstance(self.mesh_sizing, _MeshSizing):
            raise TypeError("mesh_sizing must be a _MeshSizing")
        if self.solid_cad is not None:
            if any(self.origin):
                raise ValueError(
                    "Gmsh origin applies to imported geometry; native solids use global coordinates"
                )
            if self.geometry is not None:
                raise ValueError("Choose one DG geometry source, native solids or a Gmsh file")
            return
        if self.geometry is None:
            raise ValueError("DGTD requires a Gmsh file or native solid geometry")
        path = Path(self.geometry).resolve()
        if path.suffix.lower() not in {".geo", ".msh"} or not path.is_file():
            raise ValueError(f"DGTD requires an existing Gmsh .geo or .msh file: {path}")
        object.__setattr__(self, "geometry", path)
