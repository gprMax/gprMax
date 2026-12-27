"""Cartesian UPML profiles shared by triangular and tetrahedral DG operators."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import epsilon_0

from gprMax.ntff.interface import validate_identifier
from gprMax.pml import CFSParameter
from gprMax.user_objects.cmds_multiuse import PMLCFS, PMLSlab, VirtualWaveguide
from gprMax.user_objects.cmds_singleuse import PMLFormulation


@dataclass(frozen=True)
class Profile:
    """One stretch 1 + d/s, where d is a graded conductivity divided by epsilon_0."""

    order: int = 3
    reverse: bool = False
    minimum: float = 0.0
    maximum: float | None = None

    @classmethod
    def from_object(cls, obj):
        p = obj.kwargs
        for term in ("alpha", "kappa", "sigma"):
            default = "cubic" if term == "sigma" else "constant"
            if p.get(term + "scalingprofile", default) not in CFSParameter.scalingprofiles:
                raise ValueError(f"Unknown DGTD PML {term} scaling profile")
            if p.get(term + "scalingdirection", "forward") not in CFSParameter.scalingdirections:
                raise ValueError(f"Unknown DGTD PML {term} scaling direction")
        if any(
            float(p.get(term + suffix, expected)) != expected
            for term, expected in (("alpha", 0), ("kappa", 1))
            for suffix in ("min", "max")
        ):
            raise ValueError("DGTD Cartesian UPML requires alpha=0 and kappa=1")
        order = CFSParameter.scalingprofiles[p.get("sigmascalingprofile", "cubic")]
        reverse = p.get("sigmascalingdirection", "forward") == "reverse"
        minimum = float(p.get("sigmamin", 0.0))
        maximum = p.get("sigmamax")
        if str(maximum).lower() == "none":
            maximum = None
        else:
            maximum = float(maximum)
            if not np.isfinite(maximum) or maximum <= 0 or maximum < minimum:
                raise ValueError("DGTD PML sigmamax must be positive and at least sigmamin")
        if not np.isfinite(minimum) or minimum < 0:
            raise ValueError("DGTD PML sigmamin must be finite and nonnegative")
        return cls(order, reverse, minimum, maximum)

    def rates(self, depth, auto_cubic, *, bound=False, nodal=False):
        """Sample normalized depth, zero outside, with profile-independent optical depth."""
        lo = self.minimum / epsilon_0
        hi = (
            auto_cubic * ((self.order + 1) / 4)
            if self.maximum is None
            else self.maximum / epsilon_0
        )
        if lo > hi:
            raise ValueError("DGTD PML sigmamin exceeds the automatic maximum")
        u = np.clip(depth, 0.0, 1.0)
        if self.reverse:
            # A decreasing profile can peak *inside* a cut element. Bound it
            # conservatively at every vertex on the stretched side.
            u = 1.0 if bound else 1 - u
        active = depth > 0
        if nodal and (self.reverse or lo > 0 or self.order == 0):
            # At a discontinuous entrance keep the interior trace unstretched,
            # and allow the absorber-side trace to see its one-sided limit.
            tol = 64 * np.finfo(float).eps
            active = (depth >= -tol) & np.any(depth > tol, axis=-1, keepdims=True)
        return np.where(active, lo + (hi - lo) * u**self.order, 0.0)

    def write(self, group):
        name = next(
            key for key, order in CFSParameter.scalingprofiles.items() if order == self.order
        )
        group.attrs.update(
            sigmascalingprofile=name,
            sigmascalingdirection="reverse" if self.reverse else "forward",
            sigmamin=self.minimum,
            sigmamax="auto" if self.maximum is None else self.maximum,
        )


class Profiles:
    """Resolve the domain, virtual guide and internal slab profile names once."""

    def __init__(self, objects):
        named, terms = set(), {}
        for obj in objects:
            if isinstance(obj, PMLFormulation):
                if obj.formulation != "UPML":
                    raise ValueError("Native DGTD supports Cartesian UPML, not RIPML")
                if obj.id in named:
                    raise ValueError(f"Duplicate DGTD PML formulation {obj.id!r}")
                named.add(obj.id)
            elif isinstance(obj, PMLCFS):
                key = obj.kwargs.get("profile_id")
                if key in terms:
                    raise ValueError("DGTD UPML takes one sigma profile per ID")
                terms[key] = Profile.from_object(obj)
        self.by_id = {key: terms.get(key, Profile()) for key in named | terms.keys() | {None}}
        self.default = self.by_id[None]
        for key in self.by_id.keys() - {None}:
            validate_identifier("DGTD PML profile", key)
        self.ports = {}
        for obj in objects:
            if isinstance(obj, VirtualWaveguide):
                spec = obj.specification()
                self.ports[spec.port] = spec.profile_id
                self.get(spec.profile_id)

    def get(self, key):
        if key not in self.by_id:
            raise ValueError(f"Unknown DGTD PML profile {key!r}")
        return self.by_id[key]

    def port(self, number):
        return self.get(self.ports.get(number))

    def write(self, group, slabs=()):
        if self.by_id == {None: Profile()} and not slabs:
            return
        parent = group.create_group("pml")
        self.default.write(parent)
        for key, profile in self.by_id.items():
            if key is not None:
                profile.write(parent.create_group(f"profiles/{key}"))
        for number, key in self.ports.items():
            if key is not None:
                parent.attrs[f"port{number}_profile"] = key
        for slab in slabs:
            child = parent.create_group(f"slabs/{slab.id}")
            child.attrs.update(
                p1=slab.lower,
                p2=slab.upper,
                maximum_face=slab.face,
                build_pec=slab.build_pec,
                profile_id=slab.profile_id or "",
            )
            child["elements"] = slab.cells


@dataclass
class Slab:
    """A fitted rectangular section with one axis of stretching."""

    id: str
    lower: np.ndarray
    upper: np.ndarray
    axis: int
    face: str
    build_pec: bool
    profile_id: str | None
    profile: Profile
    cells: np.ndarray | None = None

    @property
    def width(self):
        return self.upper[self.axis] - self.lower[self.axis]

    def rates(self, xyz, auto_cubic, *, bound=False):
        depth = (xyz[..., self.axis] - self.lower[self.axis]) / self.width
        if self.face.endswith("0"):
            depth = 1 - depth
        return self.profile.rates(depth, auto_cubic, bound=bound, nodal=len(self.lower) == 2)

    def fit(self, op, interior):
        """Check full mesh coverage, including any high-order geometry nodes."""
        lo, hi = self.lower, self.upper
        tol = 1e-9 * np.max(hi - lo)
        if np.any(lo < interior[0] - tol) or np.any(hi > interior[1] + tol):
            raise ValueError(f"DGTD PML slab {self.id!r} lies outside the non-PML interior")
        physical = op.xyz[: op.physical_count]
        inside = ((physical >= lo - tol) & (physical <= hi + tol)).all(axis=(1, 2))
        self.cells = np.flatnonzero(inside)
        if getattr(op, "geometry_nodes", None) is not None:
            points = op.geometry_nodes[self.cells]
            if np.any(points < lo - tol) or np.any(points > hi + tol):
                raise ValueError("DGTD PML slab cuts curved elements")
        # A complete conforming block has the same volume as its straight
        # simplex tessellation, since internal curved facets cancel in pairs.
        vertices = physical[self.cells]
        jac = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))
        volume = np.sum(jac) / (6 if len(lo) == 3 else 2)
        if not np.isclose(volume, np.prod(hi - lo), atol=0, rtol=1e-8):
            raise ValueError(f"DGTD PML slab {self.id!r} needs a conforming, filled mesh block")


def slabs(objects, profiles, mode=None):
    """Parse rectangular slabs. Planar slabs span the invariant direction."""
    result = []
    axes = list(range(3))
    if mode is not None:
        w = mode.invariant_axis
        axes = [(w + 1) % 3, (w + 2) % 3]
    for obj in objects:
        if not isinstance(obj, PMLSlab):
            continue
        p = obj.kwargs
        key = p.get("id")
        if key is None:
            key = f"internal_pml_{len(result) + 1}"
        validate_identifier("DGTD PML slab", key)
        if any(s.id == key for s in result):
            raise ValueError(f"Duplicate DGTD PML slab {key!r}")
        face = str(p.get("maximum_face", "")).lower()
        if face not in PMLSlab.FACE_TO_DIRECTION or "xyz".index(face[0]) not in axes:
            raise ValueError("DGTD PMLSlab requires maximum_face on a physical axis")
        axis = axes.index("xyz".index(face[0]))
        corners = np.asarray([p.get("p1"), p.get("p2")], dtype=float)
        if corners.shape != (2, 3):
            raise ValueError("DGTD PMLSlab requires two three-dimensional corners")
        if mode is not None and not np.isposinf(corners[1, w]):
            raise ValueError("DGTD 2D PMLSlab must span the invariant axis through infinity")
        lower, upper = corners[:, axes]
        if not np.isfinite([lower, upper]).all() or not np.all(upper > lower):
            raise ValueError("DGTD PMLSlab requires ordered, finite physical bounds")
        if any(np.all((s.lower < upper) & (s.upper > lower)) for s in result):
            raise ValueError("DGTD PML slabs must not overlap")
        build = p.get("build_pec", True)
        if not isinstance(build, bool):
            raise ValueError("DGTD PMLSlab build_pec must be a boolean")
        profile_id = p.get("profile_id")
        result.append(
            Slab(key, lower, upper, axis, face, build, profile_id, profiles.get(profile_id))
        )
    return result


def embed_slabs(objects, cad, mode):
    """Imprint entrances on the CAD and optionally add side walls and a closed end."""
    if not any(isinstance(obj, PMLSlab) for obj in objects):
        return
    layers = slabs(objects, Profiles(objects), mode)
    if cad is None:
        if any(layer.build_pec for layer in layers):
            raise ValueError(
                "Imported DGTD meshes need PMLSlab(build_pec=False) and supplied walls"
            )
        return
    cad["solids"] = list(cad["solids"])
    bounds = np.asarray(cad["bounds"])
    axes = list(range(3))
    if mode is not None:
        w = mode.invariant_axis
        axes = [(w + 1) % 3, (w + 2) % 3]
    for layer in layers:
        for i, axis in enumerate(axes):
            for side, plane in enumerate((layer.lower[i], layer.upper[i])):
                if plane == bounds[side, axis]:
                    continue
                a, b = layer.lower.copy(), layer.upper.copy()
                a[i] = b[i] = plane
                entrance = i == layer.axis and side == int(layer.face.endswith("0"))
                if entrance or not layer.build_pec:
                    cad["planes"].append((a.tolist(), b.tolist()))
                else:
                    lo, hi = bounds.copy()
                    lo[axes], hi[axes] = a, b
                    cad["solids"].append(
                        ("Plate", dict(p1=lo.tolist(), p2=hi.tolist(), material_id="pec"))
                    )
