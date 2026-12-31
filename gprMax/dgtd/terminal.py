"""Electric terminal support and reciprocal field/current operators on simplices."""

from dataclasses import dataclass

import numpy as np

from gprMax.terminal_geometry import gap_endpoints

from .geometry import (
    jacobians,
    map_points,
    mass_matrices,
    quadrature,
)


@dataclass
class _Gap:
    cells: np.ndarray
    length: float
    measure: np.ndarray
    lift: np.ndarray
    bounds: np.ndarray
    metadata: dict
    correction: object = None
    magnetic: tuple | None = None


def _group(op, name, planar):
    if planar:
        names = getattr(op.mesh, "physical_groups", None)
        if names is None:
            names = op.mesh.tri_group
    else:
        names = op.volume_names
    cells = np.flatnonzero(np.asarray(names[: op.physical_count]) == name)
    if not len(cells):
        raise ValueError(f"Unknown DGTD terminal gap {name!r} in the physical mesh")
    return cells


def _centroid(op, cells, planar):
    """Integrate the physical position, including curvature independent of field order."""
    dim = 2 if planar else 3
    if op.geometry_order == 1:
        xyz = op.xyz[cells]
        volumes = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1]))
        return np.average(xyz.mean(axis=1), axis=0, weights=volumes)
    degree = op.geometry_order + dim * (op.geometry_order - 1)
    bary, weights = quadrature(dim, degree)
    if planar:
        points, jac = op.map(bary, cells)
    else:
        points = map_points(op, cells, bary)
        jac = jacobians(op, cells, bary)
    weights = weights * abs(np.linalg.det(jac))
    return np.einsum("kq,kqd->d", weights, points) / weights.sum()


def _segment(op, obj, planar, axis):
    from .current_loop import segment_weights
    from .monitors2d import _point

    if planar and op.tm:
        raise ValueError(
            "A TM voltage terminal uses a unit extrusion. Omit p2 or name a gap."
        )
    if planar:
        ends = np.array([_point(op, point) for point in (obj.point, obj.p2)])
    else:
        from .feed import endpoints
        from .line_projection import project_line

        frequency = getattr(op.spec, "feed_frequency", None)
        ends = endpoints(obj, axis, frequency)
    if not np.isfinite(ends).all():
        raise ValueError("DGTD terminal endpoints must be finite")
    delta = ends[1, axis] - ends[0, axis]
    # Integrate in canonical order so reversing the path negates the exact same row.
    a, b = ends if delta > 0 else ends[::-1]
    if not planar:
        cells, integral, bounds, metadata, correction = project_line(
            op, obj, axis, a, b, frequency
        )
        measure = -np.sign(delta) * integral
        mass = mass_matrices(op, cells)
        lift = np.linalg.solve(mass, measure[..., None])[..., 0]
        metadata.update(Position=ends.mean(axis=0), P1=ends[0], P2=ends[1])
        if frequency is not None:
            metadata["FeedFrequency"] = frequency
        if obj.p2 is None:
            metadata["Position"] = obj.point
        return _Gap(cells, abs(delta), measure, lift, bounds, metadata, correction)
    ids, basis = segment_weights(
        op, None, None, a, b, label="terminal segment", average=True
    )
    cells, index = np.unique(ids.ravel(), return_inverse=True)
    measure = np.zeros((len(cells), op.n))
    np.add.at(measure, index, -delta * basis)
    mass = op.mass[cells]
    lift = np.linalg.solve(mass, measure[..., None])[..., 0]
    metadata = dict(Position=ends.mean(axis=0), P1=ends[0], P2=ends[1])
    return _Gap(cells, abs(delta), measure, lift, ends, metadata)


def _sheet(op, obj, axis, rectangle):
    """Integrate the impressed surface-current jump and its electric flux trace."""
    from . import SUBGRID_INTEGRATORS
    from .flux_ntff import rectangle_traces
    from .line_circuit import SheetFlux

    a, b = np.asarray(rectangle)
    normal = int(np.flatnonzero(a == b)[0])
    if axis == normal:
        raise ValueError("A sheet gap requires an in-plane polarisation")
    length, width = (b - a)[[axis, 3 - normal - axis]]
    tol = max(max(length, width) * 1e-9, np.max(np.abs(rectangle)) * 1e-14)
    bary, weights = quadrature(2, op.ref.order + 2 * (op.geometry_order - 1))
    k, f, other, _, _, area = rectangle_traces(
        op, normal, 1, a, b, bary, weights, tol, f"sheet gap {obj.gap!r}"
    )
    cells = np.r_[k, other]
    if (
        np.unique(op.bulk.law_ids[cells]).size != 1
        or op.bulk.special[cells].any()
        or op.medium[cells, 2:4].any()
    ):
        raise ValueError(
            "A DGTD sheet gap needs one lossless isotropic material on both sides"
        )
    # op.plus pairs each right trace with the corresponding left basis node.
    nodes = np.vstack((op.ref.faces[f], op.plus[k, f] % op.n))
    integral = area @ op.ref.triangle.basis(bary) / (2 * width)
    measure = np.zeros((len(cells), op.n))
    measure[np.arange(len(cells))[:, None], nodes] = -np.vstack((integral, integral))
    lift = np.linalg.solve(mass_matrices(op, cells), measure[..., None])[..., 0]
    correction = magnetic = None
    central = op.spec.time_integrator in SUBGRID_INTEGRATORS
    if not central:
        if (
            getattr(obj, "resistance", None) == 0
            and getattr(obj, "stop", None) is not None
        ):
            raise ValueError(
                "A gated hard voltage requires a volume gap or a positive series resistance"
            )
        eta = op.medium[cells[0], 4]
        correction = SheetFlux(eta * length / (2 * width))
        # t × n selects the component of H on the lower side. The magnetic
        # lift has the opposite sign to its coefficient in the voltage row.
        direction = np.cross(np.eye(3)[axis], np.eye(3)[normal])
        component = 3 - normal - axis
        signs = np.repeat([1.0, -1.0], len(k))
        magnetic = (component, -eta * direction[component] * signs[:, None])
    centre = (a + b) / 2
    p1, p2 = gap_endpoints(centre, np.asarray(rectangle), axis)
    metadata = dict(
        Position=centre,
        P1=p1,
        P2=p2,
        FeedModel="sheet",
        FeedWidth=width,
        FeedSheetArea=length * width,
        FeedBounds=np.asarray(rectangle),
        GapSheetGroup=obj.gap,
        FeedFlux="central" if central else "upwind",
        FeedFluxResistance=0.0 if central else correction.resistance,
    )
    return _Gap(
        cells,
        length,
        measure,
        lift,
        np.asarray(rectangle),
        metadata,
        correction,
        magnetic,
    )


def _resolve(op, obj, axis, planar):
    from .monitors2d import _point

    if obj.gap is not None:
        rectangle = getattr(op.spec, "terminal_sheets", {}).get(obj.gap)
        if rectangle is not None:
            # Imported meshes may define additional physical groups that were
            # unknown when the region's geometry tags were checked.
            if obj.gap in op.volume_names[: op.physical_count]:
                raise ValueError(f"Sheet gap {obj.gap!r} conflicts with a volume group")
            return _sheet(op, obj, axis, rectangle)
        cells = _group(op, obj.gap, planar)
    elif not planar or getattr(obj, "p2", None) is not None:
        return _segment(op, obj, planar, axis)
    else:
        # Store the physical plane coordinate, including translated planes,
        # rather than the signed infinity used in the input.
        position = _point(op, obj.point)
        uv = position[list(op.axes[:2])]
        cells, _ = op.locate(uv[None])
        if cells[0] < 0:
            raise ValueError("2D DGTD VoltageSource lies outside the meshed plane")

    geometry = getattr(op, "geometry_nodes", None)
    nodes = (op.xyz if geometry is None else geometry)[cells]
    if planar and op.tm:
        length = 1.0
    else:
        length = float(np.ptp(nodes[..., op.axes.index(axis) if planar else axis]))
    mass = op.mass[cells] if planar else mass_matrices(op, cells)
    integrals = mass.sum(axis=1)
    # A named gap (or a single triangle in 2D) measures V = -L <E>.
    scale = -length / integrals.sum()
    measure = scale * integrals
    lift = np.full_like(integrals, scale)
    if obj.gap is None:
        bounds = np.asarray([position])
    else:
        position = _centroid(op, cells, planar)
        bounds = np.array([nodes.min(axis=(0, 1)), nodes.max(axis=(0, 1))])
        if planar:
            coords = np.broadcast_to(
                np.asarray(op.spec.bounds[0], float), (3, 3)
            ).copy()
            coords[:, op.axes[:2]] = np.vstack((position, bounds))
            position, bounds = coords[0], coords[1:]
    metadata = dict(Position=position)
    if not planar:
        # Named groups use the same centroid and positive-axis convention as
        # a Yee volume. Integrate the actual tetrahedra, including curved maps.
        p1, p2 = gap_endpoints(position, bounds, axis)
        metadata.update(
            FeedModel="volume",
            FeedBounds=bounds,
            FeedArea=integrals.sum() / length,
            P1=p1,
            P2=p2,
        )
    return _Gap(cells, length, measure, lift, bounds, metadata)


def _gap(op, obj):
    direction = obj.polarisation.lower()
    if direction not in ("x", "y", "z"):
        raise ValueError("DG terminal polarisation must be x, y or z")
    planar = hasattr(op, "components")
    if planar and "E" + direction not in op.components:
        raise ValueError(f"VoltageSource E{direction} is inactive in {op.mode.mode}")
    # Keep the compiled support on the owning mesh. Refinement builds a new
    # operator, while hp selection, stability estimates and binding share it.
    if not hasattr(op, "_terminal_gaps"):
        op._terminal_gaps = {}
    # The drive type affects both the line compensation and whether an
    # upwind sheet is admissible. A passive branch may already be cached.
    gated_hard = (
        getattr(obj, "resistance", None) == 0 and getattr(obj, "stop", None) is not None
    )
    key = (direction, obj.gap, gated_hard)
    if obj.gap is None:
        p2 = getattr(obj, "p2", None)
        key += (
            tuple(obj.point),
            None if p2 is None else tuple(p2),
            obj.radius,
        )
    if key not in op._terminal_gaps:
        op._terminal_gaps[key] = _resolve(op, obj, "xyz".index(direction), planar)
    gap = op._terminal_gaps[key]
    if planar and op.pml_nodes[gap.cells].any():
        raise ValueError("A 2D DGTD voltage gap cannot enter a PML")
    return gap


def terminal_bounds(op, obj):
    """Return the complete support for PML and radiation-surface checks."""
    from gprMax.user_objects import cmds_multiuse as multi

    if not isinstance(
        obj, (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)
    ):
        return (obj.point,)
    return _gap(op, obj).bounds


def terminal_correction(op, obj):
    if hasattr(op, "components"):
        return None
    return _gap(op, obj).correction


def terminal_metadata(op, obj):
    return _gap(op, obj).metadata


def terminal_rows(op, obj):
    """Return the voltage functional and its physical electric mass dual.

    Their pairing is the voltage rate per ampere used by the circuit solve.
    """
    from .native_ports import _row

    gap = _gap(op, obj)
    cells = gap.cells
    if hasattr(op, "components"):
        width = 3
        axis = op.components.index("E" + obj.polarisation.lower())
        inverse = op.inverse_mass[cells, axis]
    else:
        width = 6
        axis = "xyz".index(obj.polarisation.lower())
        inverse = (
            op.bulk.inverse_mass(cells)[:, axis] if op.bulk else op.medium[cells, 0]
        )
    ids = width * (cells[:, None] * op.n + np.arange(op.n)) + axis
    response = gap.lift * inverse[:, None]
    measure = gap.measure
    if gap.magnetic is not None:
        component, factor = gap.magnetic
        ids = np.vstack((ids, ids - axis + 3 + component))
        measure = np.vstack((measure, factor * measure))
        response = np.vstack((response, -factor * gap.lift * op.medium[cells, 1, None]))
    # The E and H contributions may cancel. Bound both for explicit time stepping.
    beta = (
        np.sum(abs(measure * response))
        if gap.magnetic is not None
        else np.sum(measure * response)
    )
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Unresolved DGTD terminal gap")
    return (
        cells,
        gap.length,
        _row(ids, measure, op.size),
        _row(ids, response, op.size),
        beta,
    )


def _overlap(a, b, axis):
    """Only a shared length of a directed feed counts as a duplicate segment."""
    if "P2" not in a.metadata or "P2" not in b.metadata:
        return False  # Planar point sources may have parallel finite branches.
    transverse = np.arange(3) != axis
    tol = 64 * np.finfo(float).eps * max(abs(a.bounds).max(), abs(b.bounds).max())
    if "FeedArea" in a.metadata and "FeedArea" in b.metadata:
        return np.all(
            np.minimum(a.bounds[1], b.bounds[1]) - np.maximum(a.bounds[0], b.bounds[0])
            > tol
        )
    if np.any(abs(a.bounds[0, transverse] - b.bounds[0, transverse]) > tol):
        return False
    x, y = a.bounds[:, axis], b.bounds[:, axis]
    return min(x.max(), y.max()) - max(x.min(), y.min()) > tol


def validate_support(op, terminals):
    """Check physical duplicates and coupling before restricting rows to an MPI rank."""
    from itertools import combinations

    for (obj, constrained), (other, other_constrained) in combinations(terminals, 2):
        direction = obj.polarisation.lower()
        if (obj.gap is None) != (other.gap is None):
            auto, named = (obj, other) if obj.gap is None else (other, obj)
            if not hasattr(op, "components"):
                if np.intersect1d(_gap(op, auto).cells, _gap(op, named).cells).size:
                    raise ValueError(
                        "An automatic DGTD feed overlaps a named gap. Use separate volumes."
                    )
        if direction != other.polarisation.lower():
            continue
        a, b = _gap(op, obj), _gap(op, other)
        # Named gaps may have parallel finite circuit branches. Their P1/P2
        # attributes describe contact centres, not independent current paths.
        if obj.gap is None and other.gap is None and _overlap(a, b, "xyz".index(direction)):
            raise ValueError(
                "Overlapping DG terminals require their own gap and polarisation"
            )
        if (
            not (constrained or other_constrained)
            or not np.intersect1d(a.cells, b.cells).size
        ):
            continue
        # The hard and network solvers impose one scalar constraint at a
        # time. A nonzero mass pairing would change an earlier voltage.
        _, _, voltage, _, beta = terminal_rows(op, obj)
        _, _, _, lift, other_beta = terminal_rows(op, other)
        cross = voltage.multiply(lift).sum()
        if abs(cross) > 1e-12 * np.sqrt(beta * other_beta):
            raise ValueError(
                "A DG network or hard voltage constraint requires its own gap and polarisation "
                "with a voltage row independent of the other terminal loads"
            )
