"""Observation-weighted hp estimates on the physical DGTD adjacency graph.

Solve a screened transport adjoint for a *scalar* field-error envelope.
This is a cheap sensitivity surrogate. It has no phase, polarization
conversion or frequency-specific cancellation of a Maxwell adjoint.
"""

from copy import copy

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from .hp_selection import _centers


def _receivers(op, objects):
    from gprMax.user_objects.cmds_multiuse import Rx, RxArray
    from .current_loop import CURRENTS, current_row, loop_center, loop_size
    from .field_monitors import FieldLocator, array_points
    from .monitors2d import _point, receiver_weights

    planar = hasattr(op, "perimeter")
    locator = None
    for obj in objects:
        if isinstance(obj, RxArray):
            array = copy(obj)
            if planar:
                array.lower_point = _point(op, obj.lower_point)
                array.upper_point = _point(op, obj.upper_point)
            points = array_points(array)
        elif isinstance(obj, Rx):
            points = np.array([_point(op, obj.point) if planar else obj.point], float)
        else:
            continue
        if not planar and locator is None:
            locator = FieldLocator(op)
        # Current probes observe the circulation along the loop legs. The
        # centre may lie in a cell with no support in that measurement.
        if isinstance(obj, Rx) and obj.outputs is not None:
            lengths = loop_size(obj, obj.outputs)
            if lengths is not None:
                width = (3 if planar else 6) * op.n
                for field in obj.outputs:
                    if field in CURRENTS:
                        center = loop_center(obj, points[0], field)
                        row = current_row(op, center, field, lengths, locator=locator)
                        yield row.indices // width, row.data**2
                if all(field in CURRENTS for field in obj.outputs):
                    continue
        if planar:
            rows, cells, weights = receiver_weights(op, points)
            strength = np.sum(weights**2, axis=1)
            if len(points) == 1:
                yield cells, strength
            else:
                # Keep each array sample separate, including shared traces.
                order = np.argsort(rows, kind="stable")
                for ids in np.split(order, np.cumsum(np.bincount(rows))[:-1]):
                    yield cells[ids], strength[ids]
        else:
            for _, cells, weights in locator.receiver_weights(points, None):
                yield np.asarray(cells).ravel(), np.sum(np.atleast_2d(weights) ** 2, axis=1)


def _ports(op, objects, scattering):
    from gprMax.user_objects import cmds_multiuse as multi
    from gprMax.user_objects.cmds_output import NetworkPort
    from .native_ports import _terminal_rows
    from .voltage2d import terminal_rows

    planar = hasattr(op, "perimeter")
    references = {
        obj.terminal_id: obj.reference_impedance for obj in objects if isinstance(obj, NetworkPort)
    }
    for obj in objects:
        if isinstance(obj, multi.EigenmodePort):
            if planar:
                from .traces2d import LineTrace, port_line

                line = LineTrace(
                    op,
                    *port_line(obj, op.mode),
                    guide=op.virtual_guides.get(int(obj.kwargs["port"])),
                )
                yield line.cells.ravel(), np.tile(line.weights.sum(axis=1), 2)
            else:
                from .vector_port import _PortGeometry

                k, f, _ = _PortGeometry(op, obj.kwargs).reference
                area = op.faces[k, f, 3] / np.abs(np.linalg.det(op.inverse[k]))
                yield k, area
            continue
        if isinstance(obj, multi.MagneticFrillSource) and not planar:
            from .frill import aperture

            rows = aperture(op, obj).rows
        elif isinstance(obj, (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)):
            rows = terminal_rows(op, obj) if planar else _terminal_rows(op, obj)
        else:
            continue
        _, _, voltage, _, _ = rows
        # Squared local sensitivity of V, or the voltage term in the
        # power waves (V +/- Z I)/(2 sqrt(Z)) at the reference plane.
        weight = 1.0
        if scattering:
            if isinstance(obj, multi.NetworkTerminal):
                # The reference impedance lives on the output object. A
                # network terminal itself only points to its constitutive law.
                impedance = references.get(obj.ID, 50.0)
                if not np.isfinite(impedance) or impedance <= 0:
                    raise ValueError("NetworkPort reference_impedance must be finite and positive")
            else:
                impedance = (
                    getattr(obj, "reference_impedance", None)
                    or getattr(obj, "zcoax", None)
                    or getattr(obj, "resistance", None)
                    or 50.0
                )
            weight = 1 / (4 * float(impedance))
        yield voltage.indices // ((3 if planar else 6) * op.n), weight * voltage.data**2


def _transport(op, radius):
    """Finite-volume screened diffusion with dielectric transmission and loss."""
    planar = hasattr(op, "perimeter")
    centers = _centers(op)
    if planar:
        neighbor = op.plus
        volume = op.mass.sum(axis=(1, 2))
        edge = np.linalg.norm(np.roll(op.xyz, -1, axis=1) - np.roll(op.xyz, 1, axis=1), axis=2)
    else:
        neighbor = op.plus[:, :, 0] // op.n
        det = np.abs(np.linalg.det(op.inverse))
        volume = op.ref.mass.sum() / det
        if op.curved is not None:
            volume[op.curved.ids] = op.curved.mass.sum(axis=(1, 2))
        edge = op.faces[:, :, 3] / (2 * det[:, None])
    # Topology already cuts the graph at walls, including internal PEC.
    i, f = np.nonzero(neighbor > np.arange(op.k)[:, None])
    j = neighbor[i, f]
    distance = np.linalg.norm(centers[i] - centers[j], axis=1)
    z = op.medium[:, 4]
    transmission = 4 * z[i] * z[j] / (z[i] + z[j]) ** 2
    conductance = radius**2 * edge[i, f] * transmission / np.maximum(distance, 1e-12 * radius)
    speed = np.sqrt(op.medium[:, 0] * op.medium[:, 1])
    loss = op.medium[:, 2:4].sum(axis=1) * radius / speed
    links = sparse.csr_matrix((conductance, (i, j)), shape=(op.k, op.k))
    links = links + links.T
    return sparse.diags(volume * (1 + loss) + np.asarray(links.sum(axis=1)).ravel()) - links


def influence(op, objects, policy):
    """Lift squared observation rows and return a dimensionless cell weight."""
    seed = np.zeros(op.k)
    if policy.goal in ("receivers", "all"):
        for ids, weights in _receivers(op, objects):
            np.add.at(seed, ids, weights)
    if policy.goal in ("ports", "s_parameters", "all"):
        ports = np.zeros(op.k)
        for ids, weights in _ports(op, objects, policy.goal == "s_parameters"):
            np.add.at(ports, ids, weights)
        if ports.any():
            # Give both families equal weight when their units differ.
            seed += ports * ((seed.sum() or 1.0) / ports.sum())
    if not np.isfinite(seed).all() or not seed.any():
        raise ValueError(
            f"DGTD hp goal {policy.goal!r} requires matching observations on the DGTD mesh"
        )
    seed /= seed.sum()
    radius = policy.goal_radius
    if radius is None:
        from .bulk import _element_lengths

        radius = 2 * float(np.median(_element_lengths(op)[: op.physical_count]))
    system = _transport(op, radius)
    # Solve A^T z = q. Reciprocal transmission makes A symmetric.
    dual, info = cg(system, seed, rtol=1e-8, atol=0, M=sparse.diags(1 / system.diagonal()))
    if info or not np.isfinite(dual).all() or dual.max() <= 0:
        raise ValueError("DGTD hp goal transport solve failed to converge")
    return 1 + policy.goal_strength * np.maximum(dual, 0) / dual.max(), seed, radius
