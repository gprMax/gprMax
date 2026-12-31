"""One bounded, geometry-only sizing trial around native DGTD line and volume terminals."""

import logging
from copy import copy

import numpy as np

from gprMax.user_objects import cmds_multiuse as multi

from .geometry import mass_matrices
from .terminal import terminal_metadata, terminal_rows

logger = logging.getLogger(__name__)

_TERMINALS = (multi.VoltageSource, multi.TransmissionLine, multi.NetworkTerminal)
_BUDGET = 2.0


def _side_layer(op, cells, axis):
    """Measure outward reach from each side face, excluding caps and walls."""
    other = op.plus[cells, :, 0] // op.n
    i, f = np.where((other >= 0) & ~np.isin(other, cells))
    normal = op.faces[cells[i], f, :3].copy()
    normal[:, axis] = 0
    length = np.linalg.norm(normal, axis=1)
    side = length > 1e-10
    i, f = i[side], f[side]
    normal = normal[side] / length[side, None]
    # A long edge along the axis or tangent to the rim needs no radial refinement.
    corners = op.xyz[cells[i]]
    center = (corners.sum(axis=1) - corners[np.arange(len(f)), f]) / 3
    offset = op.xyz[other[i, f]] - center[:, None]
    reach = np.einsum("knd,kd->kn", offset, normal).max(axis=1)
    return center, reach


def _measure(plan, feeds, limit):
    """Estimate the first exterior layer relative to the equal-area circle."""
    op = plan.op
    areas, ratios, targets = [], [], []
    for obj in feeds:
        cells, length = terminal_rows(op, obj)[:2]
        # Resolve the projected current on its numerical support.
        if obj.gap is None:
            area = np.pi * terminal_metadata(op, obj)["FeedSupportRadius"]**2
        else:
            area = mass_matrices(op, cells).sum() / length
        radius = np.sqrt(area / np.pi)
        centers, reach = _side_layer(op, cells, "xyz".index(obj.polarisation.lower()))
        span = reach.max(initial=0.0)
        areas.append(area)
        ratios.append(span / radius)
        if span > radius * limit:
            # Request one moderate reduction even if a tiny contact misses by orders of magnitude.
            size = max(0.6 * span, op.spec.mesh_sizing.min_size or 0)
            if size >= (op.spec.mesh_sizing.max_size or np.inf):
                continue  # The existing global size constraint is already tighter.
            marks = centers[reach > max(radius * limit, size)]
            if len(marks):
                targets.append(np.column_stack((marks, np.full(len(marks), size))))
    return np.asarray(areas), np.asarray(ratios), targets


def _work(plan, children):
    """Price the fine source clocks before the solver binds the actual drives."""
    from .plane_wave import PLANE_WAVES, interface_faces
    from .point_sources import point_elements
    from .refinement import cost

    trial = copy(plan)
    trial.strides = plan.strides.copy()
    for obj in children:
        if isinstance(obj, _TERMINALS):
            trial.strides[terminal_rows(plan.op, obj)[0]] = 1
        elif isinstance(obj, multi.MagneticFrillSource):
            from .frill import aperture

            trial.strides[aperture(plan.op, obj).rows[0]] = 1
        elif isinstance(obj, PLANE_WAVES):
            trial.strides[interface_faces(plan.op, obj)[0]] = 1
    points = [o.point for o in children if isinstance(o, (multi.HertzianDipole, multi.MagneticDipole))]
    if points:
        trial.strides[point_elements(plan.op, points)] = 1
    return cost(trial)


def refine_feeds(base, children, prepare):
    """Keep the original CAD and order. Only a better, affordable mesh can replace it."""
    op = base.op
    spec = op.spec
    if (
        spec.time_integrator != "lts-ab3"
        or spec.lts_levels == 1
        or spec.hp_refinement is not None
        or not spec.solid_cad
        or "step" in spec.solid_cad
        or spec.mesh_sizing is None
        or any(isinstance(obj, multi.EigenmodePort) for obj in children)
    ):
        return base
    feeds = [
        obj
        for obj in children
        if isinstance(obj, _TERMINALS)
        and (obj.gap is None or obj.gap in spec.materials)
    ]
    if not feeds:
        return base

    # Relative minimax error of a degree-p fit to 1/r on a radial ray.
    # This 1% criterion is a sizing heuristic, not a bound on port error.
    limit = 2 / (np.cosh(np.arccosh(100) / (spec.order + 1)) - 1)
    areas, spans, targets = _measure(base, feeds, limit)
    report = dict(
        accepted=False, limit=limit, base_span_ratio=spans.max(),
        base_dt=base.dt, base_tetrahedra=op.k, max_work_ratio=_BUDGET,
    )
    selected = base
    if spans.max() <= limit:
        report["reason"] = "resolved"
    elif not targets or spec.mesh_sizing.growth_rate < 1.2:
        # Near-uniform growth would propagate a small contact size across the domain.
        report["reason"] = "mesh size or growth limit"
    else:
        try:
            candidate = prepare(np.vstack(targets))
            new_areas, new_spans, _ = _measure(candidate, feeds, limit)
            work = _work(candidate, children) / _work(base, children)
            report.update(
                candidate_span_ratio=new_spans.max(), work_ratio=work,
                candidate_dt=candidate.dt, candidate_tetrahedra=candidate.op.k,
            )
            if max(work, base.dt / candidate.dt, candidate.op.k / op.k) > _BUDGET:
                report["reason"] = "work budget exceeded"
            elif not np.allclose(areas, new_areas, rtol=1e-3, atol=0):
                report["reason"] = "feed area changed"
            elif new_spans.max() > 0.95 * spans.max() or np.any(new_spans > np.maximum(limit, spans)):
                report["reason"] = "insufficient improvement"
            else:
                report.update(accepted=True, reason="accepted")
                selected = candidate
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            report["reason"] = f"candidate unavailable: {exc}"
    selected.mesh["feed_refinement"] = report
    logger.info("DGTD feed sizing: %s", report["reason"])
    return selected
