"""Continue native roots and choose power-normalized DG port channels."""

import numpy as np
from scipy.constants import c
from scipy.optimize import linear_sum_assignment

from gprMax.eigenmode_tracking import (
    _canonical_subspace_transform,
    _orthonormal,
    _persistent_groups,
    _span_members,
    normalize_groups,
    normalize_polarizations,
)

from .modal_refinement import assign_profiles, tracking_vectors
from .port_characters import channel_characters


def _weighted(fem, electric):
    # Cholesky embeds the exact triangle L2 product into Euclidean coordinates.
    if fem.geometry is None:
        weighted = np.linalg.cholesky(fem.trace_mass).T @ electric
        weighted *= np.sqrt(2 * fem.area)[:, None, None]
    else:
        weighted = np.linalg.cholesky(fem.mass).swapaxes(-1, -2) @ electric
    return weighted


def _features(fem, electric):
    x = _weighted(fem, electric).reshape(len(electric), -1).T
    return x / np.linalg.norm(x, axis=0)


def _tracking_vectors(fem, frame):
    e, h = frame.physical_fields()
    return tracking_vectors(_weighted(fem, e), _weighted(fem, h))


def _assign(previous, old, new, margin, threshold, config=None, current=None):
    """Reserve persistent spans before assigning individual columns."""
    score = abs(old.conj().T @ new) ** 2
    perm = np.full(len(score), -1, int)
    remaining = set(range(len(score)))
    spans = {}
    for group in previous.groups:
        match = _span_members(old[:, group], new, sorted(remaining), margin)
        if match is None:
            continue
        members, overlap = match
        if overlap < threshold:
            continue
        spans[group] = overlap
        rows, cols = linear_sum_assignment(-score[np.ix_(group, members)])
        perm[np.asarray(group)[rows]] = np.asarray(members)[cols]
        remaining.difference_update(members)
    ids = np.flatnonzero(perm < 0)
    available = np.array(sorted(remaining), dtype=int)
    if len(ids):
        cols, overlap = assign_profiles(
            score[np.ix_(ids, available)], config, previous, current, ids, available
        )
        perm[ids] = available[cols]
        score[ids, perm[ids]] = overlap
    return perm, score[np.arange(len(perm)), perm], spans


def _flux(fem, e, h):
    """Complex power matrix with columns indexing electric field amplitudes."""
    me = fem.mass @ e
    return (
        np.einsum("ifq,jfq->ij", h[..., 1].conj(), me[..., 0])
        - np.einsum("ifq,jfq->ij", h[..., 0].conj(), me[..., 1])
    ) / 2


def _canonical(fem, electric):
    """Fix the phase and any unresolved axes using physical field moments."""
    xy = fem.port_xy
    length = np.ptp(xy.reshape(-1, 2), axis=0)
    xy = (xy - xy.min(axis=(0, 1))) / length
    shapes = fem.mass @ electric
    moments = []
    for degree in range(5):
        for i in range(degree + 1):
            profile = np.cos(i * np.pi * xy[..., 0]) * np.cos((degree - i) * np.pi * xy[..., 1])
            moments.extend(np.einsum("fq,mfqd->dm", profile, shapes.conj()))
    moments = np.asarray(moments).T
    columns = []
    scale = np.linalg.norm(moments)
    for _ in range(len(electric)):
        norms = np.linalg.norm(moments, axis=0)
        if norms.max() <= 1e-8 * scale:
            return _canonical_subspace_transform(_features(fem, electric))
        pivot = np.flatnonzero(norms > 0.05 * norms.max())[0]
        column = moments[:, pivot] / norms[pivot]
        columns.append(column)
        moments -= column[:, None] * (column.conj() @ moments)
    return np.column_stack(columns)


def _angular_moments(fem, frame, ids, m):
    """Use cos(m theta) and sin(m theta) moments when the mean E vanishes."""
    bary, points, wt = fem.symmetry.samples(fem, fem.trace.order + m)
    z = (points[..., 0] + 1j * points[..., 1]) ** m
    tests = np.stack((z.real, z.imag)) * wt
    shape = fem.trace.basis(bary) @ fem.to_nodes
    for field in (frame.longitudinal_h, frame.longitudinal_e):
        values = (shape @ field[ids])[..., 0]
        moments = np.einsum("afq,mfq->am", tests, values)
        if np.linalg.norm(moments) > 1e-5 * np.linalg.norm(tests) * np.linalg.norm(values):
            return moments
    return None


def _align(fem, frame, ids, harmonic, target, previous, power, repeated):
    """A channel is a linear combination, never a replacement eigenvalue."""
    vals, vecs = np.linalg.eigh((power + power.conj().T) / 2)
    e = frame.electric[ids]
    diagonal = np.diag(power)
    transporting = np.all(diagonal.real > 1e-7 * abs(diagonal))
    if transporting and vals[0] > max(0.0, vals[-1] * 1e-10):
        unit = (vecs / np.sqrt(vals)) @ vecs.conj().T
    elif repeated:
        # Coefficient-only fields, e.g. a repeated evanescent mode.
        gram = np.einsum("ifqd,jfqd->ij", e.conj(), fem.mass @ e)
        vals, vecs = np.linalg.eigh(gram)
        if vals[0] <= vals[-1] * 1e-10:
            raise ValueError("Singular aperture eigenspace")
        unit = (vecs / np.sqrt(vals)) @ vecs.conj().T
    else:
        return None
    if harmonic == 1:
        moments = np.einsum("mfqd->dm", fem.mass @ e)
        left, s, right = np.linalg.svd(moments @ unit)
        fields = np.einsum("ifqd,ij->jfqd", e, unit)
        scale = np.sqrt(np.vdot(fields, fem.mass @ fields).real * fem.mass.sum())
        if s[-1] > max(1e-4 * s[0], 1e-3 * scale):
            if target is not None:
                # The closest unitary orientation preserves the power metric
                # even when a faceted mesh perturbs the transverse moments.
                return unit @ right.conj().T @ left.conj().T @ target
            if previous is None:
                return unit @ right.conj().T @ left.conj().T
        elif target is not None:
            labels = [j + 1 for j in ids]
            raise ValueError(f"Transverse electric moments cannot orient FEM mode pair {labels}")
    if harmonic and previous is None:
        moments = _angular_moments(fem, frame, ids, harmonic)
        if moments is not None:
            left, s, right = np.linalg.svd(moments @ unit)
            if s[-1] > s[0] * 1e-4:
                return unit @ right.conj().T @ left.conj().T
    oriented = np.einsum("ifqd,ij->jfqd", e, unit)
    if previous is None:
        return unit @ _canonical(fem, oriented)
    cross = np.einsum("ifqd,jfqd->ij", oriented.conj(), fem.mass @ previous.electric[ids])
    left, _, right = np.linalg.svd(cross)
    return unit @ left @ right


def _diagnostics(frame, coefficients):
    """Best scalar pencil residual and normalized weak divergence of a channel."""
    lhs, rhs, (ga, gb, sa, sb) = frame.actions
    a, b = lhs @ coefficients, rhs @ coefficients
    tiny = np.finfo(float).tiny
    root = np.sum(b.conj() * a, axis=0) / np.maximum(tiny, np.sum(abs(b) ** 2, axis=0))
    b *= root
    residual = np.linalg.norm(a - b, axis=0) / np.maximum(
        tiny, np.linalg.norm(a, axis=0) + np.linalg.norm(b, axis=0)
    )
    scale = sa @ abs(coefficients) + abs(root) * (sb @ abs(coefficients))
    divergence = np.linalg.norm(ga @ coefficients - (gb @ coefficients) * root, axis=0) / np.maximum(
        tiny, scale
    )
    return residual, divergence


def _candidate_groups(fem, frame, gap, spans):
    """Check rotation characters on each candidate, including nested exact pairs."""
    # The trial window is in effective index. It never authorizes mixing on
    # its own. A resolved doublet needs both symmetry and field evidence.
    neff = frame.beta * c / (2 * np.pi * frame.frequency)
    groups = {}
    frame.gap = np.zeros(len(neff))

    def consider(ids, repeated):
        m = None
        if len(ids) == 2:
            m = fem.symmetry.harmonic(
                fem, frame.electric[ids], frame.aperture_group, repeated=repeated
            )
        if repeated or m is not None:
            groups[tuple(i + 1 for i in ids)] = (m, repeated)

    for block in _persistent_groups(neff, gap):
        if len(block) < 2:
            continue
        ids = list(block)
        values = neff[ids]
        spread = np.max(abs(values[:, None] - values)) / max(1.0, max(abs(values)))
        frame.gap[ids] = spread
        repeated = spread <= 1e-12
        if repeated or len(ids) == 2:
            consider(ids, repeated)
        else:
            # A broad search window may also contain a distinct neighbouring
            # root. Keep exact subspaces inside it for character decomposition.
            for subset in _persistent_groups(values, 1e-12):
                if len(subset) > 1:
                    consider([ids[i] for i in subset], repeated=True)
    # Near cutoff a small change of frequency can move a verified pair
    # just beyond its discovery window. Continue only a strongly overlapping
    # pair that still transforms as a two-dimensional harmonic.
    occupied = {j - 1 for group in groups for j in group}
    for block in spans:
        if len(block) != 2 or occupied.intersection(block):
            continue
        ids = list(block)
        a, b = neff[ids]
        spread = abs(a - b) / max(1.0, abs(a), abs(b))
        if gap < spread <= min(10 * gap, 1e-3):
            frame.gap[ids] = spread
            consider(ids, repeated=False)
    return groups


def _polarization_targets(value, groups, declared, requested, normal_axis, group_name):
    """Restrict explicit and automatic direction requests to vector doublets."""
    if value is None:
        return {}
    eligible = [
        pair for pair, (m, _) in groups.items() if m == 1 and set(pair).intersection(requested)
    ]
    if not eligible or any(tuple(sorted(pair)) not in eligible for pair in declared):
        raise ValueError(
            "DGTD mode_polarizations requires a verified Cnv E1 doublet or a repeated "
            f"Cn pair with m = ±1 (n >= 3). Check the requested modes and aperture group {group_name}."
        )
    directions = normalize_polarizations(value, declared or eligible, normal_axis)
    axes = [(normal_axis + 1) % 3, (normal_axis + 2) % 3]
    return {
        pair: np.array([directions[j] for j in pair]).T[axes]
        for pair in eligible
        if pair[0] in directions
    }


def track_modes(
    fem,
    frame,
    previous,
    gap,
    min_overlap,
    *,
    degenerate=None,
    mode_polarizations=None,
    normal_axis=2,
    requested_modes=None,
    residual_tolerance=1e-7,
    subspace_margin=0.02,
    tracking_overlap=0.8,
    config=None,
):
    """Select physical channels while retaining every native propagation constant."""
    count = len(frame.beta)
    requested = tuple(range(1, count + 1)) if requested_modes is None else requested_modes
    declared = normalize_groups(degenerate, requested)
    if gap is None:
        gap = 1e-3 if fem.order == 1 else 1e-5
    perm = np.arange(count)
    spans = {}
    frame.individual_overlap = np.ones(count)
    if previous is not None:
        old = _tracking_vectors(fem, previous)
        new = _tracking_vectors(fem, frame)
        perm, frame.individual_overlap, spans = _assign(
            previous, old, new, subspace_margin, tracking_overlap, config, frame
        )
        # Use the joint E/H product for matching and continuation within each regime.
        correlations = np.einsum("ij,ij->j", new[:, perm].conj(), old)
        frame.beta = frame.beta[perm]
        frame.residual = frame.residual[perm]
        for field in frame.fields():
            field[:] = field[perm]
    native_flux = np.diag(_flux(fem, frame.electric, frame.magnetic))
    norms = np.sqrt(np.where(native_flux.real > 1e-7 * abs(native_flux), native_flux.real, abs(native_flux)))
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Singular aperture mode near cutoff")
    for field in frame.fields():
        field /= norms[:, None, None, None]
    groups = _candidate_groups(fem, frame, gap, spans)
    if any(tuple(sorted(g)) not in groups for g in declared):
        raise ValueError("Declared FEM modes are spectrally resolved without a verified symmetry pair")
    targets = _polarization_targets(
        mode_polarizations, groups, declared, requested, normal_axis, frame.aperture_group.name
    )
    flux = _flux(fem, frame.electric, frame.magnetic)
    transform = np.eye(count, dtype=complex)
    frame.is_eigenmode = np.ones(count, dtype=bool)
    frame.angular_index = np.full(count, -1)
    frame.mirror_parity = np.zeros(count, dtype=np.int8)
    accepted = []
    for labels, (m, repeated) in groups.items():
        ids = [j - 1 for j in labels]
        target = targets.get(labels)
        change = _align(fem, frame, ids, m, target, previous, flux[np.ix_(ids, ids)], repeated)
        if change is None:
            if target is not None:
                raise ValueError("Requested polarization has a singular or indefinite real power overlap")
            continue
        change, angular, parity = channel_characters(
            fem, frame, ids, change,
            orient=repeated and target is None,
            polarization=target,
            continuing=previous is not None,
            tolerance=residual_tolerance,
        )
        if repeated:
            # A nominally identical root must still solve both discrete equations.
            cols = np.eye(count)[:, perm[ids]] @ (change / norms[ids, None])
            res, div = _diagnostics(frame, cols)
            if np.any(res > residual_tolerance) or np.any(div > residual_tolerance):
                if target is not None:
                    raise ValueError("Rotated aperture modes failed the residual or divergence check")
                continue
        frame.angular_index[ids], frame.mirror_parity[ids] = angular, parity
        transform[np.ix_(ids, ids)] = change
        frame.is_eigenmode[ids] = repeated
        accepted.append(tuple(ids))
    members = {j for group in accepted for j in group}
    for j in range(count):
        if j in members:
            continue
        _, angular, parity = channel_characters(
            fem, frame, [j], np.eye(1), orient=False,
            continuing=False, tolerance=residual_tolerance,
        )
        frame.angular_index[j], frame.mirror_parity[j] = angular[0], parity[0]
        if previous is None:
            transform[j, j] = _canonical(fem, frame.electric[j : j + 1])[0, 0]
        else:
            corr = correlations[j]
            transporting = native_flux[j].real > 1e-7 * abs(native_flux[j])
            if previous.propagating[j] != transporting:
                # At cutoff the modal impedance switches between reactive and
                # real. Including H here rotates the voltage reference only on
                # ports with an evanescent guard below the measurement band.
                electric = np.vdot(frame.electric[j], fem.mass @ previous.electric[j])
                if electric:
                    corr = electric
            if corr:
                transform[j, j] = corr / abs(corr)
    frame.groups = tuple(accepted)
    for field in frame.fields():
        field[:] = np.einsum("ifqd,ij->jfqd", field, transform)
    frame.transform = transform
    cols = np.eye(count)[:, perm] @ (transform / norms[:, None])
    frame.channel_residual, frame.divergence = _diagnostics(frame, cols)
    if frame.electric_dofs is not None:
        frame.electric_dofs = frame.electric_dofs @ cols
    diagonal = np.diag(_flux(fem, frame.electric, frame.magnetic))
    frame.propagating = diagonal.real > 1e-7 * abs(diagonal)
    if previous is not None:
        new = _tracking_vectors(fem, frame) if accepted else None
        frame.overlap = frame.individual_overlap.copy()
        for ids in accepted:
            before = _orthonormal(old[:, ids])
            after = _orthonormal(new[:, ids])
            score = np.linalg.svd(before.conj().T @ after, compute_uv=False)[-1] ** 2
            frame.overlap[list(ids)] = min(1.0, score)
        if np.any(frame.overlap < min_overlap):
            raise ValueError("Port mode overlap is too small; add intermediate frequency anchors")
    return frame
