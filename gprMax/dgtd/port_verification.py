"""Independent mesh and window checks for line and triangular port eigenmodes.

Verification solves are diagnostic. The original FEM fields and numbering are
retained for the actual launch and measurement. All comparisons use the same
piecewise physical mass matrix on both sides, including curved elements.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c
from scipy.optimize import linear_sum_assignment

from gprMax.eigenmode_tracking import _persistent_groups, field_products, matched_beta_drift

from .line_modes import LineApertureFEM
from .modal_refinement import tracking_vectors
from .port_projection import _TRACES
from .vector_modes import ApertureFEM


def padded_windows(lower, upper):
    """Expand the full width of a finite aperture by 25 and 50 percent."""
    for percentage in (25, 50):
        delta = (upper - lower) * (percentage / 200)
        yield f"padding_{percentage}", lower - delta, upper + delta


def _features(frame, lift, rows, mass):
    def weighted(field):
        if lift is not None:
            field = np.einsum("snq,mfqd->mfsnd", lift, field)
            field = field.reshape(len(field), -1, lift.shape[1], field.shape[-1])
        if rows is not None:
            field = field[:, rows]
        return mass @ field

    e, h = frame.physical_fields()
    # beta labels the native roots. Undo any physical channel rotation
    # before normalising individual columns or comparing propagation.
    if getattr(frame, "groups", ()) and getattr(frame, "transform", None) is not None:
        inverse = np.linalg.inv(frame.transform)
        e, h = (np.einsum("i...,ij->j...", field, inverse) for field in (e, h))
    return tracking_vectors(weighted(e), weighted(h))


def _compare_block(a, b, original, trial, k0):
    """Compare both the physical subspace and its propagation operator."""
    if np.linalg.matrix_rank(a) < len(original) or np.linalg.matrix_rank(b) < len(original):
        return 0.0, np.inf
    qa, ra = np.linalg.qr(a)
    qb, rb = np.linalg.qr(b)
    u, singular, vh = np.linalg.svd(qa.conj().T @ qb)
    align = u @ vh
    base_operator = (ra * original) @ np.linalg.inv(ra)
    test_operator = (rb * trial) @ np.linalg.inv(rb)
    delta = base_operator - align @ test_operator @ align.conj().T
    operator_drift = np.linalg.norm(delta, ord=2) / max(k0, max(abs(original)))
    return singular.min() ** 2, max(matched_beta_drift(original, trial, k0), operator_drift)


def _edge_fraction(frame, mass, edge):
    """Largest E or H L2 fraction in elements touching an artificial rim."""
    fractions = []
    for family in (frame.electric, frame.magnetic):
        fields = family[..., None] if family.ndim == 3 else family
        local = np.einsum("mfqd,mfqd->mf", fields.conj(), mass @ fields).real
        fractions.append(local[:, edge].sum(axis=1) / local.sum(axis=1))
    return np.maximum(*fractions)


@dataclass
class VerificationMesh:
    """Map either a restricted reference field or a cropped trial field to common nodes."""

    name: str
    fem: object
    lift: np.ndarray | None = None
    crop: np.ndarray | None = None
    edge: np.ndarray | None = None

    def compare(self, base, config, mode_solver="cpu"):
        """Measure beta drift and squared field overlap for each original mode."""
        trial = self.fem.solve(
            base.frequency, len(base.beta), config.residual_tolerance, mode_solver=mode_solver
        )
        mass = self.fem.mass if self.crop is None else self.fem.mass[self.crop]
        root = np.linalg.cholesky(mass).swapaxes(-1, -2)
        a = _features(base, self.lift, None, root)
        b = _features(trial, None, self.crop, root)
        scores = abs(field_products(a, b, mode_solver)) ** 2
        idx, matched = linear_sum_assignment(-scores)
        other = np.zeros(a.shape[1], dtype=int)
        other[idx] = matched
        available = np.zeros(len(other), dtype=bool)
        available[idx] = True
        overlap = np.zeros(len(other))
        overlap[idx] = scores[idx, matched]
        beta = trial.beta[other]
        k0 = 2 * np.pi * base.frequency / c
        drift = abs(base.beta - beta) / np.maximum(abs(base.beta), k0)
        drift[~available] = np.inf
        # A repeated root can rotate freely under refinement. Compare its whole
        # span, using the smallest squared cosine of the principal angles.
        groups = getattr(base, "groups", ())
        if groups:
            clusters = _persistent_groups(trial.beta / k0, config.cluster_gap)
        for group in groups:
            ids = np.asarray(group)
            members = other[ids]
            if not available[ids].all():
                available[ids] = False
                continue
            overlap[ids], drift[ids] = _compare_block(
                a[:, ids], b[:, members], base.beta[ids], beta[ids], k0
            )
            available[ids] = any(set(block) == set(members) for block in clusters)
        edge = np.zeros_like(drift)
        if self.edge is not None:
            edge = _edge_fraction(trial, self.fem.mass, self.edge)[other]
        return {
            "beta_drift": drift,
            "overlap": np.clip(overlap, 0, 1),
            "edge_fraction": edge,
            "residual": trial.residual[other],
            "passed": (
                available
                & (drift <= config.beta_drift_tolerance)
                & (overlap >= config.verification_overlap)
                & (edge <= config.edge_fraction_max)
                & (trial.residual[other] <= config.residual_tolerance)
            ),
        }


def refine_line(fem, mode):
    """Bisect each mapped edge and inherit its constitutive tensors."""
    children = np.array([[[1, 0], [0.5, 0.5]], [[0.5, 0.5], [0, 1]]])
    evaluation = fem.geometry.basis(fem.geometry.nodes @ children)
    edges = np.einsum("snq,fq->fsn", evaluation, fem.edges).reshape(-1, fem.geometry.count)

    def tensors(frequency):
        pair = fem.materials(frequency) if callable(fem.materials) else fem.materials
        return tuple(
            np.repeat(v, 2, axis=0) if np.ndim(v) and len(v) == len(fem.edges) else v for v in pair
        )

    fine = LineApertureFEM(edges, tensors, mode, fem.order, walls=fem.walls, symmetry=None)
    return VerificationMesh("mesh", fine, lift=fem.ref.basis(fem.ref.nodes @ children))


def refine_triangles(fem, points, wall_laws, geometry):
    """Split each parent into four triangles, preserving mapped edges and impedances."""
    triangles = fem.tri
    edges, owners, edge_id = np.unique(
        np.sort(triangles[:, fem.pairs].reshape(-1, 2), axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    mids = np.eye(3)[fem.pairs].mean(axis=1)
    # Vertices 3,4,5 are the midpoints of local edges 01,12,20.
    split = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
    children = np.vstack((np.eye(3), mids))[split]
    vertices = np.column_stack((triangles, len(points) + edge_id.reshape(-1, 3)))
    refined = vertices[:, split].reshape(-1, 3)
    child_geometry = None
    if geometry is None:
        new = points[edges].mean(axis=1)
    else:
        ref = _TRACES[geometry.shape[1]]
        new = (ref.basis(mids) @ geometry).reshape(-1, 2)[owners]
        evaluation = ref.basis(ref.nodes @ children)
        child_geometry = np.einsum("snq,fqd->fsnd", evaluation, geometry).reshape(-1, ref.count, 2)
    laws = {}
    for midpoint, (a, b) in enumerate(edges, len(points)):
        law = wall_laws.get((a, b))
        if law is not None:
            laws[a, midpoint] = laws[b, midpoint] = law

    def tensors(frequency):
        return tuple(np.repeat(v, 4, axis=0) for v in fem.frequency_tensors(frequency))

    fine = ApertureFEM(
        np.vstack((points, new)),
        refined,
        np.repeat(fem.medium, 4, axis=0),
        fem.bary,
        order=fem.order,
        symmetry=None,
        wall_impedances=laws,
        frequency_tensors=tensors if fem.frequency_tensors is not None else None,
        geometry=child_geometry,
    )
    lift = fem.trace.basis(fem.bary @ children) @ fem.to_nodes
    return VerificationMesh("mesh", fine, lift=lift)


def verify_frame(checks, frame, config, selection, mode_solver="cpu", edge=None):
    """Return diagnostics for requested channels only, preserving their order."""
    result = {}
    valid = np.ones(len(selection), dtype=bool)
    if edge is not None:
        mass, rim = edge
        fraction = _edge_fraction(frame, mass, rim)[selection]
        result["edge_fraction"] = fraction
        valid &= fraction <= config.edge_fraction_max
    for check in checks:
        comparison = check.compare(frame, config, mode_solver)
        for key, values in comparison.items():
            result[f"{check.name}_{key}"] = values[selection]
        valid &= comparison["passed"][selection]
    result["passed"] = valid
    return result


def write_verification(group, port):
    """Checks are frequency-major, then requested mode, in the result's frequency order."""
    group.attrs.update(Verification=port.verification, OpenAperture=port.open_aperture)
    if port.checks:
        result = group.create_group("verification")
        for key in port.checks[0]:
            result[key] = np.asarray([entry[key] for entry in port.checks])
