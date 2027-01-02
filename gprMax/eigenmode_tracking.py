"""Degenerate modal groups and optional automatic mode tracking.

The conventional assignment and confinement algorithms are adapted from
``fdfd_mode_tracking`` revision 8c617a2.
gprMax-specific field conventions, injection eligibility, and persistence are
implemented here under gprMax's GPL license.
"""

import logging
import numbers
import warnings
from copy import copy, deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment

from gprMax.fdfd_eigenmode_solver.residuals import eigenpair_residuals

_CONDITION_LIMIT = 1e8
_POLARIZATION_CONDITION_LIMIT = 10.0
_DEGENERACY_TOLERANCE = 1e-8
_SUBSPACE_PIVOT_TOLERANCE = 1e-12
logger = logging.getLogger(__name__)


def _solver_mode_fields(solver, mode):
    """Return solver-local physical E/H components for one candidate."""
    if hasattr(solver, "Eu"):
        electric = (solver.Eu[..., mode], solver.Ev[..., mode], solver.Ew[..., mode])
        magnetic = (solver.Hu[..., mode], solver.Hv[..., mode], solver.Hw[..., mode])
    else:
        electric = (solver.Et[:, mode], solver.Ea[:, mode], solver.Ew[:, mode])
        magnetic = (solver.Ht[:, mode], solver.Ha[:, mode], solver.Hw[:, mode])
    return electric, magnetic


def _tracking_vectors(solver, impedance):
    """Return common E/H-normalized candidate columns."""
    columns = []
    for mode in range(solver.num_modes):
        electric, magnetic = _solver_mode_fields(solver, mode)
        column = np.concatenate(
            [*(np.ravel(value) for value in electric), *(impedance * np.ravel(value) for value in magnetic)]
        ).astype(np.complex128, copy=False)
        norm = np.linalg.norm(column)
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            column = np.full(column.shape, np.nan + 0j)
        else:
            column = column / norm
        columns.append(column)
    return np.column_stack(columns)


def solver_mode_residual(solver, mode):
    """Relative residual of the discrete eigenproblem used for field reconstruction."""
    if hasattr(solver, "mode_tracking_operator"):
        operator = solver.mode_tracking_operator
        vector = solver.eigenvectors[solver.free_euv_mask, mode]
    elif hasattr(solver, "operator") and hasattr(solver, "free_scalar_mask"):
        free = solver.free_scalar_mask
        operator = solver.operator[free, :][:, free]
        field = solver.Ea if solver.polarization == "TM" else solver.Ha
        vector = field[free, mode]
    else:
        return np.inf
    eigenpair = float(eigenpair_residuals(operator, vector, solver.eigenvalues[mode]))
    field_values = getattr(solver, "field_residuals", None)
    if field_values is None:
        return eigenpair
    field = float(field_values[mode])
    return max(eigenpair, field) if np.isfinite(field) else np.inf


def _clusters(values, gap):
    """Connected components of the relative eigenvalue-gap graph."""
    remaining = set(range(len(values)))
    groups = []
    while remaining:
        group = {min(remaining)}
        while True:
            extra = {
                j
                for j in remaining - group
                if any(
                    abs(values[j] - values[i])
                    <= gap * max(1.0, abs(values[j]), abs(values[i]))
                    for i in group
                )
            }
            if not extra:
                break
            group.update(extra)
        remaining -= group
        groups.append(tuple(sorted(group)))
    return tuple(groups)


def _persistent_groups(values, gap):
    """Partition modes whose whole-group spread stays small in every record.

    Complete-link admission avoids joining two resolved branches through a chain
    of small pairwise gaps. The records may be solved anchors or a prediction.
    Singleton groups are retained for callers that need the complete partition.
    """
    values = np.atleast_2d(values)
    groups = []
    for mode in range(values.shape[1]):
        for group in groups:
            trial = values[:, [*group, mode]]
            spread = np.max(abs(trial[:, :, None] - trial[:, None, :]), axis=(1, 2))
            scale = np.maximum(1.0, np.max(abs(trial), axis=1))
            if np.all(np.isfinite(trial)) and np.all(spread <= gap * scale):
                group.append(mode)
                break
        else:
            groups.append([mode])
    return tuple(tuple(group) for group in groups)


def _span_members(reference, candidates, indices, margin):
    """Find an unambiguous raw-column subset representing a reference span.

    A fully rotated larger eigenspace need not contain such a subset. Do not
    invent member identities or mix resolved eigenvectors in that case.
    """
    rank = reference.shape[1]
    if len(indices) < rank:
        return None
    span = _orthonormal(reference)
    columns = candidates[:, indices]
    weights = np.sum(abs(span.conj().T @ columns) ** 2, axis=0)
    weights /= np.sum(abs(columns) ** 2, axis=0)
    if not np.all(np.isfinite(weights)):
        return None
    order = np.argsort(-weights, kind="stable")
    if len(indices) > rank and weights[order[rank - 1]] - weights[order[rank]] < margin:
        return None
    selected = tuple(sorted(indices[i] for i in order[:rank]))
    candidate_span = _orthonormal(candidates[:, selected])
    singular = np.linalg.svd(span.conj().T @ candidate_span, compute_uv=False)
    return selected, float(np.clip(np.min(singular) ** 2, 0.0, 1.0))


def field_products(left, right, mode_solver):
    """Compute modal inner products, keeping small, transfer-bound banks on CPU."""
    samples, old = left.shape
    new = right.shape[1]
    if (
        mode_solver in ("cuda", "metal") and min(old, new) >= 32
        and samples * old * new >= 2**24
        and samples <= np.iinfo(np.int32).max and old <= 65535
    ):
        if mode_solver == "metal":
            from gprMax.dgtd.metal_port_modes import field_products as gpu_products
        else:
            from gprMax.dgtd.cuda_port_basis import field_products as gpu_products

        return gpu_products(left, right)
    return left.conj().T @ right


def _assign_step(
    old_vectors, new_vectors, old_values, new_values, config, prediction, *, mode_solver="cpu"
):
    """Assign persistent subgroups and individual modes, with abstention."""
    count = old_vectors.shape[1]
    result = np.full(count, -1, dtype=int)
    scores = np.zeros(count, dtype=float)
    occupied = set()

    # A loose eigenvalue cluster is only a search region. Resolved crossing
    # branches must not acquire the individual-overlap exemption of a repeated
    # eigenvalue. Prediction additionally separates a group when its established
    # trajectories depart at the next anchor.
    gap = min(config.cluster_gap, _DEGENERACY_TOLERANCE)
    old_groups = [
        group for group in _persistent_groups(np.vstack((old_values, prediction)), gap)
        if len(group) > 1
    ]
    new_groups = [group for group in _persistent_groups(new_values, gap) if len(group) > 1]
    for old_group in old_groups:
        while True:
            remaining = tuple(i for i in old_group if result[i] < 0)
            if len(remaining) < 2:
                break
            best = None
            for new_group in new_groups:
                available = tuple(i for i in new_group if i not in occupied)
                if len(available) < 2:
                    continue
                try:
                    if len(remaining) <= len(available):
                        selected = _span_members(
                            old_vectors[:, remaining], new_vectors, available, config.subspace_margin
                        )
                        if selected is None:
                            continue
                        matched_old, matched_new, score = remaining, selected[0], selected[1]
                    else:
                        selected = _span_members(
                            new_vectors[:, available], old_vectors, remaining, config.subspace_margin
                        )
                        if selected is None:
                            continue
                        matched_old, matched_new, score = selected[0], available, selected[1]
                except (ValueError, np.linalg.LinAlgError):
                    continue
                drift = abs(np.mean(new_values[list(matched_new)]) - np.mean(prediction[list(matched_old)]))
                drift /= max(1.0, abs(np.mean(old_values[list(matched_old)])))
                cost = 1.0 - score + 0.1 * min(float(drift) ** 2, 4.0)
                candidate = (-len(matched_old), cost, -score, matched_old, matched_new)
                if score >= config.tracking_overlap and (best is None or candidate < best):
                    best = candidate
            if best is None:
                break
            # Pair members provisionally; later source-basis alignment fixes the
            # gauge within a persistent degenerate subgroup.
            for old, new in zip(best[3], best[4]):
                result[old] = new
                scores[old] = -best[2]
                occupied.add(new)

    old_remaining = np.flatnonzero(result < 0)
    new_remaining = np.asarray([i for i in range(len(new_values)) if i not in occupied], dtype=int)
    if not len(old_remaining) or not len(new_remaining):
        return result, scores
    products = field_products(
        old_vectors[:, old_remaining], new_vectors[:, new_remaining], mode_solver
    )
    overlap = np.clip(abs(products) ** 2, 0.0, 1.0)
    matched, scores[old_remaining] = assign_individual_modes(
        overlap, old_values[old_remaining], new_values[new_remaining], prediction[old_remaining], config
    )
    kept = matched >= 0
    result[old_remaining[kept]] = new_remaining[matched[kept]]
    return result, scores


def assign_individual_modes(overlap, old_values, new_values, prediction, config):
    """Match squared E/H overlaps, abstaining on weak or ambiguous assignments."""
    result = np.full(len(old_values), -1, dtype=int)
    scores = np.zeros(len(old_values), dtype=float)
    drift = abs(new_values[None, :] - prediction[:, None])
    drift /= np.maximum(1.0, abs(old_values))[:, None]
    cost = 1.0 - overlap + 0.1 * np.minimum(drift**2, 4.0)
    cost[overlap < config.tracking_overlap] = 1e6
    augmented = np.column_stack((cost, np.full((len(old_values), len(old_values)), config.unmatched_cost)))
    rows, columns = linear_sum_assignment(augmented)
    best_total = float(augmented[rows, columns].sum())
    for row, column in zip(rows, columns):
        if column >= len(new_values) or cost[row, column] >= config.unmatched_cost:
            continue
        alternative = augmented.copy()
        alternative[row, column] = 1e6
        alt_rows, alt_columns = linear_sum_assignment(alternative)
        margin = float(alternative[alt_rows, alt_columns].sum() - best_total)
        if margin < config.assignment_margin:
            continue
        result[row] = column
        scores[row] = overlap[row, column]
    return result, scores


def _reorder_solver_modes(solver, public_candidates):
    public_candidates = tuple(int(value) for value in public_candidates)
    order = public_candidates + tuple(i for i in range(solver.num_modes) if i not in public_candidates)
    vector_arrays = (
        "eigenvalues", "operator_neff", "beta", "complex_neff", "real_neff",
        "spatially_resolved", "raw_powers", "forward_power_metrics", "power_valid", "powers",
        "eigenpair_residuals", "field_residuals",
    )
    field_arrays = (
        "eigenvectors", "Eu", "Ev", "Ew", "Hu", "Hv", "Hw",
        "Et", "Ea", "Ht", "Ha",
    )
    for name in vector_arrays:
        value = getattr(solver, name, None)
        if value is not None and np.ndim(value) == 1 and len(value) == solver.num_modes:
            setattr(solver, name, np.asarray(value)[list(order)].copy())
    for name in field_arrays:
        value = getattr(solver, name, None)
        if value is not None and np.ndim(value) >= 2 and value.shape[-1] == solver.num_modes:
            setattr(solver, name, np.asarray(value)[..., list(order)].copy())
    if hasattr(solver, "_set_modal_fields"):
        solver._set_modal_fields()


def _project_cluster(reference, candidate):
    """Recover reference directions using the entire candidate span.

    Projection preserves each reference subgroup, including for nonorthogonal
    groups. Global orthogonalization would mix their identities again.
    """
    span = _orthonormal(candidate)
    projected = span @ (span.conj().T @ reference)
    _orthonormal(projected)  # Reject collapse of two references onto one span.
    transform = np.linalg.lstsq(candidate, projected, rcond=None)[0]
    return transform, projected


def _recover_crossing_subspaces(solvers, frequencies, centre, impedance, config):
    """Recover mixed coincidences from adjacent, resolved field spans.

    Use the least-degenerate anchor as the transport seed, preserving the user's
    reference anchor for public labels. No TE/TM or spatial symmetry is assumed.
    Raw-column subsets reproducing established projectors and persistent
    degeneracies retain their solver fields. All accepted rotations are
    recorded before reordering.
    """
    gap = min(config.cluster_gap, _DEGENERACY_TOLERANCE)
    groups = [_persistent_groups(s.eigenvalues, gap) for s in solvers]
    seed = min(range(len(solvers)), key=lambda k: (
        sum(len(g) * (len(g) - 1) for g in groups[k]),
        abs(frequencies[k] - frequencies[centre]), k,
    ))
    records = []
    recovered_groups = [[] for _ in solvers]
    for path in (range(seed + 1, len(solvers)), range(seed - 1, -1, -1)):
        previous = seed
        for current in path:
            reference = solvers[previous]
            solver = solvers[current]
            old = _tracking_vectors(reference, impedance)
            reference_resolved = getattr(reference, "spatially_resolved", None)
            if reference_resolved is not None:
                reference_resolved = np.asarray(reference_resolved)
            # An exact eigenpair can still be spatially unresolved on the Yee
            # grid; it must not define the directions of a recovered cluster.
            old_valid = tuple(i for i in range(reference.num_modes)
                              if np.all(np.isfinite(old[:, i]))
                              and (reference_resolved is None or reference_resolved[i])
                              and solver_mode_residual(reference, i) <= config.residual_tolerance)
            for group in groups[current]:
                if len(group) < 2 or any(
                    not np.isfinite(solver_mode_residual(solver, i))
                    or solver_mode_residual(solver, i) > config.residual_tolerance for i in group
                ):
                    continue
                columns = np.asarray(group)
                # Equal squared eigenvalues alone do not permit mixing forward
                # and backward branches, or resolved and unresolved Yee modes.
                roots = np.asarray(solver.complex_neff)[columns]
                if (not np.all(np.isfinite(roots)) or
                        np.ptp(roots.real) > gap * max(1., np.max(abs(roots))) or
                        np.ptp(roots.imag) > gap * max(1., np.max(abs(roots)))):
                    continue
                resolved = getattr(solver, "spatially_resolved", None)
                if resolved is not None and not np.all(np.asarray(resolved)[columns]):
                    continue
                new = _tracking_vectors(solver, impedance)
                try:
                    selected = _span_members(new[:, columns], old, old_valid, config.subspace_margin)
                    if selected is None or selected[1] < config.tracking_overlap:
                        continue
                    members = np.asarray(selected[0])
                    old_values = np.asarray(reference.eigenvalues)[members]
                    assigned, _ = _assign_step(
                        old[:, members], new[:, columns], old_values,
                        np.asarray(solver.eigenvalues)[columns], config, old_values,
                        mode_solver=getattr(solver, "mode_solver", "cpu"),
                    )
                    continuing = any(set(members) == set(g) for g in recovered_groups[previous])
                    if np.all(assigned >= 0) and not continuing:
                        subgroups = _persistent_groups(old_values, gap)
                        if len(subgroups) == 1:
                            continue
                        # Assignment tolerates appreciable cross-group mixing.
                        # At a merged cluster, compare each assigned span with
                        # its established span projected into the whole cluster.
                        span = _orthonormal(new[:, columns])
                        projected = span @ (span.conj().T @ old[:, members])
                        projector_error = 0.0
                        for subgroup in subgroups:
                            indices = np.asarray(subgroup)
                            target = _orthonormal(projected[:, indices])
                            actual = _orthonormal(new[:, columns[assigned[indices]]])
                            projector_error = max(projector_error, np.linalg.norm(
                                target - actual @ (actual.conj().T @ target), 2))
                        if projector_error <= 1e-8:
                            continue
                    electric, magnetic = zip(*[_solver_mode_fields(solver, i) for i in group])
                    frame = _frame(electric, magnetic, impedance)
                    transform, projected = _project_cluster(old[:, members], frame)
                    # Keep slots close to their original fields where possible;
                    # the following association determines public branch labels.
                    scores = abs(new[:, columns].conj().T @ projected) ** 2
                    rows, order = linear_sum_assignment(-scores)
                    transform = transform[:, order[np.argsort(rows)]]
                    residual = _residuals(solver, tuple(i + 1 for i in group), transform)
                    if (not np.all(np.isfinite(residual)) or
                            np.max(residual) > config.residual_tolerance):
                        continue
                    proposal = copy(solver)
                    names = ("Eu", "Ev", "Ew", "Hu", "Hv", "Hw") if hasattr(solver, "Eu") else (
                        "Et", "Ea", "Ew", "Ht", "Ha", "Hw")
                    for name in names:
                        fields = np.asarray(getattr(solver, name)).copy()
                        fields[..., columns] = fields[..., columns] @ transform
                        setattr(proposal, name, fields)
                    # Field residuals are conservative bounds after mixing.
                    # Include eigenvalue spread because Maxwell reconstruction
                    # uses a slightly different root for each numerical mode.
                    stored_field_residual = getattr(solver, "field_residuals", None)
                    field_residual = (residual if stored_field_residual is None
                                      else np.asarray(stored_field_residual)[columns])
                    spread = np.max(abs(roots[:, None] - roots)) / max(1., np.max(abs(roots)))
                    bound = np.sqrt(len(group)) * np.linalg.cond(transform) * (np.max(field_residual) + 2 * spread)
                    if hasattr(proposal, "mode_tracking_field_operators"):
                        bound = float(np.max(proposal.tracking_field_residuals(columns)))
                    if not np.isfinite(bound) or bound > config.residual_tolerance:
                        continue
                    if hasattr(proposal, "_normalize_modes_to_power"):
                        before = np.linalg.norm(_frame(*zip(*[
                            _solver_mode_fields(proposal, i) for i in group]), impedance), axis=0)
                        proposal._normalize_modes_to_power()
                        after = np.linalg.norm(_frame(*zip(*[
                            _solver_mode_fields(proposal, i) for i in group]), impedance), axis=0)
                        transform *= (after / before)[None, :]
                    if hasattr(proposal, "tracking_reduced_vectors"):
                        proposal.eigenvectors = proposal.tracking_reduced_vectors(np.arange(proposal.num_modes))
                    elif hasattr(proposal, "Eu"):
                        proposal.eigenvectors = np.column_stack([
                            np.concatenate((proposal.Eu[..., i].ravel(order="F"),
                                            proposal.Ev[..., i].ravel(order="F")))
                            for i in range(proposal.num_modes)])
                    elif getattr(proposal, "eigenvectors", None) is not None:
                        proposal.eigenvectors = np.asarray(proposal.eigenvectors).copy()
                        proposal.eigenvectors[..., columns] = proposal.eigenvectors[..., columns] @ transform
                    for name, values in (("field_residuals", np.full(len(group), bound)),
                                         ("eigenpair_residuals", residual)):
                        original = getattr(solver, name, None)
                        if original is not None:
                            updated = np.asarray(original).copy()
                            updated[columns] = values
                            setattr(proposal, name, updated)
                    if hasattr(proposal, "_set_modal_fields"):
                        proposal._set_modal_fields()
                except (ValueError, np.linalg.LinAlgError):
                    continue
                solver.__dict__.update(proposal.__dict__)
                recovered_groups[current].append(group)
                records.append(dict(anchor=int(current), reference_anchor=int(previous),
                                    candidate_indices=columns.copy(), reference_indices=members.copy(),
                                    transform=transform.copy(), overlap=float(selected[1]),
                                    residual=residual.copy(), field_residual_bound=float(bound)))
            previous = current
    return tuple(records)


def track_solver_bank(owner, frequencies, solvers, mode_count):
    """Track and reorder a solver bank so public labels retain their identity."""
    config = owner.tracking_config
    frequencies = np.asarray(frequencies, dtype=float)
    original_solvers = tuple(solvers)
    solvers = tuple(copy(solver) for solver in original_solvers)
    centre_frequency = owner.fallback_frequency
    if centre_frequency is None:
        centre_frequency = 0.5 * (frequencies[0] + frequencies[-1])
    centre = min(range(len(frequencies)), key=lambda i: (abs(frequencies[i] - centre_frequency), frequencies[i]))
    impedance = float(owner._tracking_impedance)
    recovery = _recover_crossing_subspaces(solvers, frequencies, centre, impedance, config)
    centre_values = np.asarray(solvers[centre].eigenvalues)
    seed_indices = set(range(mode_count))
    if not owner.degenerate:
        for group in _clusters(centre_values, _DEGENERACY_TOLERANCE):
            if seed_indices.intersection(group):
                seed_indices.update(group)
    seed_indices = tuple(sorted(seed_indices))
    tracking_count = len(seed_indices)
    owner._auto_tracking_mode_count = tracking_count
    vectors = [_tracking_vectors(solver, impedance) for solver in solvers]
    residuals = [
        np.asarray([solver_mode_residual(solver, mode) for mode in range(solver.num_modes)])
        for solver in solvers
    ]
    eigenpair_residuals = [
        np.asarray(getattr(solver, "eigenpair_residuals", residual), dtype=float)
        for solver, residual in zip(solvers, residuals)
    ]
    field_residuals = [
        np.asarray(getattr(solver, "field_residuals", residual), dtype=float)
        for solver, residual in zip(solvers, residuals)
    ]
    valid = [
        np.isfinite(record) & (record <= config.residual_tolerance)
        & np.all(np.isfinite(vector), axis=0)
        for record, vector in zip(residuals, vectors)
    ]
    mapping = np.full((len(solvers), tracking_count), -1, dtype=int)
    mapping[centre] = seed_indices
    overlaps = np.full((len(solvers), tracking_count), np.nan, dtype=float)
    overlaps[centre] = 1.0

    for path in (range(centre + 1, len(solvers)), range(centre - 1, -1, -1)):
        previous = centre
        before_previous = None
        for current in path:
            old_indices = mapping[previous]
            old_vectors = vectors[previous][:, old_indices]
            old_values = np.asarray(solvers[previous].eigenvalues)[old_indices]
            prediction = old_values.copy()
            if before_previous is not None:
                earlier_indices = mapping[before_previous]
                earlier_values = np.asarray(solvers[before_previous].eigenvalues)[earlier_indices]
                delta = frequencies[previous] - frequencies[before_previous]
                if delta:
                    prediction += (frequencies[current] - frequencies[previous]) / delta * (
                        old_values - earlier_values
                    )
            new_values = np.asarray(solvers[current].eigenvalues)
            assigned, score = _assign_step(
                old_vectors, vectors[current], old_values, new_values, config, prediction,
                mode_solver=getattr(owner, "aperture_solver", "cpu"),
            )
            assigned[(assigned >= 0) & ~valid[current][np.maximum(assigned, 0)]] = -1
            if np.any(assigned < 0):
                missing = tuple(int(i + 1) for i in np.flatnonzero(assigned < 0))
                from gprMax.sources import EigenmodeAnchorMismatchError

                raise EigenmodeAnchorMismatchError(
                    f"Automatic mode tracking for eigenmode port {owner.port_index} is unresolved "
                    f"between {frequencies[previous]:g} and {frequencies[current]:g} Hz for "
                    f"public mode(s) {missing}.",
                    first_frequency=float(min(frequencies[previous], frequencies[current])),
                    second_frequency=float(max(frequencies[previous], frequencies[current])),
                    mode_index=missing,
                    context=f"Eigenmode port {owner.port_index} automatic tracking",
                )
            mapping[current] = assigned
            overlaps[current] = score
            before_previous, previous = previous, current

    original_mapping = mapping.copy()
    public_residuals = np.empty_like(overlaps)
    public_eigenpair_residuals = np.empty_like(overlaps)
    public_field_residuals = np.empty_like(overlaps)
    public_valid = np.empty_like(mapping, dtype=bool)
    for index, solver in enumerate(solvers):
        public_residuals[index] = residuals[index][mapping[index]]
        public_eigenpair_residuals[index] = eigenpair_residuals[index][mapping[index]]
        public_field_residuals[index] = field_residuals[index][mapping[index]]
        public_valid[index] = valid[index][mapping[index]]
        _reorder_solver_modes(solver, mapping[index])

    automatic_groups = []
    trajectories = np.asarray([solver.eigenvalues[:tracking_count] for solver in solvers])
    for group in _persistent_groups(trajectories, _DEGENERACY_TOLERANCE):
        if len(group) < 2:
            continue
        labels = tuple(item + 1 for item in group)
        automatic_groups.append(labels)
    if not owner.degenerate:
        owner.degenerate = tuple(automatic_groups)
    if owner.mode_polarizations:
        owner.mode_polarizations = normalize_polarizations(
            owner.mode_polarizations,
            (),
            owner.normal_axis,
            owner.invariant_axis,
            unresolved=True,
            warn_deprecated=False,
        )
    owner.tracking_diagnostics = {
        "schema_version": 1,
        "source_revision": "8c617a2",
        "group_assignment_policy": "projected_subgroups_v2",
        "subspace_recovery": recovery,
        "reference_anchor": int(centre),
        "final_frequencies": np.asarray(frequencies, dtype=float),
        "candidate_indices": original_mapping,
        "overlaps": overlaps,
        "residuals": public_residuals,
        "eigenpair_residuals": public_eigenpair_residuals,
        "field_residuals": public_field_residuals,
        "numerical_valid": public_valid,
        "automatic_degenerate_groups": tuple(automatic_groups),
        "unresolved_intervals": (),
    }
    owner._auto_numerical_valid = public_valid
    # Commit only after the complete bank has passed association. A failed
    # refinement attempt must leave the cached eigensolver fields untouched.
    for original, tracked in zip(original_solvers, solvers):
        original.__dict__.update(tracked.__dict__)
    return mapping


def _refine_axis(values, axis, cells, factor):
    if values.shape[axis] == cells:
        return np.repeat(values, factor, axis=axis)
    if values.shape[axis] == cells + 1:
        indices = np.rint(np.arange(cells * factor + 1) / factor).astype(int)
        return np.take(values, indices, axis=axis)
    raise ValueError("Unsupported Yee array shape for mesh verification.")


def _refine_array(values, cells, factor=2):
    result = np.asarray(values)
    for axis, count in enumerate(cells):
        result = _refine_axis(result, axis, count, factor)
    return result


def _refined_solver(solver, factor=2):
    """Re-solve a nearest-voxel refinement of the represented port geometry."""
    if getattr(solver, "surface_boundary_rows", ()):
        raise ValueError("surface_impedance_refinement_unavailable")
    if hasattr(solver, "Eu"):
        from gprMax.fdfd_eigenmode_solver.fdfd_2d_mode_solver import FDFD_2D_mode_solver

        cells = (solver.Nu, solver.Nv)
        names = (
            "eps_r_uu", "eps_r_vv", "eps_r_ww", "mu_r_uu", "mu_r_vv", "mu_r_ww",
            "pec_u_mask", "pec_v_mask", "pec_w_mask", "pmc_u_mask", "pmc_v_mask", "pmc_w_mask",
        )
        values = {
            name: _refine_array(
                getattr(solver, "physical_" + name, getattr(solver, name)), cells, factor
            ) for name in names
        }
        if hasattr(solver, "artificial_pec_masks"):
            values["artificial_pec_masks"] = tuple(
                _refine_array(mask, cells, factor) for mask in solver.artificial_pec_masks
            )
        refined = FDFD_2D_mode_solver(
            frequency=solver.frequency,
            du=solver.du / factor,
            dv=solver.dv / factor,
            mode_index=solver.num_modes - 1,
            guess=solver.guess,
            fdtd_dt=solver.fdtd_dt,
            propagation_spacing=solver.propagation_spacing,
            pmc_edges=getattr(solver, "pmc_edges", ()),
            mode_solver=solver.mode_solver,
            **values,
        )
        refined.retain_tracking_operator = True
    else:
        from gprMax.fdfd_eigenmode_solver.fdfd_1d_mode_solver import FDFD_1D_mode_solver

        names = (
            "eps_r_t", "eps_r_a", "eps_r_w", "mu_r_t", "mu_r_a", "mu_r_w",
            "pec_t_mask", "pec_a_mask", "pec_w_mask", "pmc_t_mask", "pmc_a_mask", "pmc_w_mask",
        )
        values = {
            name: _refine_array(
                getattr(solver, "physical_" + name, getattr(solver, name)), (solver.N,), factor
            ) for name in names
        }
        if hasattr(solver, "artificial_pec_masks"):
            values["artificial_pec_masks"] = tuple(
                _refine_array(mask, (solver.N,), factor) for mask in solver.artificial_pec_masks
            )
        refined = FDFD_1D_mode_solver(
            frequency=solver.frequency,
            dt=solver.dt / factor,
            mode_index=solver.num_modes - 1,
            polarization=solver.polarization,
            guess=solver.guess,
            fdtd_dt=solver.fdtd_dt,
            propagation_spacing=solver.propagation_spacing,
            mode_solver=solver.mode_solver,
            **values,
        )
    refined.calculate_diagnostics = True
    refined.solve()
    return refined


def _cell_fields(solver, mode):
    electric, magnetic = _solver_mode_fields(solver, mode)
    if hasattr(solver, "Eu"):
        electric = (
            solver._field_to_cells(electric[0], "u"),
            solver._field_to_cells(electric[1], "v"),
            solver._field_to_cells(electric[2], "w_e"),
        )
        magnetic = (
            solver._field_to_cells(magnetic[0], "hu"),
            solver._field_to_cells(magnetic[1], "hv"),
            solver._field_to_cells(magnetic[2], "w_h"),
        )
    else:
        def cells(values):
            return 0.5 * (values[:-1] + values[1:]) if values.size == solver.N + 1 else values

        electric = tuple(cells(value) for value in electric)
        magnetic = tuple(cells(value) for value in magnetic)
    return electric, magnetic


def _comparison_vector(solver, mode, *, crop=None, reduce_factor=None):
    electric, magnetic = _cell_fields(solver, mode)
    arrays = []
    for family, scale in ((electric, 1.0), (magnetic, float(solver.eta0))):
        for values in family:
            values = np.asarray(values)
            if crop is not None:
                values = values[tuple(slice(lo, hi) for lo, hi in crop)]
            if reduce_factor is not None:
                factor = int(reduce_factor)
                if values.ndim == 1:
                    values = values.reshape(-1, factor).mean(axis=1)
                else:
                    values = values.reshape(
                        values.shape[0] // factor,
                        factor,
                        values.shape[1] // factor,
                        factor,
                    ).mean(axis=(1, 3))
            arrays.append(scale * values.ravel())
    vector = np.concatenate(arrays).astype(np.complex128, copy=False)
    norm = np.linalg.norm(vector)
    return vector / norm if np.isfinite(norm) and norm > np.finfo(float).tiny else vector * np.nan


def _edge_fraction(solver, mode):
    electric, magnetic = _cell_fields(solver, mode)
    energy = sum(abs(value) ** 2 for value in electric)
    energy += solver.eta0**2 * sum(abs(value) ** 2 for value in magnetic)
    edge = np.zeros(energy.shape, dtype=bool)
    for axis, count in enumerate(energy.shape):
        width = max(1, int(np.ceil(0.1 * count)))
        index = [slice(None)] * energy.ndim
        index[axis] = slice(0, width)
        edge[tuple(index)] = True
        index[axis] = slice(count - width, count)
        edge[tuple(index)] = True
    total = float(np.sum(energy))
    return float(np.sum(energy[edge]) / total) if np.isfinite(total) and total > 0 else 1.0


def _physical_enclosure(solver):
    """Conservatively recognize physical PEC/PMC walls on every outer edge.

    A window edge on a PMC symmetry plane of the FDTD domain is a physical
    magnetic wall over its whole length, whatever the materials beside it.
    """
    def physical(name):
        # Legacy/direct solvers use explicit masks as physical constraints.
        return getattr(solver, "physical_" + name, getattr(solver, name))

    if hasattr(solver, "Eu"):
        pmc_edges = getattr(solver, "pmc_edges", ())
        symmetry = tuple(edge in pmc_edges for edge in ("u_min", "u_max", "v_min", "v_max"))
        pec = (
            np.all(physical("pec_v_mask")[0, :]) and np.all(physical("pec_w_mask")[0, :]),
            np.all(physical("pec_v_mask")[-1, :]) and np.all(physical("pec_w_mask")[-1, :]),
            np.all(physical("pec_u_mask")[:, 0]) and np.all(physical("pec_w_mask")[:, 0]),
            np.all(physical("pec_u_mask")[:, -1]) and np.all(physical("pec_w_mask")[:, -1]),
        )
        pmc = (
            np.all(physical("pmc_v_mask")[0, :]) and np.all(physical("pmc_w_mask")[0, :]),
            np.all(physical("pmc_v_mask")[-1, :]) and np.all(physical("pmc_w_mask")[-1, :]),
            np.all(physical("pmc_u_mask")[:, 0]) and np.all(physical("pmc_w_mask")[:, 0]),
            np.all(physical("pmc_u_mask")[:, -1]) and np.all(physical("pmc_w_mask")[:, -1]),
        )
        return bool(all(a or b or c for a, b, c in zip(pec, pmc, symmetry)))
    if solver.polarization == "TM":
        return bool(physical("pec_a_mask")[0] and physical("pec_a_mask")[-1])
    return bool(physical("pmc_a_mask")[0] and physical("pmc_a_mask")[-1])


def matched_beta_drift(reference, trial, k0):
    """Smallest worst relative error over one-to-one complex root matches."""
    a, b = np.asarray(reference), np.asarray(trial)
    if a.shape != b.shape or not a.size:
        return np.inf
    cost = abs(a[:, None] - b) / np.maximum(abs(a[:, None]), k0)
    if not np.isfinite(cost).all():
        return np.inf
    if a.size == 1:
        return float(cost[0, 0])
    # Minimising the sum of distances can sacrifice one channel. Find
    # the smallest threshold that admits a complete matching instead.
    thresholds = np.unique(cost)
    left, right = 0, len(thresholds) - 1
    while left < right:
        mid = (left + right) // 2
        blocked = cost > thresholds[mid]
        rows, cols = linear_sum_assignment(blocked)
        if blocked[rows, cols].any():
            left = mid + 1
        else:
            right = mid
    return float(thresholds[left])


def _verification_check(
    base,
    mode,
    variant,
    config,
    *,
    crop=None,
    reduce_factor=None,
    kind,
    base_group=None,
):
    base_group = tuple(base_group or (mode,))
    references = np.column_stack(
        [_comparison_vector(base, member) for member in base_group]
    )
    candidates = np.column_stack(
        [
            _comparison_vector(variant, candidate, crop=crop, reduce_factor=reduce_factor)
            for candidate in range(variant.num_modes)
        ]
    )
    if len(base_group) == 1:
        overlap = np.clip(abs(references[:, 0].conj() @ candidates) ** 2, 0.0, 1.0)
        selected = (int(np.nanargmax(overlap)),)
        score = float(overlap[selected[0]])
    else:
        reference_span = np.linalg.qr(references)[0]
        choices = [
            group
            for group in _clusters(np.asarray(variant.eigenvalues), config.cluster_gap)
            if len(group) == len(base_group)
        ]
        if not choices:
            raise ValueError("matching_degenerate_verification_span_unavailable")
        scored = []
        for group in choices:
            candidate_span = np.linalg.qr(candidates[:, group])[0]
            singular = np.linalg.svd(
                reference_span.conj().T @ candidate_span,
                compute_uv=False,
            )
            scored.append((float(np.min(singular) ** 2), group))
        score, selected = max(scored, key=lambda item: item[0])
    residual = max(solver_mode_residual(variant, candidate) for candidate in selected)
    beta_drift = matched_beta_drift(
        np.asarray(base.beta)[list(base_group)], np.asarray(variant.beta)[list(selected)], base.k0
    )
    passed = bool(
        np.isfinite(residual)
        and residual <= config.residual_tolerance
        and score >= config.verification_overlap
        and beta_drift <= config.beta_drift_tolerance
    )
    edge = max(_edge_fraction(variant, candidate) for candidate in selected)
    if kind.startswith("padding"):
        passed &= edge <= config.edge_fraction_max
    return {
        "kind": kind,
        "candidate": selected[0] if len(selected) == 1 else tuple(selected),
        "overlap": score,
        "beta_drift": beta_drift,
        "residual": residual,
        "edge_fraction": edge,
        "passed": passed,
    }


def assess_anchor_quality(owner, grid, frequencies, solvers, mode_indices):
    """Classify confinement separately from numerical/injection eligibility."""
    records = []
    config = owner.tracking_config
    solve_count = int(getattr(owner, "_tracking_extra_solves", 0))
    for frequency_index, (frequency, solver) in enumerate(zip(frequencies, solvers)):
        variants = {}
        failures = []
        enclosed = _physical_enclosure(solver)
        if owner.verification == "full":
            if solve_count < config.max_solves:
                try:
                    variants["mesh"] = (_refined_solver(solver), None)
                    solve_count += 1
                except Exception as exc:
                    failures.append(f"mesh_verification_unavailable:{type(exc).__name__}")
            for label, fraction in (() if enclosed else (("padding_25", 0.25), ("padding_50", 0.5))):
                if solve_count >= config.max_solves:
                    failures.append("verification_solve_budget_exhausted")
                    continue
                variant, padding, reason = owner._solve_padding_verification(
                    grid, frequency, fraction
                )
                if variant is None:
                    failures.append(reason)
                else:
                    variants[label] = (variant, padding)
                    solve_count += 1
        for mode_position, mode_index in enumerate(mode_indices):
            mode = int(mode_index) - 1
            verification_group = next(
                (
                    tuple(label - 1 for label in group)
                    for group in owner.degenerate
                    if mode_index in group
                ),
                (mode,),
            )
            residual = solver_mode_residual(solver, mode)
            field_residual = float(np.asarray(solver.field_residuals)[mode])
            numerical_valid = bool(
                np.isfinite(residual) and residual <= config.residual_tolerance
            )
            edge = _edge_fraction(solver, mode)
            checks = []
            if owner.verification == "full":
                if "mesh" in variants:
                    try:
                        check = _verification_check(
                            solver,
                            mode,
                            variants["mesh"][0],
                            config,
                            reduce_factor=2,
                            kind="mesh",
                            base_group=verification_group,
                        )
                    except Exception as exc:
                        failures.append(
                            f"mesh_verification_comparison_failed:{type(exc).__name__}"
                        )
                    else:
                        checks.append(check)
                base_shape = _cell_fields(solver, mode)[0][0].shape
                for label in ("padding_25", "padding_50"):
                    if label not in variants:
                        continue
                    variant, padding = variants[label]
                    crop = tuple((pad, pad + size) for pad, size in zip(padding, base_shape))
                    try:
                        check = _verification_check(
                            solver,
                            mode,
                            variant,
                            config,
                            crop=crop,
                            kind=label,
                            base_group=verification_group,
                        )
                    except Exception as exc:
                        failures.append(
                            f"{label}_verification_comparison_failed:{type(exc).__name__}"
                        )
                    else:
                        checks.append(check)
                expected_checks = 1 if enclosed else 3
                complete = len(checks) == expected_checks and not failures
                edge_ok = enclosed or edge <= config.edge_fraction_max
                if complete and all(check["passed"] for check in checks) and edge_ok:
                    confinement = "bound"
                    artifact = "none"
                    reasons = ()
                elif complete:
                    failed_checks = tuple(
                        check["kind"] for check in checks if not check["passed"]
                    )
                    boundary_evidence = any(
                        kind.startswith("padding") for kind in failed_checks
                    ) or (not enclosed and edge > config.edge_fraction_max)
                    confinement = "unbound_suspect" if boundary_evidence else "unresolved"
                    artifact = (
                        "artificial_boundary_or_box_suspect"
                        if boundary_evidence
                        else "none"
                    )
                    reasons = failed_checks + (
                        ("artificial_edge_participation",)
                        if not enclosed and edge > config.edge_fraction_max
                        else ()
                    )
                else:
                    confinement = "unresolved"
                    artifact = "unresolved"
                    reasons = tuple(dict.fromkeys(failures))
            else:
                checks = []
                confinement = "bound" if enclosed or edge <= config.edge_fraction_max else "unbound_suspect"
                artifact = "none" if confinement == "bound" else "artificial_boundary_or_box_suspect"
                reasons = () if confinement == "bound" else ("artificial_edge_participation",)
            records.append(
                {
                    "frequency": float(frequency),
                    "mode": int(mode_index),
                    "numerical_valid": numerical_valid,
                    "residual": residual,
                    "field_residual": field_residual,
                    "edge_fraction": edge,
                    "physical_enclosure": enclosed,
                    "confinement": confinement,
                    "artifact": artifact,
                    "reasons": reasons,
                    "verification": tuple(checks),
                }
            )
    owner.anchor_quality_diagnostics = records
    owner.tracking_diagnostics.setdefault(
        "requested_frequencies", np.asarray(frequencies, dtype=float)
    )
    owner.tracking_diagnostics.setdefault("adaptive_frequencies", np.empty(0, dtype=float))
    owner.tracking_diagnostics["verification_solve_count"] = int(
        solve_count - getattr(owner, "_tracking_extra_solves", 0)
    )
    owner.tracking_diagnostics["quality"] = records

    if owner.mpi_coordinator:
        for mode_index in mode_indices:
            suspect = [
                record
                for record in records
                if record["mode"] == mode_index and record["confinement"] != "bound"
            ]
            if not suspect:
                continue
            low = min(record["frequency"] for record in suspect)
            high = max(record["frequency"] for record in suspect)
            states = ", ".join(sorted({record["confinement"] for record in suspect}))
            reasons = ", ".join(
                sorted({reason for record in suspect for reason in record["reasons"]})
            ) or "confinement evidence is incomplete"
            logger.warning(
                f"Eigenmode port {owner.port_index} mode {mode_index} has {states} confinement "
                f"diagnostics from {low:g} to {high:g} Hz ({reasons}). Numerically valid, "
                "forward-power anchors remain in use, but modal injection and S-parameters "
                "may be less accurate; inspect the tracked dispersion and field plots."
            )
    return records


def _index(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError("Degenerate mode labels must be positive integers.")
    return int(value)


def normalize_groups(value, modes):
    if value is None:
        return ()
    try:
        groups = tuple(value)
    except TypeError as exc:
        raise ValueError("degenerate must contain groups of mode indices.") from exc
    if groups and all(isinstance(item, numbers.Integral) for item in groups):
        groups = (groups,)
    result, seen = [], set()
    for group in groups:
        try:
            group = tuple(_index(item) for item in group)
        except TypeError as exc:
            raise ValueError("degenerate must contain groups of mode indices.") from exc
        if len(group) < 2 or len(set(group)) != len(group):
            raise ValueError("Each degenerate group requires at least two distinct modes.")
        if seen.intersection(group) or not set(group).issubset(modes):
            raise ValueError("Degenerate groups must be disjoint and fully included in modes.")
        seen.update(group)
        result.append(group)
    return tuple(result)


def normalize_polarizations(value, groups, normal_axis, invariant_axis=None, *, unresolved=False,
                            warn_deprecated=True):
    """Normalize global polarization or deprecated legacy pair/mapping forms.

    Automatic groups accept shared directions; mappings require legacy groups.
    """
    if value is None:
        return {}
    mapping = hasattr(value, "items")
    sequence = isinstance(value, (tuple, list)) or (isinstance(value, np.ndarray) and value.ndim > 0)
    shared_pair = not mapping and sequence and len(value) == 2
    if unresolved and mapping:
        raise ValueError("Automatic mode_polarizations accepts shared directions; "
                         "per-mode or per-group direction mappings require tracking='legacy'.")
    if (not mapping or value) and invariant_axis is not None:
        raise ValueError("Physical mode_polarizations require a 3D port cross-section.")

    def normalize_direction(direction):
        if isinstance(direction, str):
            if direction.lower() not in ("x", "y", "z"):
                raise ValueError("Mode polarization axes must be x, y, or z.")
            direction = np.eye(3)["xyz".index(direction.lower())]
        raw = np.asarray(direction)
        if np.iscomplexobj(raw):
            raise ValueError("Mode polarization directions must be real vectors.")
        vector = np.asarray(raw, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)) or not np.any(vector):
            raise ValueError("Mode polarization directions must be finite nonzero three-vectors.")
        vector = vector / np.max(np.abs(vector))
        vector /= np.linalg.norm(vector)
        if abs(vector[normal_axis]) > 1e-12:
            raise ValueError("Mode polarization must be transverse to the port normal.")
        vector[normal_axis] = 0
        return tuple(float(value) for value in vector / np.linalg.norm(vector))

    def pair_directions(directions):
        is_sequence = isinstance(directions, (tuple, list)) or (
            isinstance(directions, np.ndarray) and directions.ndim > 0)
        is_pair = is_sequence and len(directions) == 2
        if is_pair:
            return tuple(normalize_direction(direction) for direction in directions)
        primary = normalize_direction(directions)
        partner = tuple(float(v) for v in np.cross(np.eye(3)[normal_axis], primary))
        return primary, partner

    def validate_pair(directions):
        if np.linalg.cond(np.asarray(directions).T) > _POLARIZATION_CONDITION_LIMIT:
            raise ValueError(
                "Requested polarization directions are linearly dependent or ill-conditioned. "
                "Choose clearly distinct transverse directions: condition number must be at most 10."
            )

    if mapping:
        result = {}
        for label, direction in value.items():
            if isinstance(label, tuple):
                group = tuple(_index(mode) for mode in label)
                if len(group) != 2 or group not in groups:
                    raise ValueError("Polarization group mappings must name a declared two-mode pair.")
                entries = zip(group, pair_directions(direction))
            else:
                entries = ((_index(label), normalize_direction(direction)),)
            for mode, direction in entries:
                if mode in result:
                    raise ValueError("Repeated polarization label.")
                result[mode] = direction
    else:
        primary, partner = pair_directions(value)
        validate_pair((primary, partner))
        if not unresolved and (not groups or any(len(group) != 2 for group in groups)):
            raise ValueError("A shared mode polarization requires degenerate two-mode pairs.")
        result = {mode: direction for group in groups for mode, direction in zip(group, (primary, partner))}
    if not unresolved and not set(result).issubset({mode for group in groups for mode in group}):
        raise ValueError("mode_polarizations must belong to a declared degenerate group.")
    for group in (() if unresolved else groups):
        if set(group).intersection(result):
            if len(group) != 2 or not set(group).issubset(result):
                raise ValueError("Physical polarization mappings require both members of a two-mode pair.")
            validate_pair([result[mode] for mode in group])
    if warn_deprecated and (mapping or shared_pair):
        warnings.warn(
            "Two-direction sequences and per-mode/per-group mode_polarizations mappings "
            "are deprecated and will be removed in gprMax 5.0. Prefer one global transverse "
            "direction when its automatically inferred orthogonal partner matches the intended "
            "basis. Explicit direction signs and nonorthogonal pairs are preserved until removal.",
            FutureWarning, stacklevel=2,
        )
    return ((primary, partner) if shared_pair else primary) if unresolved else result


def parse_port_options(tokens):
    """Remove explicit key=value options before parsing the legacy anchor tail."""
    positional, options = [], {}
    guide_options = {
        "length_cells": int, "pml_cells": int, "source_clearance_cells": int, "pml_profile": str
    }
    for token in tokens:
        if "=" not in token:
            positional.append(token)
            continue
        key, value = token.split("=", 1)
        scalar_options = {
            **guide_options,
            "tracking": str,
            "verification": str,
            "mode_solver": str,
            "residual_tolerance": float,
            "beta_drift_tolerance": float,
            "verification_overlap": float,
            "edge_fraction_max": float,
            "tracking_overlap": float,
            "assignment_margin": float,
            "subspace_margin": float,
            "unmatched_cost": float,
            "cluster_gap": float,
            "extra_candidates": int,
            "max_depth": int,
            "min_relative_step": float,
            "midpoint_tolerance": float,
            "max_solves": int,
        }
        boolean_options = ("midpoint_refinement", "matched")
        if key not in ("degenerate", "mode_polarizations", *boolean_options, *scalar_options) or key in options:
            raise ValueError(f"Unknown or repeated eigenmode port option {key!r}.")
        try:
            if key in scalar_options:
                options[key] = scalar_options[key](value)
            elif key in boolean_options:
                value_lower = value.lower()
                if value_lower not in ("true", "false"):
                    raise ValueError("Expected true or false.")
                options[key] = value_lower == "true"
            elif key == "degenerate":
                options[key] = tuple(
                    tuple(int(v) for v in group.split(",")) for group in value.split(";")
                )
            elif ":" not in value:
                directions = [tuple(float(v) for v in entry.split(",")) if "," in entry else entry
                              for entry in value.split(";")]
                if len(directions) > 2:
                    raise ValueError("Supply one or two shared polarization directions.")
                options[key] = directions[0] if len(directions) == 1 else tuple(directions)
            else:
                directions = {}
                for entry in value.split(";"):
                    label, vector = entry.split(":", 1)
                    label = tuple(int(v) for v in label.split(",")) if "," in label else int(label)
                    if label in directions:
                        raise ValueError("Repeated polarization label.")
                    directions[label] = tuple(float(v) for v in vector.split(",")) if "," in vector else vector
                options[key] = directions
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid eigenmode port {key}: {value!r}. {exc}") from exc
    guide = {k: options.pop(k) for k in guide_options if k in options}
    if guide:
        if options.get("matched") is not True:
            raise ValueError("Guide settings on #eigenmode_port require matched=true.")
        if guide.get("pml_profile", "").lower() == "none":
            guide["pml_profile"] = None
        options["matched"] = guide
    return positional, options


def _mix(fields, transform):
    return [
        [sum(fields[i][axis] * transform[i, j] for i in range(len(fields))) for axis in range(3)]
        for j in range(transform.shape[1])
    ]


def _frame(electric, magnetic, impedance):
    return np.column_stack(
        [
            np.concatenate([*(v.ravel() for v in e), *(impedance * v.ravel() for v in h)])
            for e, h in zip(electric, magnetic)
        ]
    )


def _orthonormal(frame, *, transformation=False):
    u, s, vh = np.linalg.svd(frame, full_matrices=False)
    if not np.all(np.isfinite(s)) or s[-1] <= s[0] / _CONDITION_LIMIT:
        raise ValueError("Degenerate modal group has rank loss or ill-conditioned fields.")
    return (u, vh.conj().T / s) if transformation else u


def _canonical_subspace_transform(frame):
    """Choose a repeatable basis from an unlabelled field subspace."""
    span = _orthonormal(frame)
    rank = span.shape[1]
    basis = []
    available = set(range(span.shape[0]))
    for _ in range(rank):
        # The span is orthonormal, so projected-vector norms can be evaluated
        # in its small coefficient space without forming every full field.
        coefficients = span.conj().T.copy()
        if basis:
            existing = np.column_stack(basis)
            reduced_basis = span.conj().T @ existing
            coefficients -= reduced_basis @ (reduced_basis.conj().T @ coefficients)
        strengths = np.linalg.norm(coefficients, axis=0)
        strongest = max(strengths[coordinate] for coordinate in available)
        # Symmetric apertures can give several mathematically equal pivots.
        # Choose the lowest coordinate among numerical ties so BLAS rounding
        # cannot swap the two oriented modes between platforms or raw gauges.
        coordinate = min(
            coordinate
            for coordinate in available
            if strongest - strengths[coordinate] <= _SUBSPACE_PIVOT_TOLERANCE
        )
        candidate = span @ span[coordinate].conj()
        if basis:
            existing = np.column_stack(basis)
            candidate -= existing @ (existing.conj().T @ candidate)
        norm = float(np.linalg.norm(candidate))
        if not np.isfinite(norm) or norm <= np.finfo(float).eps:
            raise ValueError("Degenerate modal group has no deterministic full-rank basis.")
        candidate /= norm
        phase = candidate[coordinate]
        if abs(phase) > np.finfo(float).eps:
            candidate *= np.exp(-1j * np.angle(phase))
        basis.append(candidate)
        available.remove(coordinate)
    canonical = np.column_stack(basis)
    transform, _, _, _ = np.linalg.lstsq(frame, canonical, rcond=None)
    return transform


def _power(owner, grid, electric, magnetic):
    # Coefficient convention: power(c) = c.conj().T @ matrix @ c.
    matrix = np.asarray(
        [[owner._modal_cross_power(ej, hi, grid) for ej in electric] for hi in magnetic]
    )
    return (matrix + matrix.conj().T) / 2


def _moments(owner, grid, electric):
    u, v = owner.transverse_axes
    area = grid.dl[u] * grid.dl[v]
    return np.asarray(
        [
            [
                np.sum(owner._average_to_transverse_cells(e[u], "eu")) * area,
                np.sum(owner._average_to_transverse_cells(e[v], "ev")) * area,
            ]
            for e in electric
        ]
    ).T


def balanced_power(owner, grid, electric, magnetic):
    """Positive field norm using the solver's transverse quadrature."""
    impedance = owner._tracking_impedance
    if owner.invariant_axis is None:
        u, v = owner.transverse_axes
        fields = [
            owner._average_to_transverse_cells(field, component)
            for field, component in (
                (electric[u], "eu"),
                (electric[v], "ev"),
                (impedance * magnetic[u], "hu"),
                (impedance * magnetic[v], "hv"),
            )
        ]
        measure = grid.dl[u] * grid.dl[v]
    else:
        t, a = owner.physical_transverse_axis, owner.invariant_axis
        axes = (t, a) if owner.domain_polarization == "TE" else (a, t)
        fields = [
            owner._sample_1d_component(electric[axes[0]]),
            impedance * owner._sample_1d_component(magnetic[axes[1]]),
        ]
        if owner.domain_polarization == "TM":
            fields = [0.5 * (field[:-1] + field[1:]) for field in fields]
        measure = grid.dl[t]
    return float(sum(np.sum(abs(field) ** 2) for field in fields) * measure / (4 * impedance))


def _residuals(solver, group, transform):
    indices = np.asarray(group) - 1
    operator = getattr(solver, "mode_tracking_operator", None)
    if operator is not None:
        if hasattr(solver, "tracking_reduced_vectors"):
            columns = solver.tracking_reduced_vectors(indices)[solver.free_euv_mask]
        else:
            columns = np.column_stack([
                np.concatenate((solver.Eu[..., i].ravel(order="F"), solver.Ev[..., i].ravel(order="F")))
                for i in indices
            ])[solver.free_euv_mask]
    else:
        operator = solver.operator
        free = solver.free_scalar_mask
        operator = operator[free, :][:, free]
        field = solver.Ea if solver.polarization == "TM" else solver.Ha
        columns = field[free][:, indices]
    mixed = columns @ transform
    return eigenpair_residuals(operator, mixed, np.asarray(solver.eigenvalues)[indices])


def align_groups(owner, grid, frequencies, solvers, mode_indices, anchor_e, anchor_h, propagating):
    """Align declared groups in place; never change solved propagation constants."""
    residual_limit = owner.tracking_config.residual_tolerance
    explicit_polarizations = bool(owner.mode_polarizations)
    automatic = getattr(owner, "tracking", "legacy") == "auto"
    requested_polarizations = owner.mode_polarizations if automatic else None
    owner.degenerate_diagnostics = []
    owner.polarization_diagnostics = []
    owner.symmetry_diagnostics = []
    owner.symmetry_detection = None
    owner.separation_diagnostics = []
    owner.separation_attempts = []
    owner.transport_diagnostics = []
    owner.transport_attempts = []
    owner._degenerate_masks = {}
    owner._degenerate_references = {}
    owner._degenerate_overlaps = {}
    owner._degenerate_guard_trimmed = {}
    for group in owner.degenerate:
        positions = [mode_indices.index(item) for item in group]
        context = f"Eigenmode port {owner.port_index} degenerate group {group}"
        active = propagating[:, positions[0]].copy()
        if not np.all(propagating[:, positions] == active[:, None]):
            raise ValueError(f"{context} has inconsistent propagation/cutoff among its partners.")
        used = np.flatnonzero(active)
        if not len(used) or np.any(np.diff(used) != 1):
            raise ValueError(f"{context} requires one contiguous propagating anchor range.")
        explicit_physical = not automatic and group[0] in owner.mode_polarizations
        automatic_axes = False
        if not automatic and not explicit_physical and len(group) == 2 and owner.invariant_axis is None:
            automatic_axes = True
            for k in used:
                electric = [anchor_e[k][position] for position in positions]
                moment = _moments(owner, grid, electric)
                scale = np.asarray(
                    [
                        sum(
                            np.sum(abs(field))
                            for field in (
                                item[owner.transverse_axes[0]],
                                item[owner.transverse_axes[1]],
                            )
                        )
                        for item in electric
                    ]
                ) * np.prod(grid.dl[list(owner.transverse_axes)])
                if (
                    not np.isfinite(np.linalg.cond(moment))
                    or np.linalg.cond(moment) > _CONDITION_LIMIT
                    or np.any(np.linalg.norm(moment, axis=0) <= 1e-12 * scale)
                ):
                    automatic_axes = False
                    break
            if automatic_axes:
                for label, axis in zip(group, owner.transverse_axes):
                    owner.mode_polarizations[label] = tuple(float(value) for value in np.eye(3)[axis])
        physical = explicit_physical or automatic_axes
        orientation = (
            "explicit"
            if explicit_physical
            else "automatic_transverse_axes"
            if automatic_axes
            else "deterministic_subspace"
        )
        frames, transforms, raw, diagnostics = {}, {}, {}, []
        for k, solver in enumerate(solvers):
            eigenvalues = np.asarray(solver.eigenvalues)[np.asarray(group) - 1]
            if not np.all(np.isfinite(eigenvalues)):
                raise ValueError(f"{context} has nonfinite eigenvalues.")
            spread = float(np.max(abs(eigenvalues[:, None] - eigenvalues)))
            if spread > _DEGENERACY_TOLERANCE * max(1.0, float(np.max(abs(eigenvalues)))):
                raise ValueError(
                    f"{context} at {frequencies[k]:g} Hz has resolved eigenvalue splitting "
                    f"({spread:g}). Use independent modes or correct unintended geometry asymmetry."
                )
            # The second-order eigenvalue is -n_eff**2 and cannot distinguish
            # opposite phase branches. Such E/H pairs cannot be mixed even
            # when both carry forward real power (e.g. a backward-wave mode).
            indices = np.asarray(group) - 1
            propagation = np.asarray(solver.operator_neff)[indices]
            if active[k] and np.any(np.real(propagation[:, None] * propagation.conj()) < 0):
                raise ValueError(
                    f"{context} at {frequencies[k]:g} Hz has opposite propagation branches. "
                    "Use independent modes; equal squared eigenvalues do not permit mixing their E/H fields."
                )
            diagnostic = dict(
                frequency=frequencies[k],
                active=bool(active[k]),
                eigenvalue_spread=spread,
                eigenvalues=eigenvalues.copy(),
            )
            outside = [i for i in range(len(solver.eigenvalues)) if i + 1 not in group]
            partners = [i + 1 for i in outside if np.any(
                abs(solver.eigenvalues[i] - eigenvalues)
                <= _DEGENERACY_TOLERANCE * max(1.0, float(np.max(abs(eigenvalues))))) ]
            if partners:
                tracked = getattr(owner, "tracking_diagnostics", None) or {}
                established = group in tracked.get("automatic_degenerate_groups", ())
                trajectories = np.asarray([s.eigenvalues[:max(mode_indices)] for s in solvers])
                independent = established and all(
                    label in mode_indices and np.any(
                        abs(trajectories[:, label - 1] - trajectories[:, group[0] - 1])
                        > _DEGENERACY_TOLERANCE * np.maximum(
                            1., abs(trajectories[:, group[0] - 1]))) for label in partners
                )
                if not independent:
                    raise ValueError(
                        f"{context} at {frequencies[k]:g} Hz has a degenerate partner "
                        "outside the declared group. Include every partner in modes and degenerate."
                    )
                diagnostic["crossing_partners"] = np.asarray(partners)
                if active[k]:
                    all_positions = [mode_indices.index(label) for label in (*group, *partners)]
                    ce = [anchor_e[k][p] for p in all_positions]
                    ch = [anchor_h[k][p] for p in all_positions]
                    _, pre = _orthonormal(_frame(ce, ch, float(owner._tracking_impedance)), transformation=True)
                    eigenpower = np.linalg.eigvalsh(_power(owner, grid, _mix(ce, pre), _mix(ch, pre)))
                    if not np.all(np.isfinite(eigenpower)) or eigenpower[0] <= eigenpower[-1] / _CONDITION_LIMIT:
                        raise ValueError(f"{context} has no independent positive-power basis at the crossing.")
                    diagnostic["crossing_power_condition"] = float(eigenpower[-1] / eigenpower[0])
            diagnostics.append(diagnostic)
            if not active[k]:
                continue
            e = [anchor_e[k][p] for p in positions]
            h = [anchor_h[k][p] for p in positions]
            raw[k] = e, h
            frame = _frame(e, h, float(owner._tracking_impedance))
            # Test power in a well-conditioned representation of the subspace.
            # A raw Gram matrix squares the solver basis's condition number,
            # spuriously rejecting valid invertible changes of basis.
            _, preconditioner = _orthonormal(frame, transformation=True)
            power = _power(owner, grid, _mix(e, preconditioner), _mix(h, preconditioner))
            values, vectors = np.linalg.eigh(power)
            if values[0] <= values[-1] / _CONDITION_LIMIT or not np.all(np.isfinite(values)):
                raise ValueError(f"{context} has no independent positive-power basis.")
            diagnostic["power_condition"] = float(values[-1] / values[0])
            if physical:
                moment = _moments(owner, grid, e)
                condition = float(np.linalg.cond(moment))
                # Reject a numerically zero moment even if its two noise columns
                # happen to have a moderate relative condition number.
                scale = np.asarray(
                    [
                        sum(
                            np.sum(abs(field))
                            for field in (
                                item[owner.transverse_axes[0]],
                                item[owner.transverse_axes[1]],
                            )
                        )
                        for item in e
                    ]
                ) * np.prod(grid.dl[list(owner.transverse_axes)])
                if (
                    not np.isfinite(condition)
                    or condition > _CONDITION_LIMIT
                    or np.any(np.linalg.norm(moment, axis=0) <= 1e-12 * scale)
                ):
                    raise ValueError(
                        f"{context} at {frequencies[k]:g} Hz has zero or ill-conditioned "
                        "integrated transverse E. Axis/vector references cannot orient this group; "
                        "omit mode_polarizations to use generic subspace tracking."
                    )
                directions = np.asarray([owner.mode_polarizations[item] for item in group]).T
                diagnostic["direction_condition"] = float(np.linalg.cond(directions))
                transform = np.linalg.solve(moment, directions[list(owner.transverse_axes)])
                mixed_e, mixed_h = _mix(e, transform), _mix(h, transform)
                norms = np.real(np.diag(_power(owner, grid, mixed_e, mixed_h)))
                if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
                    raise ValueError(f"{context} has invalid polarized modal power.")
                transform /= np.sqrt(norms)[None, :]
                diagnostic["moment_condition"] = condition
            else:
                transform = _canonical_subspace_transform(frame)
                canonical_e = _mix(e, transform)
                canonical_h = _mix(h, transform)
                canonical_power = _power(owner, grid, canonical_e, canonical_h)
                canonical_values, canonical_vectors = np.linalg.eigh(canonical_power)
                if (
                    canonical_values[0] <= canonical_values[-1] / _CONDITION_LIMIT
                    or not np.all(np.isfinite(canonical_values))
                ):
                    raise ValueError(f"{context} has no deterministic positive-power basis.")
                transform = (
                    transform
                    @ canonical_vectors
                    @ np.diag(1 / np.sqrt(canonical_values))
                    @ canonical_vectors.conj().T
                )
            transforms[k] = transform
            frames[k] = frame @ transform
            residual = _residuals(solver, group, transform)
            if not np.all(np.isfinite(residual)) or np.max(residual) > residual_limit:
                raise ValueError(
                    f"{context} at {frequencies[k]:g} Hz has mixed-mode eigen-residual "
                    f"{np.max(residual):g}, exceeding the mixing limit {residual_limit:g}."
                )
        overlaps = np.full(max(0, len(frequencies) - 1), np.nan)
        guard_trimmed = False
        while len(used) > 1:
            retry = False
            for left, right in zip(used[:-1], used[1:]):
                singular = np.linalg.svd(
                    _orthonormal(frames[left]).conj().T @ _orthonormal(frames[right]),
                    compute_uv=False,
                )
                overlap = float(np.min(singular))
                overlaps[left] = overlap
                if not np.isfinite(overlap) or overlap < owner.ANCHOR_OVERLAP_ERROR_THRESHOLD:
                    trim = None
                    if owner._automatic_anchor_policy() and len(used) > 2:
                        tolerance = 1e-12 * max(1.0, max(frequencies))
                        if (
                            left == used[0]
                            and owner.dft_start is not None
                            and frequencies[right] <= owner.dft_start + tolerance
                        ):
                            trim = left
                        elif (
                            right == used[-1]
                            and owner.dft_stop is not None
                            and frequencies[left] >= owner.dft_stop - tolerance
                        ):
                            trim = right
                    if trim is not None:
                        active[trim] = False
                        diagnostics[trim]["active"] = False
                        diagnostics[trim]["guard_trimmed"] = True
                        used = np.flatnonzero(active)
                        guard_trimmed = retry = True
                        if owner.mpi_coordinator:
                            logger.warning(
                                f"{context}: trimming the whole group at guard anchor "
                                f"{frequencies[trim]:g} Hz (subspace overlap {overlap:g})."
                            )
                        break
                    raise ValueError(
                        f"{context} cannot be tracked between {frequencies[left]:g} and "
                        f"{frequencies[right]:g} Hz: subspace overlap {overlap:g}. "
                        "Add anchors or inspect missing partners and nearby modes."
                    )
                owner._check_anchor_overlap(
                    overlap,
                    frequencies[left],
                    frequencies[right],
                    group,
                    context,
                    coordinator=owner.mpi_coordinator,
                )
            if not retry:
                break
        if not np.all(propagating[:, positions[0]]) and owner.mpi_coordinator:
            logger.warning(
                f"{context}: non-propagating anchors carry no independent real power. "
                "Inspect the reference and power masks near cutoff."
            )
        centre = owner.fallback_frequency
        if centre is None:
            centre = (frequencies[0] + frequencies[-1]) / 2
        reference = int(min(used, key=lambda k: (abs(frequencies[k] - centre), frequencies[k])))
        if not physical:
            for path in (
                list(range(reference + 1, used[-1] + 1)),
                list(range(reference - 1, used[0] - 1, -1)),
            ):
                previous = reference
                for k in path:
                    u, _, vh = np.linalg.svd(frames[k].conj().T @ frames[previous])
                    rotation = u @ vh
                    transforms[k] = transforms[k] @ rotation
                    frames[k] = frames[k] @ rotation
                    previous = k
        for k in used:
            e, h = raw[k]
            transform = transforms[k]
            residual = _residuals(solvers[k], group, transform)
            if not np.all(np.isfinite(residual)) or np.max(residual) > residual_limit:
                raise ValueError(
                    f"{context} at {frequencies[k]:g} Hz has mixed-mode eigen-residual "
                    f"{np.max(residual):g}, exceeding the mixing limit {residual_limit:g}."
                )
            e, h = _mix(e, transform), _mix(h, transform)
            for j, p in enumerate(positions):
                anchor_e[k][p], anchor_h[k][p] = e[j], h[j]
            diagnostics[k].update(
                transform=transform, residual=residual, power_gram=_power(owner, grid, e, h)
            )
            if physical:
                diagnostics[k]["electric_moments"] = _moments(owner, grid, e)
        for p in positions:
            owner._degenerate_masks[p] = active
            owner._degenerate_references[p] = active.copy()
            owner._degenerate_overlaps[p] = overlaps
            owner._degenerate_guard_trimmed[p] = guard_trimmed
        owner.degenerate_diagnostics.append(
            dict(
                modes=group,
                physical=physical,
                polarization_directions=tuple(owner.mode_polarizations[item] for item in group) if physical else (),
                orientation=orientation,
                reference_anchor=reference,
                overlaps=overlaps,
                anchors=diagnostics,
            )
        )


    if automatic:
        from gprMax.eigenmode_symmetry import align_symmetry_subspaces
        align_symmetry_subspaces(owner, grid, frequencies, solvers, mode_indices, anchor_e, anchor_h)
        if explicit_polarizations:
            _polarize_resolved_pairs(owner, grid, solvers, mode_indices, anchor_e, anchor_h,
                                    requested_polarizations)
        _continue_group_references(owner, solvers, mode_indices, anchor_e, anchor_h, propagating)


def _continue_group_references(owner, solvers, modes, electric, magnetic, propagating):
    """Carry the final polarizations across cutoff without requiring real power."""
    for group in owner.degenerate:
        positions = [modes.index(label) for label in group]
        active = np.flatnonzero(owner._degenerate_masks[positions[0]])
        if len(active) == len(solvers):
            continue

        def fields(k):
            return [electric[k][p] for p in positions], [magnetic[k][p] for p in positions]

        for start, step in ((active[0], -1), (active[-1], 1)):
            previous = _frame(*fields(start), owner._tracking_impedance)
            for k in range(start + step, len(solvers) if step > 0 else -1, step):
                # A trimmed guard or a rejected branch must stay excluded.
                if propagating[k, positions].any() or not owner._auto_numerical_valid[k, positions].all():
                    break
                e, h = fields(k)
                current = _frame(e, h, owner._tracking_impedance)
                basis, transform = _orthonormal(current, transformation=True)
                u, singular, vh = np.linalg.svd(basis.conj().T @ previous)
                if singular[-1] <= singular[0] / _CONDITION_LIMIT:
                    break
                transform = transform @ (u @ vh)
                defects = _residuals(solvers[k], group, transform)
                if not np.all(defects <= owner.tracking_config.residual_tolerance):
                    break
                e, h = _mix(e, transform), _mix(h, transform)
                for j, p in enumerate(positions):
                    electric[k][p], magnetic[k][p] = e[j], h[j]
                    owner._degenerate_references[p][k] = True
                previous = current @ transform


def _polarize_resolved_pairs(owner, grid, solvers, modes, electric, magnetic, requested):
    """Apply directions only within certified C4v E doublets."""
    from gprMax.eigenmode_symmetry import _validate_measurement_basis

    pairs = [tuple(block) for record in owner.symmetry_diagnostics
             if record.get('symmetry') == 'c4v'
             for block, irrep in zip(record['blocks'], record.get('irreps', ()))
             if len(block) == 2 and irrep == 'E']
    if not pairs:
        raise ValueError('mode_polarizations requires a certified C4v E pair; '
                         'the detected groups contain no eligible doublet.')
    directions = normalize_polarizations(requested, pairs, owner.normal_axis, owner.invariant_axis,
                                        warn_deprecated=False)
    trial_e, trial_h = [list(row) for row in electric], [list(row) for row in magnetic]
    parents = deepcopy(owner.degenerate_diagnostics)
    records = []
    changed_anchors = set()
    for pair in pairs:
        if pair[0] not in directions:
            continue
        positions = [modes.index(label) for label in pair]
        parent = next(p for p in parents if set(pair).issubset(p['modes']))
        local = [parent['modes'].index(label) for label in pair]
        wanted = np.asarray([directions[label] for label in pair]).T[list(owner.transverse_axes)]
        record = dict(modes=pair, directions=np.asarray([directions[label] for label in pair]), anchors={})
        previous_frame = None
        for k, anchor in enumerate(parent['anchors']):
            if not anchor['active']:
                continue
            e, h = [trial_e[k][p] for p in positions], [trial_h[k][p] for p in positions]
            moments = _moments(owner, grid, e)
            scale = np.asarray([sum(np.sum(abs(f[a])) for a in owner.transverse_axes)
                                for f in e]) * np.prod(grid.dl[list(owner.transverse_axes)])
            condition = np.linalg.cond(moments)
            singular = np.linalg.svd(moments, compute_uv=False)
            if (not np.isfinite(condition) or condition > _CONDITION_LIMIT
                    or singular[-1] <= 1e-12*np.linalg.norm(scale)
                    or np.any(np.linalg.norm(moments, axis=0) <= 1e-12 * scale)):
                raise ValueError(f'mode_polarizations: resolved pair {pair} has zero or ill-conditioned '
                                 'integrated transverse E; use automatic field orientation.')
            transform = np.linalg.solve(moments, wanted)
            ee, hh = _mix(e, transform), _mix(h, transform)
            frame = _frame(ee, hh, float(owner._tracking_impedance))
            overlaps = np.ones(2)
            if previous_frame is not None:
                overlaps = abs(np.sum(previous_frame.conj() * frame, axis=0))**2 / (
                    np.sum(abs(previous_frame)**2, axis=0) * np.sum(abs(frame)**2, axis=0))
                if not np.all(np.isfinite(overlaps)) or np.min(overlaps) < owner.tracking_config.tracking_overlap:
                    raise ValueError('Explicit subgroup polarization requires closer anchors for channel continuity.')
            previous_frame = frame
            norms = np.real(np.diag(_power(owner, grid, ee, hh)))
            if not np.all(np.isfinite(norms)) or np.any(norms <= 0):
                raise ValueError(f'mode_polarizations: resolved pair {pair} has invalid power.')
            transform /= np.sqrt(norms)[None, :]
            ee, hh = _mix(e, transform), _mix(h, transform)
            for j, p in enumerate(positions):
                trial_e[k][p], trial_h[k][p] = ee[j], hh[j]
            rotation = np.eye(len(parent['modes']), dtype=complex)
            rotation[np.ix_(local, local)] = transform
            total = anchor['transform'] @ rotation
            residual = _residuals(solvers[k], parent['modes'], total)
            if not np.all(np.isfinite(residual)) or np.max(residual) > owner.tracking_config.residual_tolerance:
                raise ValueError('Explicit subgroup polarization fails the mixed eigen-residual check.')
            if hasattr(solvers[k], 'mode_tracking_field_operators'):
                check = copy(solvers[k])
                indices = np.asarray(parent['modes']) - 1
                for name in ('Eu', 'Ev', 'Ew', 'Hu', 'Hv', 'Hw'):
                    fields = getattr(check, name).copy()
                    fields[..., indices] = fields[..., indices] @ total
                    setattr(check, name, fields)
                field_residual = np.max(check.tracking_field_residuals(indices))
                if not np.isfinite(field_residual) or field_residual > owner.tracking_config.residual_tolerance:
                    raise ValueError('Explicit subgroup polarization fails the Maxwell residual check.')
            pp = [modes.index(label) for label in parent['modes']]
            power = _power(owner, grid, [trial_e[k][p] for p in pp], [trial_h[k][p] for p in pp])
            anchor.update(transform=total, residual=residual, power_gram=power)
            record['anchors'][k] = dict(transform=transform, moment_condition=condition, channel_overlaps=overlaps)
            changed_anchors.add(k)
        parent['orientation'] = 'explicit_resolved_pairs'
        parent['physical'] = all(label in directions for label in parent['modes'])
        if parent['physical']:
            parent['polarization_directions'] = tuple(directions[label] for label in parent['modes'])
        records.append(record)
    for k in changed_anchors:
        _validate_measurement_basis(owner, grid, trial_e[k], trial_h[k])
    # Publish only when every pair and anchor passes, keeping failed requests atomic.
    for k in range(len(electric)):
        electric[k][:], magnetic[k][:] = trial_e[k], trial_h[k]
    owner.degenerate_diagnostics = parents
    owner.polarization_diagnostics = records


def write_anchor_diagnostics(root, config, requested, adaptive, final, residuals=None, tolerances=None):
    """Common frequency axes and interpolation checks for Yee and DG mode files."""
    for name, values in (
        ("requested_frequencies", requested),
        ("adaptive_frequencies", adaptive),
        ("final_frequencies", final),
    ):
        root.create_dataset(name, data=np.asarray(values, dtype=float)).attrs["Units"] = "Hz"
    if residuals is not None:
        root["midpoint_residuals"] = residuals
        if tolerances is not None:
            root["midpoint_tolerances"] = tolerances
        root.attrs["MidpointResidualTolerance"] = config.midpoint_tolerance
        root.attrs["MidpointRefinementEnabled"] = config.midpoint_refinement


def write_diagnostics(group, owner):
    if getattr(owner, 'polarization_diagnostics', None):
        root = group.create_group('polarization_subspaces')
        root.attrs['TransformationConvention'] = 'final pair fields = symmetry-aligned pair fields @ transform'
        for i, record in enumerate(owner.polarization_diagnostics):
            output = root.create_group(str(i+1))
            output.attrs['ModeIndices'] = record['modes']
            output['requested_directions'] = record['directions']
            for k, values in record['anchors'].items():
                anchor = output.create_group(f'anchor{k}')
                for key, value in values.items():
                    anchor[key] = value
    if getattr(owner, 'separation_diagnostics', None) or getattr(owner, 'separation_attempts', None):
        import json
        root = group.create_group('mode_separation')
        root.attrs['Method'] = 'longitudinal_directional_total_gradient_v1'
        root.attrs['BasisConvention'] = 'Validated separation basis before spatial symmetry certification'
        root.attrs['RejectedTrials'] = json.dumps(getattr(owner, 'separation_attempts', []))
        for i, record in enumerate(getattr(owner, 'separation_diagnostics', ())):
            output = root.create_group(str(i+1))
            output.attrs['ParentModes'] = record['modes']
            output.attrs['Blocks'] = ';'.join(','.join(map(str, b)) for b in record['blocks'])
            output.attrs['ReferenceAnchorIndex'] = record['reference_anchor']
            for k, values in record['anchors'].items():
                anchor = output.create_group(f'anchor{k}')
                for name in ('transform', 'residual', 'power', 'field_residual'):
                    anchor[name] = values[name]
                anchor.attrs['Selection'] = json.dumps(values['separation'], default=lambda x: x.tolist())
    if getattr(owner, 'transport_diagnostics', None) or getattr(owner, 'transport_attempts', None):
        import json
        root = group.create_group('unresolved_transport')
        root.attrs['Method'] = 'block_procrustes_after_separation_and_symmetry_v1'
        root.attrs['RejectedTrials'] = json.dumps(getattr(owner, 'transport_attempts', []))
        for i, record in enumerate(getattr(owner, 'transport_diagnostics', ())):
            output = root.create_group(str(i+1))
            output.attrs['ParentModes'] = record['modes']
            output.attrs['Blocks'] = ';'.join(','.join(map(str, b)) for b in record['blocks'])
            output.attrs['BlockMethods'] = np.asarray(
                ['procrustes' if len(b) > 1 else 'phase' for b in record['blocks']], dtype='S')
            output.attrs['ReferenceAnchorIndex'] = record['reference_anchor']
            for k, values in record['anchors'].items():
                anchor = output.create_group(f'anchor{k}')
                for name in ('transform', 'residual', 'power', 'field_residual'):
                    anchor[name] = values[name]
    detection = getattr(owner, "symmetry_detection", None)
    if detection is not None:
        import json
        root = group.create_group("symmetry_detection")
        root.attrs["Method"] = "native_yee_positioned_subgroups_v2"
        root.attrs["Requested"] = "auto"
        root.attrs["Detected"] = detection['detected']
        root.attrs["Details"] = json.dumps(detection)
        root.attrs["MaterialRelativeTolerance"] = 1e-10
        root.attrs["MaterialAbsoluteTolerance"] = 1e-12
    if getattr(owner, "symmetry_diagnostics", None):
        root = group.create_group("symmetry_subspaces")
        root.attrs["Method"] = "independent_separation_then_symmetry_v4"
        root.attrs['BasisConvention'] = 'Certified symmetry basis before any explicit subgroup polarization'
        for i, record in enumerate(owner.symmetry_diagnostics):
            output = root.create_group(str(i+1))
            output.attrs["ParentModes"] = record['modes']
            output.attrs['Symmetry'] = record.get('symmetry', '')
            output.attrs["Blocks"] = ';'.join(','.join(map(str,b)) for b in record['blocks'])
            output.attrs["Generators"] = np.asarray(record['generators'], dtype='S')
            output.attrs["Irreps"] = np.asarray(record.get('irreps', ()), dtype='S')
            output.attrs['IrrepConvention'] = 'Source-block symmetry content; + denotes combined irreps. Original irreducible basis is stored per anchor.'
            output.attrs["ReferenceAnchorIndex"] = record['reference_anchor']
            for k, values in record['anchors'].items():
                anchor = output.create_group(f"anchor{k}")
                for name in ('transform', 'residual', 'power', 'closure', 'leakage', 'field_residual', 'representations'):
                    anchor[name] = values[name]
                if values.get('irreducible_basis') is not None:
                    ib = anchor.create_group('irreducible_basis')
                    basis = values['irreducible_basis']
                    ib['transform'] = basis['transform']
                    ib.attrs['Irreps'] = np.asarray(basis['irreps'],dtype='S')
                    ib.attrs['Columns'] = ';'.join(','.join(map(str,c)) for c in basis['columns'])
                if values.get('axis_sensitive'):
                    axis = anchor.create_group('axis_sensitive')
                    axis.attrs['Records'] = json.dumps(values['axis_sensitive'],default=lambda x:x.tolist())
                if values.get('longitudinal') is not None:
                    longitudinal = anchor.create_group('longitudinal')
                    record = values['longitudinal']
                    longitudinal.attrs['Applied'] = record['applied']
                    longitudinal.attrs['Reason'] = record['reason']
                    longitudinal['scores'] = record['scores']
                if values.get('orientation'):
                    oriented = anchor.create_group('orientation')
                    oriented.attrs['Method'] = 'electric_moment_then_mirror_parity_v1'
                    oriented.attrs['MirrorConvention'] = 'vector parity under u and v reflection; doublets ordered u-odd then u-even'
                    for j, record in enumerate(values['orientation']):
                        block = oriented.create_group(str(j+1))
                        block.attrs['Method'] = record['method']
                        for name in ('parity', 'parity_residual', 'moment_relative_min', 'channel_overlaps'):
                            block[name] = record[name]
    diagnostics = getattr(owner, "tracking_diagnostics", None)
    if diagnostics is not None:
        root = group.create_group("mode_tracking")
        root.attrs["SchemaVersion"] = int(diagnostics["schema_version"])
        root.attrs["SourceRevision"] = diagnostics["source_revision"]
        root.attrs["Tracking"] = owner.tracking
        root.attrs["Verification"] = owner.verification
        root.attrs["ReferenceAnchorIndex"] = int(diagnostics["reference_anchor"])
        root.attrs["GroupAssignmentPolicy"] = diagnostics.get("group_assignment_policy", "legacy_equal_size")
        root.attrs["VerificationSolveCount"] = int(
            diagnostics.get("verification_solve_count", 0)
        )
        root["candidate_indices"] = diagnostics["candidate_indices"]
        root.attrs["CandidateIndexConvention"] = "post_recovery_solver_slots; see subspace_recovery"
        recovered = diagnostics.get("subspace_recovery", ())
        if recovered:
            recovery_group = root.create_group("subspace_recovery")
            for index, record in enumerate(recovered):
                entry = recovery_group.create_group(str(index))
                for name in ("anchor", "reference_anchor", "overlap", "field_residual_bound"):
                    entry.attrs[name] = record[name]
                for name in ("candidate_indices", "reference_indices", "transform", "residual"):
                    entry[name] = record[name]
        root["tracking_overlaps"] = diagnostics["overlaps"]
        root["combined_residuals"] = diagnostics["residuals"]
        root["eigenpair_residuals"] = diagnostics.get(
            "eigenpair_residuals", diagnostics["residuals"]
        )
        root["field_residuals"] = diagnostics.get(
            "field_residuals", diagnostics["residuals"]
        )
        root["numerical_valid"] = diagnostics["numerical_valid"].astype(np.uint8)
        write_anchor_diagnostics(
            root, owner.tracking_config,
            diagnostics.get("requested_frequencies", ()),
            diagnostics.get("adaptive_frequencies", ()),
            diagnostics.get("final_frequencies", ()),
            diagnostics.get("midpoint_residuals"),
            diagnostics.get("midpoint_tolerances"),
        )
        unresolved = diagnostics.get("unresolved_intervals", ())
        root["unresolved_interval_lower_frequency"] = np.asarray(
            [np.nan if item[0] is None else item[0] for item in unresolved], dtype=float
        )
        root["unresolved_interval_upper_frequency"] = np.asarray(
            [np.nan if item[1] is None else item[1] for item in unresolved], dtype=float
        )
        root["unresolved_interval_modes"] = np.asarray(
            [
                "" if item[2] is None else ",".join(str(mode) for mode in np.atleast_1d(item[2]))
                for item in unresolved
            ],
            dtype="S",
        )
        groups = diagnostics.get("automatic_degenerate_groups", ())
        root.attrs["AutomaticDegenerateGroups"] = ";".join(
            ",".join(str(item) for item in cluster) for cluster in groups
        )
        quality = diagnostics.get("quality", ())
        if quality:
            qgroup = root.create_group("anchor_quality")
            qgroup["frequency"] = [record["frequency"] for record in quality]
            qgroup["mode"] = [record["mode"] for record in quality]
            qgroup["residual"] = [record["residual"] for record in quality]
            qgroup["field_residual"] = [record["field_residual"] for record in quality]
            qgroup["edge_fraction"] = [record["edge_fraction"] for record in quality]
            qgroup["numerical_valid"] = np.asarray(
                [record["numerical_valid"] for record in quality], dtype=np.uint8
            )
            qgroup["confinement"] = np.asarray(
                [record["confinement"] for record in quality], dtype="S"
            )
            qgroup["artifact"] = np.asarray(
                [record["artifact"] for record in quality], dtype="S"
            )
            qgroup["reasons"] = np.asarray(
                [";".join(record["reasons"]) for record in quality], dtype="S"
            )

    if getattr(owner, "degenerate_diagnostics", None):
        root = group.create_group("degenerate_groups")
        for number, record in enumerate(owner.degenerate_diagnostics):
            output = root.create_group(str(number + 1))
            output.attrs["ModeIndices"] = record["modes"]
            output.attrs["PhysicalPolarization"] = record["physical"]
            output.attrs["Orientation"] = record["orientation"]
            output.attrs["ReferenceAnchorIndex"] = record["reference_anchor"]
            output.attrs["TransverseAxes"] = owner.transverse_axes
            output.attrs["TransformationConvention"] = "aligned fields = raw fields @ transform"
            output["subspace_overlaps"] = record["overlaps"]
            if record["physical"]:
                directions = record.get("polarization_directions")
                if directions is None:
                    directions = [owner.mode_polarizations[item] for item in record["modes"]]
                output["polarization_directions"] = directions
                if record["orientation"] in ("explicit", "explicit_resolved_pairs"):
                    output["requested_directions"] = directions
            for k, anchor in enumerate(record["anchors"]):
                row = output.create_group(f"anchor{k}")
                for key, value in anchor.items():
                    row[key] = value


def aligned_plot_solvers(owner, solvers):
    """Plot copies in the authoritative bank basis without altering raw solves."""
    result = [copy(solver) for solver in solvers]
    directions = dict(owner.mode_polarizations) if isinstance(owner.mode_polarizations, dict) else {}
    for record in getattr(owner, 'polarization_diagnostics', ()):
        directions.update(zip(record['modes'], record['directions']))
    for record in owner.degenerate_diagnostics:
        indices = np.asarray(record["modes"]) - 1
        for k, diagnostic in enumerate(record["anchors"]):
            if not diagnostic["active"]:
                continue
            for name in ("Eu", "Ev", "Ew", "Hu", "Hv", "Hw", "Ea", "Ha", "Et", "Ht"):
                field = getattr(solvers[k], name, None)
                if field is None:
                    continue
                destination = np.array(getattr(result[k], name), copy=True)
                destination[..., indices] = field[..., indices] @ diagnostic["transform"]
                setattr(result[k], name, destination)
            result[k].mode_polarizations = directions
    return tuple(result)
