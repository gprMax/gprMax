"""Frequency-local projection of Yee modes for launch and observation."""

from copy import copy
from dataclasses import dataclass

import numpy as np

from .eigenmode_ritz import UnresolvedSubspace, mode_blocks, orientation, project
from .eigenmode_tracking import _frame, _mix, _power
from .fdfd_eigenmode_solver.residuals import eigenpair_residuals


@dataclass
class Profile:
    electric: list
    magnetic: list
    neff: complex
    operator_neff: complex
    active: bool
    residual: float


def _reconstruct(solver, operators, lower, upper, ids):
    """Use the native squared operator index, including the Yee time symbol."""
    vector = hasattr(solver, "free_euv_mask")
    if vector:
        fields, matrix = operators
        free = solver.free_euv_mask
    else:
        operator, free, inverse = operators
        matrix = operator[free, :][:, free]
    # Predict the squared axial wavenumber in the Yee time symbol.
    ka, kb = lower.operator_k0**2, upper.operator_k0**2
    s = (solver.operator_k0**2 - ka) / (kb - ka)
    pred = ((1 - s) * lower.eigenvalues[ids] * ka
            + s * upper.eigenvalues[ids] * kb) / solver.operator_k0**2
    values, columns = project(matrix, None, lower.eigenvectors[free][:, ids],
                              upper.eigenvectors[free][:, ids], pred)
    if vector:
        solver._reconstruct(fields, matrix, values, columns)
        field_defect = solver._field_residuals(
            (solver.Eu, solver.Ev, solver.Ew, solver.Hu, solver.Hv, solver.Hw),
            solver.operator_neff, fields,
        )
    else:
        expanded = np.zeros((len(free), len(ids)), complex)
        expanded[free] = columns
        solver._reconstruct(operator, free, inverse, values, expanded)
        fields = ((solver.Ea, solver.Ht, solver.Hw) if solver.polarization == "TM"
                  else (solver.Ha, solver.Et, solver.Ew))
        return solver._field_residuals(fields, solver.operator_neff, operators)
    return np.maximum(eigenpair_residuals(matrix, columns, values), field_defect)


def _aligned(owner, grid, solver, ids, interval, t):
    """Transport the phase and polarization of the actual endpoint channels."""
    e, h, _ = zip(*(owner._fields_from_solver_mode(solver, i+1) for i in range(len(ids))))
    z = owner._tracking_impedance
    def endpoint(k):
        return _frame([owner._ritz_e[k][i] for i in ids], [owner._ritz_h[k][i] for i in ids], z)

    current = _frame(e, h, z)
    lo, hi = endpoint(interval), endpoint(interval+1)
    # A change of basis inside a repeated eigenspace preserves the solution.
    # Distinct roots must retain their native fields and propagation constants.
    roots = solver.eigenvalues
    repeated = np.max(abs(roots - roots[0])) <= 1e-10 * max(1., max(abs(roots)))
    if len(ids) > 1 and repeated and np.all(solver.power_valid):
        values, axes = np.linalg.eigh(_power(owner, grid, e, h))
        if values[0] <= values[-1] * 1e-12:
            raise UnresolvedSubspace("Projected Yee modes have singular power overlap")
        unit = (axes / np.sqrt(values)) @ axes.conj().T
        change = unit @ orientation(current @ unit, lo, hi, t)
    elif len(ids) > 1 and repeated and not solver.power_valid.any():
        unit, s, vh = np.linalg.svd(current, full_matrices=False)
        if s[-1] <= s[0] * 1e-12:
            raise UnresolvedSubspace("Projected evanescent Yee modes lost rank")
        change = (vh.conj().T / s) @ orientation(unit, lo, hi, t)
    else:
        change = np.diag([orientation(current[:, [j]], lo[:, [j]], hi[:, [j]], t)[0, 0]
                          for j in range(len(ids))])
    return _mix(e, change), _mix(h, change)


def profiles(owner, grid, frequency, positions):
    """Return projected fields only in intervals with two tracked references."""
    if getattr(owner, "_ritz_e", None) is None:
        return {}
    hz = owner.port_anchor_frequencies
    i = np.searchsorted(hz, frequency) - 1
    if i < 0 or i+1 >= len(hz) or frequency == hz[i+1]:
        return {}
    valid = owner.port_anchor_mode_reference_valid
    active = {owner._ritz_indices[p]-1: p for p in positions if valid[i:i+2, p].all()}
    if not active:
        return {}
    trial = copy(owner)
    trial.frequency = frequency
    trial._extract_frequency_dependent_materials(grid)
    solver = (trial._create_3d_mode_solver(grid) if owner.invariant_axis is None
              else trial._create_2d_mode_solver(grid))
    solver.mode_index = 0
    solver.calculate_diagnostics = False
    operators = solver._assemble_mode_operators()
    t = (frequency - hz[i]) / (hz[i+1] - hz[i])
    lower, upper = owner.port_mode_solvers[i:i+2]
    groups = [np.asarray(group) - 1 for group in owner.degenerate]
    result = {}
    for ids in mode_blocks(active, groups):
        residual = _reconstruct(solver, operators, lower, upper, ids)
        electric, magnetic = _aligned(owner, grid, solver, ids, i, t)
        for j, mode in enumerate(ids):
            if mode in active:
                result[active[mode]] = Profile(electric[j], magnetic[j], solver.complex_neff[j],
                                                solver.operator_neff[j], solver.power_valid[j],
                                                float(np.max(residual)))
    return result


def interval_errors(owner, grid, frequencies):
    """Test the full equations at midpoints and at predicted cutoff transitions."""
    errors = np.full(len(frequencies)-1, np.nan)
    solvers = owner.port_mode_solvers
    indices = np.asarray(owner._ritz_indices)-1
    for i, (lo, hi) in enumerate(zip(frequencies, frequencies[1:])):
        a, b = solvers[i:i+2]
        points = {(lo + hi) / 2}
        for mode in indices:
            x = a.eigenvalues[mode] * a.operator_k0**2
            d = b.eigenvalues[mode] * b.operator_k0**2 - x
            if d != 0:
                t = -np.real(x.conjugate() * d) / abs(d)**2
                if 0 < t < 1:
                    if a.fdtd_dt is None:
                        points.add(np.sqrt((1-t) * lo**2 + t * hi**2))
                    else:
                        k = np.sqrt((1-t) * a.operator_k0**2 + t * b.operator_k0**2)
                        points.add(np.arcsin(min(1., k * a.c * a.fdtd_dt / 2)) / (np.pi * a.fdtd_dt))
        try:
            errors[i] = max((p.residual for f in points
                             for p in profiles(owner, grid, f, range(len(indices))).values()),
                            default=np.nan)
        except UnresolvedSubspace:
            errors[i] = np.inf
    return errors


def launch_basis(owner, grid, bins, position, weights, neff, operator_neff):
    """Factor the projected FFT profiles into a small spatial basis.

    Streaming reorthogonalization avoids storing an aperture per FFT bin.
    The existing CPU and GPU time-stepping kernels take the resulting real
    and imaginary spatial fields and their inverse-transformed coefficients.
    """
    z = owner._tracking_impedance
    shapes = [v.shape for v in (*owner.anchor_modal_e[0], *owner.anchor_modal_h[0])]
    breaks = np.cumsum([np.prod(shape) for shape in shapes])[:-1]
    basis, rows = [], []

    def encode(e, h):
        v = _frame([e], [h], z)[:, 0]
        scale = np.linalg.norm(v)
        coef = np.zeros(len(basis), complex)
        for _ in range(2):
            for j, u in enumerate(basis):
                correction = np.vdot(u, v)
                v -= correction * u
                coef[j] += correction
        length = np.linalg.norm(v)
        if length > 1e-11 * scale:
            basis.append(v / length)
            rows.append(np.zeros(len(bins), complex))
            coef = np.append(coef, length)
        return coef

    # Preserve the endpoint profiles outside the tracked range.
    for j, (e, h) in enumerate(zip(owner.anchor_modal_e, owner.anchor_modal_h)):
        for row, value in zip(rows, encode(e, h)):
            row += value * weights[j]
    valid = owner.port_anchor_mode_reference_valid[:, position]
    anchors = np.asarray(owner.port_anchor_frequencies)
    reactive = np.zeros(len(bins), dtype=bool)
    for k in np.flatnonzero((bins >= anchors[0]) & (bins <= anchors[-1])):
        i = np.searchsorted(anchors, bins[k])
        if anchors[i] == bins[k]:
            if not valid[i] or owner.port_anchor_mode_valid[i, position]:
                continue
            # The source's power bank omits evanescent anchors. Use the
            # tracked reference itself when an FFT bin coincides with one.
            e, h = owner.port_anchor_e[i][position], owner.port_anchor_h[i][position]
            neff[k] = owner.port_anchor_neff[i, position]
            operator_neff[k] = owner.port_anchor_operator_neff[i, position]
            reactive[k] = True
        else:
            if not valid[i-1:i+1].all():
                continue
            field = profiles(owner, grid, bins[k], [position])[position]
            e, h = field.electric, field.magnetic
            neff[k] = field.neff
            operator_neff[k] = field.operator_neff
            reactive[k] = not field.active
        for row, value in zip(rows, encode(e, h)):
            row[k] = value

    electric, magnetic = [], []
    for u in basis:
        fields = [x.reshape(shape) for x, shape in zip(np.split(u, breaks), shapes)]
        electric.append(fields[:3])
        magnetic.append([x / z for x in fields[3:]])
    return electric, magnetic, np.asarray(rows), reactive
