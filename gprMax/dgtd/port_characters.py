"""Identify FEM port channels by the action of planar rotations and mirrors."""

import numpy as np
from scipy.linalg import schur
from scipy.optimize import linear_sum_assignment


def _field_action(fem, frame, ids, change, generator, tolerance, polarization):
    """Fit a generator on the channel span and verify full-vector closure.

    Electric fields are polar vectors. Magnetic fields are axial vectors, so
    reflection reverses the sign of their entire transformed vector.
    """
    matrix = generator[0]
    originals, images = [], []
    for transverse, axial, sign in (
        (frame.electric, frame.longitudinal_e, 1),
        (frame.magnetic, frame.longitudinal_h, np.linalg.det(matrix)),
    ):
        field = np.concatenate((transverse[ids], axial[ids]), axis=-1)
        sampled = fem.symmetry.sample_fields(fem, generator, field)
        if sampled is None:
            if polarization is not None:
                raise ValueError("DGTD mode_polarizations could not sample the transformed fields")
            return None
        original, moved = sampled
        original = original.reshape(len(ids), -1).T @ change
        moved[..., :2] = moved[..., :2] @ matrix.T
        moved = sign * (moved.reshape(len(ids), -1).T @ change)
        scale = np.linalg.norm(original)
        if scale:
            originals.append(original / scale)
            images.append(moved / scale)
    source, target = np.vstack(originals), np.vstack(images)
    if polarization is not None:
        # In the requested basis P, the full Maxwell fields must transform
        # by P^-1 R P for each generator R of the transverse vector action.
        expected = np.linalg.solve(polarization, matrix @ polarization)
        limit = tolerance
        group = frame.aperture_group
        if group.mirror is not None and generator[1] is None:
            # A physical Cnv doublet may be split by a nonmatching mesh.
            # Use the harmonic search's angular separation bound here too.
            limit = group.harmonic_tolerance(1)
        if np.linalg.norm(target - source @ expected) > limit:
            labels = [j + 1 for j in ids]
            raise ValueError(
                f"DGTD mode_polarizations requires the electric and magnetic fields of "
                f"modes {labels} to transform as a transverse vector under {group.name}"
            )
    action, _, rank, _ = np.linalg.lstsq(source, target, rcond=1e-10)
    if rank != len(ids) or np.linalg.norm(target - source @ action) > tolerance:
        return None
    if np.linalg.norm(action.conj().T @ action - np.eye(len(ids))) > tolerance:
        return None
    return action


def _rotation_sectors(action, n, with_mirror, size, tolerance):
    """Combine conjugate characters into one angular sector for Cnv."""
    identity = np.eye(size, dtype=complex)
    if action is not None:
        triangular, columns = schur(action, output="complex")
        values = triangular.diagonal()
        indices = np.rint(np.angle(values) * n / (2 * np.pi)).astype(int) % n
        roots = np.exp(2j * np.pi * indices / n)
        if np.linalg.norm(triangular - np.diag(roots)) <= tolerance:
            if with_mirror:
                indices = np.minimum(indices, (-indices) % n)
            return [(k, columns[:, indices == k]) for k in np.unique(indices)]
    return [(-1, identity)]


def _sectors(fem, frame, ids, change, tolerance, polarization):
    group = frame.aperture_group
    mirror = rotation = None
    if group.mirror is not None:
        mirror = _field_action(fem, frame, ids, change, group.mirror, tolerance, polarization)
    if group.turn is not None:
        rotation = _field_action(fem, frame, ids, change, group.turn, tolerance, polarization)
    for index, block in _rotation_sectors(
        rotation, group.order, group.mirror is not None, len(ids), tolerance
    ):
        if mirror is not None:
            reduced = block.conj().T @ mirror @ block
            values, vectors = np.linalg.eigh((reduced + reduced.conj().T) / 2)
            signs = np.sign(values).astype(int)
            columns = block @ vectors
            if np.linalg.norm(mirror @ columns - columns * signs) <= tolerance:
                for sign in (1, -1):
                    if np.any(signs == sign):
                        yield index, sign, columns[:, signs == sign]
                continue
        yield index, 0, block


def channel_characters(fem, frame, ids, change, *, orient, continuing, tolerance, polarization=None):
    """Certify angular index and mirror parity, optionally orienting a repeated root.

    The input basis already fixes power, phase and continuity. Project it into
    each distinct symmetry sector, retaining that gauge within equivalent copies.
    """
    size = len(ids)
    angular = np.full(size, -1)
    parity = np.zeros(size, dtype=np.int8)
    if frame.aperture_group.name in ("none", "C1"):
        return change, angular, parity
    tolerance = min(tolerance, 1e-7)
    sectors = list(_sectors(fem, frame, ids, change, tolerance, polarization))
    if not orient:
        # A superposition of opposite parities can still have a definite
        # angular index. Verify each label independently for every channel.
        for key, labels in ((0, angular), (1, parity)):
            for value in {sector[key] for sector in sectors}:
                blocks = [sector[2] for sector in sectors if sector[key] == value]
                basis = np.column_stack(blocks)
                defect = np.linalg.norm(np.eye(size) - basis @ basis.conj().T, axis=0)
                labels[defect < tolerance] = value
        return change, angular, parity

    columns = []
    for index, sign, block in sectors:
        if block.shape[1] == size:
            angular[:], parity[:] = index, sign
            return change, angular, parity
        projected = block @ block.conj().T
        for _ in range(block.shape[1]):
            norms = np.linalg.norm(projected, axis=0)
            pivot = np.flatnonzero(norms > norms.max() * (1 - 1e-10))[0]
            column = projected[:, pivot] / norms[pivot]
            angular[len(columns)], parity[len(columns)] = index, sign
            columns.append(column)
            projected -= np.outer(column, column.conj())
    transform = np.column_stack(columns)
    if continuing:
        rows, perm = linear_sum_assignment(-(abs(transform) ** 2))
        transform = transform[:, perm]
        angular, parity = angular[perm], parity[perm]
        diagonal = transform[rows, rows]
        phase = np.ones(size, complex)
        nonzero = abs(diagonal) > tolerance
        phase[nonzero] = diagonal[nonzero].conj() / abs(diagonal[nonzero])
        transform *= phase
    change = change @ transform
    return change, angular, parity
