"""Propagating and evanescent modes of a periodic tetrahedral DG half-space.
Adapted from the project’s Stage D oblique.py and planar_interface/bloch.py.
All lengths use the Yee spacing, c=Z=1 and phasors use exp(-i omega t).
"""

from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy.linalg import block_diag, eigh

from gprMax.dgtd.reference import ReferenceTet


def cross(n):
    x, y, z = n
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def adj(x):
    return x.swapaxes(-1, -2).conj()


@lru_cache(None)
def unit_cell(p):
    """Build the centered curl with open x traces and one Bloch cell in y,z."""
    ref = ReferenceTet(p)
    n = ref.count
    nf = ref.triangle.count
    N = 6 * n
    tets = np.array(
        [
            np.vstack((np.zeros(3), np.eye(3)[list(order)].cumsum(0)))
            for order in permutations(range(3))
        ]
    )
    coords = (ref.nodes @ tets).reshape(N, 3)
    I = np.eye(N)
    D = np.zeros((3, N, N))
    Dy = np.zeros_like(D)
    Dz = np.zeros_like(D)
    faces = {}
    external = [[], []]
    for k, t in enumerate(tets):
        idx = slice(k * n, (k + 1) * n)
        inv = np.linalg.inv((t[1:] - t[0]).T)
        D[:, idx, idx] = np.einsum("ij,imn->jmn", inv, ref.derivative)
        for f in range(4):
            tri = np.delete(t, f, axis=0)
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if normal @ (t[f] - tri[0]) > 0:
                normal *= -1
            ids = k * n + ref.faces[f]
            lift = I[:, idx] @ ref.lift[f]
            D[:, idx, idx] -= 0.5 * normal[:, None, None] * (ref.lift[f] @ np.eye(n)[ref.faces[f]])
            shift = tri.min(0)
            key = tuple(sorted(map(tuple, tri - shift)))
            if np.ptp(tri[:, 0]) == 0:
                external[int(tri[0, 0])].append((key, ids))
            else:
                faces.setdefault(key, []).append((shift, ids, lift, normal))
    for pair in faces.values():
        assert len(pair) == 2
        for (s, idx, lift, norm), (t, jdx, _, _) in (pair, pair[::-1]):
            pts = coords[idx] - s
            target = coords[jdx] - t
            nearest = np.linalg.norm(pts[:, None] - target[None, :], axis=2).argmin(axis=1)
            assert np.max(abs(pts - target[nearest])) < 1e-11
            # Both negative translations follow by adjointness.
            phase = int(s[1] - t[1])
            zphase = int(s[2] - t[2])
            assert abs(phase) + abs(zphase) <= 1
            if phase >= 0 and zphase >= 0:
                X = Dy if phase else Dz if zphase else D
                X[:, :, jdx[nearest]] += 0.5 * norm[:, None, None] * lift
    L = np.kron(np.eye(6), np.linalg.cholesky(ref.mass).T)
    Li = np.linalg.inv(L)

    def curl(deriv):
        return sum(np.kron(L @ deriv[i] @ Li, cross(np.eye(3)[i])) for i in range(3))

    C0 = curl(D)
    Cy = curl(Dy)
    Cz = curl(Dz)
    assert np.max(abs(C0 - C0.T)) < 1.0e-10
    # Each square face has two disjoint triangle traces. Whiten their surface mass.
    traces = []
    for side in external:
        ind = np.concatenate([ids for _, ids in sorted(side, key=lambda q: q[0])])
        traces.append(ind)
    left, right = traces
    rlist = []
    for a, b in zip(left.reshape(2, nf), right.reshape(2, nf)):
        inds = np.linalg.norm(coords[a, None, 1:] - coords[None, b, 1:], axis=2).argmin(axis=1)
        rlist.extend(b[inds])
    right = np.array(rlist)
    assert np.max(abs(coords[left, 1:] - coords[right, 1:])) < 1.0e-10
    W = np.kron(np.eye(2), np.linalg.cholesky(ref.triangle.mass).T)
    face = np.kron(W, np.eye(2))
    sel = np.eye(3)[1:]
    T = np.vstack([np.kron(W @ Li[ind], sel) for ind in (left, right)])
    J = np.kron(np.eye(2 * nf), cross([-1, 0, 0])[1:, 1:])
    return C0, Cy, Cz, T, J, face, coords[left, 1:]


def strip(p, phase, zphase):
    C0, Cy, Cz, T, _J, _face, _y = unit_cell(p)
    a = np.exp(1j * phase)
    b = np.exp(1j * zphase)
    C = C0 + a * Cy + a.conjugate() * Cy.T + b * Cz + b.conjugate() * Cz.T
    vals, V = eigh(C, driver="evd", check_finite=False)
    return vals, T @ V


def outgoing(A, B, C, D, tol=2e-11):
    """Cascade adjacent cells until there is no right-port contribution.
    Positive imaginary physical frequency selects the outgoing solution.
    """
    I = np.eye(len(A))
    for i in range(52):
        if max(abs(B).max(), abs(C).max()) < tol:
            return A
        mid = np.linalg.solve(I - A @ D, np.hstack((A @ C, B)))
        X, Y = np.hsplit(mid, 2)
        A, B, C, D = A + B @ X, B @ Y, C @ (C + D @ X), D + C @ (D @ Y)
    raise ArithmeticError("Half-space doubling failed to converge")


def boundary(spec, J, mus):
    """Tangential n x H as a function of imposed boundary E, at fine-cell frequencies."""
    ev, P = spec
    m = len(J)
    I = np.eye(m)
    rot = 0.5 * block_diag(J, -J)
    right = adj(P) @ rot
    V = -1j * block_diag(J, -J)
    E = np.eye(2 * m)
    values = []
    for mu in mus:
        resp = []
        for z in (mu, -mu):
            G = (P * (1 / (z - ev))) @ right
            # Map raw neighbor fields to unit-power wave coordinates.
            # If x=G y then a=y+W x and b=x-W y are incoming and outgoing.
            # A shared face reverses W, so a on one cell equals b on the next.
            W = V if z.imag > 0 else -V
            S = np.linalg.solve(E + G @ W, G - W)
            A, B = S[:m, :m], S[:m, m:]
            C, D = S[m:, :m], S[m:, m:]
            R = outgoing(A, B, C, D)
            resp.append(np.linalg.solve(I - R @ W[:m, :m], R + W[:m, :m]))
        # psi+ = E+iH, psi- = E-iH. Yee supplies E*, while H* = H_D.
        plus, minus = resp
        q = np.linalg.solve(I - plus @ minus, 2 * (plus - plus @ minus))
        other = minus @ (2 * I - q)
        values.append(J @ (q - other) / (2j))
    return np.array(values)


def admittance(p, r, ky, kz, mus):
    _, _, _, T, J, W, yz = unit_cell(p)
    sy, sz = 2 * np.sin(ky / 2), 2 * np.sin(kz / 2)
    norm = np.hypot(sy, sz)
    R = np.array([[sy, -sz], [sz, sy]]) / norm if norm > 0 else np.eye(2)
    # Piecewise-constant parallel, piecewise-linear transverse.
    samples = []
    for j in range(r):
        for l in range(r):
            y, z = ((yz + [j, l]) / r).T
            E = np.zeros((len(J), 2), complex)
            E[::2, 0] = np.exp(0.5j * ky) * (1 + z * np.expm1(1j * kz))
            E[1::2, 1] = np.exp(0.5j * kz) * (1 + y * np.expm1(1j * ky))
            samples.append(W @ E @ R)
    grids = np.indices((r, r)).reshape(2, -1)
    G = np.zeros((len(mus), 2, 2), complex)
    L = np.zeros((2, 2), complex)
    normed = np.zeros((2, 2), complex)
    for m in range(r):
        for n in range(r):
            phase = (ky + 2 * np.pi * m) / r
            zphase = (kz + 2 * np.pi * n) / r
            S = np.einsum(
                "j,jab->ab", np.exp(-1j * np.array([phase, zphase]) @ grids) / r**2, samples
            )
            if np.linalg.norm(S) < 1.0e-13:
                continue
            normed += adj(S) @ S
            U = T[: len(J)].T @ J @ S
            L += r * adj(U) @ U
            if not len(mus):
                continue
            spec = strip(p, phase, zphase)
            G += adj(S) @ boundary(spec, J, mus / r) @ S
    expected = R.T @ np.diag([(2 + np.cos(kz)) / 3, (2 + np.cos(ky)) / 3]) @ R
    np.testing.assert_allclose(normed, expected, atol=2.0e-12, rtol=0)
    assert np.max(abs(L.imag)) < 1.0e-10
    return G, L.real
