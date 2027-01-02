"""Bind the affine and curvilinear DG kernels to disjoint element groups."""

from functools import partial

import numpy as np

from .geometry import face_geometry


def _ordered_faces(op):
    """Place the upwind quadrature at identical points on both sides of a face.

    The collapsed triangle rule is not permutation invariant. Use ascending
    vertex IDs on interior faces, retaining local order at dynamic walls.
    """
    c = op.curved
    nodes = np.broadcast_to(op.ref.faces, (len(c.ids), 4, op.nf)).copy()
    plus = op.plus[c.ids].copy()
    geometry = np.concatenate((c.normals, (c.weights * c.surface)[..., None]), axis=-1)
    powers = op.ref.triangle.powers
    lookup = {tuple(p): i for i, p in enumerate(powers)}
    for f in range(4):
        corners = np.delete(op.tets[c.ids], f, axis=1)
        perms = np.argsort(corners, axis=1)
        for perm in np.unique(perms, axis=0):
            if np.array_equal(perm, np.arange(3)):
                continue
            rows = np.flatnonzero((perms == perm).all(axis=1) & (plus[:, f, 0] >= 0))
            local = np.argsort(perm)
            index = [lookup[tuple(p)] for p in powers[:, local]]
            nodes[rows, f] = op.ref.faces[f, index]
            plus[rows, f] = plus[rows, f][:, index]
            for start in range(0, len(rows), 256):
                chunk = rows[start : start + 256]
                _, normal, area = face_geometry(
                    op, c.ids[chunk], np.full(len(chunk), f), c.bary[:, local]
                )
                geometry[chunk, f, :, :3] = normal
                geometry[chunk, f, :, 3] = area * c.weights
    return nodes, plus, geometry


def _lifts(op, ordered=None):
    curved = op.curved
    centered = ordered is None
    n, nf, k = op.n, op.nf, len(curved.ids)
    # Store the receiving node index innermost for coalesced GPU loads.
    shape = (k, 4, nf, n, 3) if centered else (k, 4, curved.nq, n)
    if np.prod(shape) > np.iinfo(np.int32).max:
        raise ValueError("Curved DGTD lift exceeds the device index range")
    result = np.empty(shape)
    for start in range(0, k, 256):
        part = slice(start, start + 256)
        inv = np.linalg.inv(curved.mass[part])
        for f, nodes in enumerate(op.ref.faces):
            if centered:
                lift = curved.trace @ inv[:, nodes]
                area = (curved.weights * curved.surface[part, f])[..., None]
                vector = area * curved.normals[part, f]
                result[part, f] = np.einsum(
                    "qi,kqj,kqc->kijc", curved.trace, lift, vector, optimize=True
                )
            else:
                local = inv[np.arange(len(inv))[:, None], ordered[part, f]]
                result[part, f] = curved.trace @ local
    return result


class MappedMaxwell:
    """Share element tables and flux scratch across clocks and Runge-Kutta stages."""

    def __init__(self, backend, op):
        self.backend, self.op = backend, op
        c = op.curved
        upload = backend.buffer
        self.reference = self.affine_flux = None
        if c is None:
            # Metal uses the same indexed dispatches for a wholly affine mesh.
            self.fused = backend.fused_affine(op)
            if self.fused:
                return
            medium = getattr(op, "face_medium", op.medium)
            self.nodes, self.plus, self.medium, self.wall, self.faces, self.inverse = map(
                upload, (op.ref.faces, op.plus, medium, op.wall, op.faces, op.inverse)
            )
            return
        self.centered = np.all((op.wall[c.ids, :, 0] < 0) | (op.plus[c.ids, :, 0] <= -3))
        self.nq = 0 if self.centered else c.nq
        if max(24 * len(c.ids) * self.nq, 3 * len(c.ids) * op.n**2) > np.iinfo(np.int32).max:
            raise ValueError("Curved DGTD operator exceeds the device index range")
        if len(c.ids) < op.k and hasattr(backend, "tile_tables"):
            tables = backend.tile_tables(op)
            self.nodes, self.plus, self.medium, self.wall, self.faces, self.inverse = (
                tables[key] for key in ("nodes", "plus", "medium", "wall", "geometry", "inverse")
            )
        else:
            self.nodes, self.plus, self.medium, self.wall = map(
                upload, (op.ref.faces, op.plus, op.medium, op.wall)
            )
            if len(c.ids) < op.k:
                self.faces, self.inverse = upload(op.faces), upload(op.inverse)
        self.cells = upload(c.ids)
        self.derivative = upload(c.derivative.transpose(0, 3, 2, 1))
        self.flux = backend.zeros(max(1, len(c.ids) * 24 * self.nq))
        ordered = None
        if self.nq:
            ordered, plus, geometry = _ordered_faces(op)
            self.face_nodes, self.face_plus, self.normal = map(upload, (ordered, plus, geometry))
            self.basis = upload(c.trace)
        self.lift = upload(_lifts(op, ordered))

    def bind(self, fields, trace, rhs, flux, storage, group=None, dt=None, history=None):
        backend, op = self.backend, self.op
        if group is None:
            group = np.arange(op.k, dtype=np.int32)
        if op.curved is None:
            if self.fused:
                return self.fused(group, fields, rhs, trace, storage, dt, history)
            affine, rows = group, ()
        else:
            rows = op.curved.lookup[group]
            affine = group[rows < 0].astype(np.int32, copy=False)
            rows = rows[rows >= 0]
        kernel, upload = backend.ab_kernel, backend.buffer
        params = upload(op.ab_wall_coefficients(dt) if dt is not None else op.wall_coeff)
        past = history if history is not None else (fields,) * 3
        faces, volumes = [], []
        if len(affine):
            ids = upload(affine)
            if flux is None and not op.history_size and hasattr(backend, "tiled_maxwell"):
                faces.append(backend.tiled_maxwell(op, fields, trace, rhs, storage, elements=ids))
            else:
                if flux is None:
                    if self.affine_flux is None:
                        self.affine_flux = backend.zeros(24 * op.k * op.nf)
                    flux = self.affine_flux
                if self.reference is None:
                    derivative, lift = op.ref.derivative, op.ref.lift
                    if getattr(backend, "mapped_affine", False):
                        # Adjacent Metal lanes read adjacent receiving nodes.
                        derivative, lift = derivative.transpose(0, 2, 1), lift.transpose(0, 2, 1)
                    self.reference = upload(derivative), upload(lift)
                prefix = (
                    op.n,
                    op.nf,
                    ids,
                    self.nodes,
                    self.plus,
                    self.faces,
                    self.medium,
                    self.wall,
                    params,
                    fields,
                    trace,
                    flux,
                    *storage,
                )
                if dt is None:
                    faces.append(
                        kernel(
                            "indexed_faces", 4 * len(affine) * op.nf, "ii" + "P" * 12 + "i", *prefix
                        )
                    )
                else:
                    action = kernel(
                        "ab_faces", 4 * len(affine) * op.nf, "ii" + "P" * 15, *prefix, *past
                    )
                    volumes.append(action)
                volumes.append(
                    kernel(
                        "ab_volume",
                        len(affine) * op.n,
                        "ii" + "P" * 8,
                        op.n,
                        op.nf,
                        ids,
                        *self.reference,
                        self.inverse,
                        self.medium,
                        fields,
                        flux,
                        rhs,
                    )
                )
        if len(rows):
            first = (op.n, op.nf, self.nq, upload(rows), self.cells)
            if self.nq:
                faces.append(
                    kernel(
                        "mapped_face",
                        len(rows) * 4 * self.nq,
                        "iii" + "P" * 17 + "i",
                        *first,
                        self.face_nodes,
                        self.face_plus,
                        self.basis,
                        self.normal,
                        self.medium,
                        self.wall,
                        params,
                        fields,
                        trace,
                        self.flux,
                        *storage,
                        *past,
                    )
                )
            volumes.append(
                kernel(
                    "mapped_volume",
                    len(rows) * op.n,
                    "iii" + "P" * 11,
                    *first,
                    self.nodes,
                    self.plus,
                    self.derivative,
                    self.lift,
                    self.medium,
                    fields,
                    trace,
                    self.flux,
                    rhs,
                )
            )

        def evaluate(stage=0):
            for action in faces:
                action(stage)
            if stage != 5:
                for action in volumes:
                    action()

        return evaluate if dt is None else partial(evaluate, 6)


def mapped_maxwell(backend, op, *args, **kwargs):
    if op not in backend._mapped:
        backend._mapped[op] = MappedMaxwell(backend, op)
    return backend._mapped[op].bind(*args, **kwargs)
