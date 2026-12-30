"""Synchronized equivalent currents on paired, axis-aligned DG faces."""

import numpy as np

from gprMax.ntff.equivalent_currents import EquivalentCurrentPhasors


def _tangents(code):
    """Two positive Cartesian tangent axes for a signed normal ±(axis+1)."""
    u = abs(code) % 3
    v = (u + 1) % 3
    return np.stack((u, v, u + 3, v + 3), axis=-1)


class UpwindTrace:
    """One complex J_u, J_v, M_u, M_v per frequency and physical face node.

    All samples come from a common time plane, independently of the RK or
    local-time-step schedule. Interpolation, quadrature and image completion
    are linear and are deferred until the spectra are needed.
    """

    def __init__(self, op, owners, xyz, normals, basis, pml_nodes):
        if getattr(op, "curved", None) is not None:
            raise ValueError("Upwind NTFF needs affine tetrahedra")
        # Find the vertex opposite the integration face. A box cutting an
        # element interior has no corresponding two-sided numerical trace.
        d = np.einsum("qij,qj->qi", xyz[:, None, :] - op.xyz[owners], normals)
        tol = 256 * np.finfo(float).eps * np.max(abs(op.xyz))
        if np.any((np.abs(d) <= tol).sum(axis=1) != 3) or np.any(d.max(axis=1) <= tol):
            raise ValueError("Upwind NTFF needs a conforming box. Fragment the mesh at its faces.")
        code = (np.argmax(abs(normals), axis=1) + 1) * normals.sum(axis=1).astype(int)
        faces, rows = np.unique(
            np.column_stack((owners, d.argmax(axis=1), code)), axis=0, return_inverse=True
        )
        self.rows = rows.ravel()
        cells, opposite, direction = faces.T
        nodes = op.ref.faces[opposite]
        minus = cells[:, None] * op.n + nodes
        plus = op.plus[cells, opposite]
        if np.any(plus < 0) or np.any(plus >= op.physical_count * op.n):
            raise ValueError("Upwind NTFF requires a physical neighbor across every face")
        outside = np.unique(plus // op.n)
        if np.intersect1d(outside, np.asarray(pml_nodes, int) // op.n).size:
            raise ValueError(
                "An exterior upwind NTFF element enters PML. Partition the PML boundary."
            )
        if np.any(op.medium[outside] != op.medium[cells[0]]) or (
            getattr(op, "bulk", None) is not None and np.any(op.bulk.special[outside])
        ):
            raise ValueError("Both sides of upwind NTFF must be in the same lossless medium")
        self.z = float(op.medium[cells[0], 4])
        self.pairs = np.column_stack(
            (minus.ravel(), plus.ravel(), np.repeat(direction, nodes.shape[1]))
        ).astype(np.int32)
        self.basis = np.take_along_axis(basis, nodes[self.rows], axis=1)
        self.components = _tangents(code)

    def bind(self, fields, bins):
        if hasattr(fields, "gpudata"):
            return _cuda(self.pairs, bins, self.z, fields.dtype)
        minus, plus, code = self.pairs.T
        offsets = _tangents(code)
        left = minus[:, None] * 6 + offsets
        right = plus[:, None] * 6 + offsets
        half_sign = 0.5 * np.sign(code)
        total = np.zeros((bins, len(code), 4), dtype=complex)

        def record(state, weights):
            flat = np.asarray(state).reshape(-1)
            a = flat[left].astype(float, copy=False)
            b = flat[right].astype(float, copy=False)
            # J* = n x {H} - [E_t]/(2 Z), M* = -n x {E} - Z [H_t]/2.
            # [q] means interior minus exterior, and {q} is the mean.
            eu, ev, hu, hv = (a + b).T * half_sign
            de, df, dh, dk = (a - b).T * 0.5
            sample = np.column_stack(
                (-hv - de / self.z, hu - df / self.z, ev - self.z * dh, -eu - self.z * dk)
            )
            for row, weight in zip(total, weights):
                row += weight * sample

        return total, record

    def currents(self, monitor):
        total = monitor.total
        if hasattr(total, "get"):
            total = total.get()
        if not np.isfinite(total).all():
            raise FloatingPointError("Nonfinite DGTD upwind NTFF spectrum")
        nodal = total.reshape(len(total), -1, self.basis.shape[1], 4)
        data = np.zeros((len(total), len(self.rows), 6), dtype=complex)
        q = np.arange(len(self.rows))[:, None]
        for frame, sample in zip(data, nodal):
            frame[q, self.components] = np.einsum("qn,qnc->qc", self.basis, sample[self.rows])
        # Electric and magnetic currents have the same polar/axial parity as E and H.
        data = monitor.images.reflect(data)
        return EquivalentCurrentPhasors(
            monitor.xyz,
            monitor.normals,
            monitor.area,
            np.ascontiguousarray(data[..., :3]),
            np.ascontiguousarray(data[..., 3:]),
        )


def _cuda(pairs, bins, impedance, dtype):
    """Fuse the two gathers, Riemann solve and all four DFT updates on device."""
    import pycuda.gpuarray as ga
    from pycuda.compiler import SourceModule

    batch = 64
    count = len(pairs)
    ids = ga.to_gpu(np.ascontiguousarray(pairs))
    total = ga.zeros((bins, count, 4), np.complex128)
    module = SourceModule(
        r"""
        struct Weights { double2 values[BINS]; };
        __global__ void upwind_dft(const int *pairs, const DG_FIELD *state, double2 *total,
                                   int count, double z, int first, int bins, const Weights w) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count) return;
            const DG_FIELD *a = state + (size_t)6 * pairs[3*i];
            const DG_FIELD *b = state + (size_t)6 * pairs[3*i+1];
            const int code = pairs[3*i+2];
            const double s = code > 0 ? 0.5 : -0.5;
            const int u = abs(code) % 3, v = (u+1) % 3;
            const double eu = a[u], ev = a[v], hu = a[u+3], hv = a[v+3];
            const double fu = b[u], fv = b[v], ku = b[u+3], kv = b[v+3];
            const double sample[4] = {
                -s*(hv+kv) - (0.5/z)*(eu-fu),  s*(hu+ku) - (0.5/z)*(ev-fv),
                 s*(ev+fv) - (0.5*z)*(hu-ku), -s*(eu+fu) - (0.5*z)*(hv-kv)
            };
            for (int j = 0; j < bins; ++j) {
                double2 *out = total + 4*((size_t)(first+j)*count+i);
                const double2 c = w.values[j];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    out[k].x += c.x * sample[k];
                    out[k].y += c.y * sample[k];
                }
            }
        }
        """,
        options=[f"-DBINS={batch}", "-DDG_FIELD=" + ("float" if dtype == np.float32 else "double")],
    )
    kernel = module.get_function("upwind_dft")
    kernel.prepare(f"PPPidii{batch * 16}s")

    def record(state, weights):
        for first in range(0, bins, batch):
            tile = weights[first : first + batch]
            kernel.prepared_call(
                ((count + 255) // 256, 1),
                (256, 1, 1),
                ids.gpudata,
                state.gpudata,
                total.gpudata,
                count,
                impedance,
                first,
                len(tile),
                tile.tobytes(),
            )

    return total, record
