"""Scattered-field plane-wave excitation for lossless dielectrics and PEC in vacuum."""

import numpy as np
from scipy.constants import c
from gprMax.user_objects.user_objects import UserObject


class ScatteredRickerPlaneWave(UserObject):
    """Unit-amplitude +x plane wave polarized along z, specified at origin at pulse peak.

    E and H contain the scattered fields throughout the domain. For a lossless
    dielectric the electric-field RHS gains (epsilon_0/epsilon - 1) dE_inc/dt.
    At an illuminated PEC, the scattered electric trace cancels the incident
    tangential field at each face node and Runge–Kutta stage.
    """

    order = 0
    hash = "#dgtd_scattered_ricker"

    def __init__(self, frequency, origin, delay):
        super().__init__(frequency=frequency, origin=origin, delay=delay)
        self.frequency = float(frequency)
        self.origin = np.asarray(origin, dtype=float)
        self.delay = float(delay)
        if (
            self.origin.shape != (3,)
            or not np.isfinite(self.origin).all()
            or not (np.isfinite([self.frequency, self.delay]).all() and self.frequency > 0 and self.delay > 0)
        ):
            raise ValueError("Scattered plane wave requires a finite origin and positive frequency and delay")

    def boundary_trace(self, op, backend, pml):
        """Prescribe minus the incident tangential E on every interior PEC face."""
        elements, faces = np.where(op.plus[:, :, 0] < 0)
        nodes = op.ref.faces[faces]
        xyz = np.matmul(op.ref.nodes[nodes], op.xyz[elements])
        lower, upper = op.xyz.min(axis=(0, 1)), op.xyz.max(axis=(0, 1))
        tol = 1e-10 * max(upper - lower)
        outer = (np.all(abs(xyz - lower) < tol, axis=1) | np.all(abs(xyz - upper) < tol, axis=1)).any(axis=1)
        if outer.all():
            return backend.zeros(1), None
        elements, faces, xyz = elements[~outer], faces[~outer], xyz[~outer]
        if np.any(op.plus[elements, faces] != -1) or np.any(op.wall[elements, faces, 0] != 0):
            raise ValueError("Only PEC interior walls support scattered plane-wave excitation")
        if np.any(xyz < lower + pml.thickness[0] - tol) or np.any(xyz > upper - pml.thickness[1] + tol):
            raise ValueError("The illuminated PEC must lie inside the vacuum PML")
        normals = op.faces[elements, faces, :3]
        # The outward characteristic supplies H*. The imposed E* cancels E_inc,t.
        tangent = normals * normals[:, 2, None] - np.array([0.0, 0.0, 1.0])
        scale = np.repeat(tangent, op.nf, axis=0).ravel()
        arrival = self.delay + (xyz[:, :, 0].ravel() - self.origin[0]) / c
        drive = backend.zeros(scale.size)
        op.plus[elements, faces] = -3 - np.arange(arrival.size).reshape(-1, op.nf)
        op.wall[elements, faces, 0] = -1
        rate = np.pi * self.frequency
        if hasattr(drive, "gpudata"):
            from pycuda.elementwise import ElementwiseKernel

            kernel = ElementwiseKernel(
                "double *drive, const double *arrival, const double *scale, double rate, double t",
                "double u=rate*(t-arrival[i/3]); drive[i]=scale[i]*(1-2*u*u)*exp(-u*u)",
                "pec_scattered_trace",
            )
            arrival, scale = backend.buffer(arrival), backend.buffer(scale)
            return drive, lambda t: kernel(drive, arrival, scale, np.float64(rate), np.float64(t))

        def prescribe(t):
            u = rate * (t - arrival)
            pulse = (1 - 2 * u**2) * np.exp(-u**2)
            drive.reshape(-1, 3)[:] = scale.reshape(-1, 3) * pulse[:, None]

        return drive, prescribe

    def bind(self, op, rhs, eps0, mu0, pml):
        if getattr(op, "bulk", None) is not None and np.any(op.bulk.special):
            raise ValueError("Use a DGTD TF/SF plane wave for anisotropic or dispersive scatterers")
        if np.any(op.medium[:, 2:4]) or not np.allclose(mu0 * op.medium[:, 1], 1, rtol=1e-10):
            raise ValueError("The scattered dielectric drive requires lossless, nonmagnetic media")
        contrast = eps0 * op.medium[:, 0] - 1
        if np.any(np.abs(contrast[pml.node_ids // op.n]) > 1e-12):
            raise ValueError("Scattering material must lie inside the vacuum PML")
        active = np.flatnonzero(abs(contrast) > 1e-12)
        if not len(active):
            return lambda t: None
        x = np.einsum("nv,kv->kn", op.ref.nodes, op.xyz[active, :, 0])
        arrival = (self.delay + (x - self.origin[0]) / c).ravel()
        scale = np.repeat(contrast[active], op.n)
        ids = ((active[:, None] * op.n + np.arange(op.n)) * 6 + 2).ravel().astype(np.int32)
        rate = np.pi * self.frequency
        if hasattr(rhs, "gpudata"):
            import pycuda.gpuarray as ga
            from pycuda.elementwise import ElementwiseKernel

            kernel = ElementwiseKernel(
                "const int *ids, const double *arrival, const double *scale, double *rhs, double rate, double t",
                "double u=rate*(t-arrival[i]); rhs[ids[i]]+=scale[i]*2*rate*u*(2*u*u-3)*exp(-u*u)",
                "dielectric_contrast_ricker",
            )
            ids, arrival, scale = (ga.to_gpu(np.ascontiguousarray(a)) for a in (ids, arrival, scale))
            return lambda t: kernel(ids, arrival, scale, rhs, np.float64(rate), np.float64(t))

        def apply(t):
            u = rate * (t - arrival)
            rhs[ids] += scale * 2 * rate * u * (2 * u * u - 3) * np.exp(-u * u)

        return apply
