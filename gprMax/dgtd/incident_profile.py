"""Causal plane-wave illumination of a stratified isotropic background.

Compute the incident field on the actual TF/SF traces. Laplace-domain
propagation uses only decaying exponentials, including in a lossy slab.
The first and last media extend to infinity. The prescribed waveform is
the incoming electric wave at the upstream end of the box.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

from .bulk import pole_matrices


def _slabs(bulk, cells, positions):
    """Recover the common 1D profile on both sides of a closed mesh cut."""
    lo, hi = positions.min(), positions.max()
    span = hi - lo
    if span <= 0:
        raise ValueError("Degenerate DGTD illumination profile")
    bounds = np.column_stack((positions.min(axis=1), positions.max(axis=1)))
    levels, indices = np.unique(np.round((bounds - lo) / span, 10), return_inverse=True)
    i, j = indices.reshape(-1, 2).T
    ids = bulk.law_ids[cells]
    active = np.full(len(levels) - 1, -1, int)
    materials = {}
    for law in np.unique(ids):
        mask = ids == law
        material = bulk.materials[bulk.groups[cells[mask][0]]]
        if material.directional_materials is not None or getattr(material, "inclusive_w", None):
            raise ValueError("DGTD TF/SF illumination needs isotropic bulk materials")
        materials[law] = material
        count = np.bincount(i[mask], minlength=len(levels)) - np.bincount(
            j[mask], minlength=len(levels)
        )
        here = count.cumsum()[:-1] > 0
        if np.any(active[here] != -1):
            raise ValueError(
                "TF/SF traces disagree on the incident material profile along propagation"
            )
        active[here] = law
    # End caps have zero projected width, but must agree with the side faces.
    if (
        np.any(active < 0)
        or np.any(ids[j == 0] != active[0])
        or np.any(ids[i == len(levels) - 1] != active[-1])
    ):
        raise ValueError("Inconsistent DGTD TF/SF end-cap material")
    first = np.r_[0, 1 + np.flatnonzero(active[:-1] != active[1:])]
    return lo + np.r_[levels[first], 1.0] * span, [materials[key] for key in active[first]]


def _propagation(material, s, eps0, mu0):
    """Return wave impedance and propagation constant for exp(s t)."""
    relative = np.ones_like(s)
    for a, b, c, d, e, f in pole_matrices(material):
        relative += ((s - f) * a + c * d) / ((s - b) * (s - f) - c * e)
    electric = s * (eps0 * material.er) * relative + material.se
    magnetic = s * (mu0 * material.mr) + material.sm
    z = np.sqrt(magnetic / electric)
    return z, magnetic / z


def _coefficients(media, lengths, s, eps0, mu0, slowness):
    """Recurse from the matched exit to include all multiple reflections."""
    z, gamma = (np.array(rows) for rows in zip(*(_propagation(m, s, eps0, mu0) for m in media)))
    phase = np.exp(-gamma * lengths[:, None])
    # Factor out the first-arrival travel time on the direct path. This
    # keeps fractional delays out of the FFT of a gated waveform.
    residual = gamma - slowness[:, None] * s
    r = np.zeros_like(z)
    a = np.ones_like(z)
    for k in reversed(range(len(media) - 1)):
        local = (z[k + 1] - z[k]) / (z[k + 1] + z[k])
        echo = r[k + 1] * phase[k + 1] ** 2
        denom = 1 + local * echo
        r[k] = (local + echo) / denom
        a[k + 1] = np.exp(-residual[k] * lengths[k]) * (1 + local) / denom
    return z, gamma, residual, r, np.cumprod(a, axis=0)


class IncidentProfile:
    """Tabulate independent tangential E and H histories at distinct depths."""

    def __init__(self, wave, bulk, cells, projection):
        cuts, media = _slabs(bulk, np.asarray(cells), projection)
        self.cuts = cuts
        span = cuts[-1] - cuts[0]
        depth, self.indices = np.unique(
            np.round((projection - cuts[0]) / span, 12), return_inverse=True
        )
        self.indices = self.indices.reshape(projection.shape)
        depth = cuts[0] + depth * span
        self.dt = wave.dt
        if wave.stop - wave.start < self.dt * (1 - 1e-12):
            raise ValueError(
                "A profiled DGTD incident gate must span at least one waveform sample interval"
            )
        n = len(wave.table)
        # Exponential window suppresses FFT wraparound by exp(-16) per
        # period. Extra padding keeps the inverse window well conditioned.
        size = next_fast_len(4 * n, real=True)
        times = np.arange(n) * self.dt
        sigma = 16.0 / (size * self.dt)
        s = sigma + 2j * np.pi * rfftfreq(size, self.dt)
        window = np.exp(-sigma * times)
        source = rfft(np.where(times <= wave.stop - wave.start, wave.table, 0.0) * window, n=size)
        lengths = np.diff(cuts)
        slowness = np.sqrt([bulk.eps0 * bulk.mu0 * m.er * m.mr for m in media])
        z, gamma, residual, reflection, drive = _coefficients(
            media, lengths, s, bulk.eps0, bulk.mu0, slowness
        )
        self.trace = np.empty((n, len(depth), 2))
        # Transform bounded batches of observation depths, independent of
        # how many triangles meet at each field point.
        batch = max(1, 2**18 // len(s))
        slabs = np.searchsorted(cuts[1:-1], depth)
        entry = wave.start + np.r_[0.0, np.cumsum(slowness * lengths)]
        self.arrival = entry[slabs] + slowness[slabs] * (depth - cuts[slabs])
        self.rows = np.arange(len(depth))
        for k in range(len(media)):
            ids = np.flatnonzero(slabs == k)
            for start in range(0, len(ids), batch):
                subset = ids[start : start + batch]
                x = (depth[subset] - cuts[k])[:, None]
                forward = drive[k] * source * np.exp(-residual[k] * x)
                backward = forward * reflection[k] * np.exp(-2 * gamma[k] * (lengths[k] - x))
                for component, values in enumerate(
                    (forward + backward, (forward - backward) / z[k])
                ):
                    self.trace[:, subset, component] = (
                        irfft(values, n=size)[:, :n].T / window[:, None]
                    )
        if not np.isfinite(self.trace).all():
            raise ValueError("Nonfinite DGTD incident profile")

    def drive_end(self, threshold):
        """Conservative stop time including the travel time to the last trace."""
        peak = np.max(np.abs(self.trace), axis=(1, 2))
        significant = np.flatnonzero(peak > threshold * peak.max())
        return self.arrival.max() + self.dt * significant[-1] if len(significant) else 0.0

    def sample(self, time, step=0.0):
        """Interpolate the two traces, integrating each linear piece for Verlet."""
        x = (time - self.arrival) / self.dt
        limit = len(self.trace) - 1
        i = np.floor(x).astype(np.intp)
        if not step:
            j = np.clip(i, 0, limit - 1)
            left = self.trace[j, self.rows]
            values = left + (x - j)[:, None] * (self.trace[j + 1, self.rows] - left)
            values[(x < 0) | (x > limit)] = 0
            return values
        end = x + step / self.dt
        total = np.zeros_like(self.trace[0])
        for delta in range(1 + int(np.ceil(step / self.dt))):
            j = i + delta
            rows = self.rows[(j >= 0) & (j < limit) & (end > j)]
            j = j[rows]
            a, b = np.maximum(x[rows] - j, 0.0), np.minimum(end[rows] - j, 1.0)
            left = self.trace[j, rows]
            total[rows] += (b - a)[:, None] * (
                left + (0.5 * (a + b))[:, None] * (self.trace[j + 1, rows] - left)
            )
        return total * (self.dt / step)


def bind_volume_profile(
    wave, op, backend, rhs, k, sign, xyz, lift, normal, et, nh, penalty, *, layout=None
):
    """Lift the two independent incident amplitudes with the local face impedance."""
    from scipy.sparse import coo_matrix

    profile = wave.profile = IncidentProfile(wave, op.bulk, k, (xyz - wave.origin) @ wave.direction)
    ie, im, _, _, z = op.medium[k].T[:, :, None]
    electric = np.column_stack((ie * penalty * et / z, -im * np.cross(normal, et)))
    magnetic = np.column_stack((ie * nh, -im * z * penalty * np.cross(normal, nh)))
    coeff = 0.5 * sign[:, None, None] * np.stack((electric, magnetic), axis=-1)
    values = lift[:, :, None, :, None] * coeff[:, None, :, None, :]
    ids, local = np.unique(k, return_inverse=True)
    rows = local[:, None, None] * op.n * 6 + np.arange(op.n * 6).reshape(1, op.n, 6)
    columns = 2 * profile.indices[:, None, None, :, None] + np.arange(2)
    matrix = coo_matrix(
        (
            values.ravel(),
            (
                np.broadcast_to(rows[..., None, None], values.shape).ravel(),
                np.broadcast_to(columns, values.shape).ravel(),
            ),
        ),
        shape=(len(ids) * op.n * 6, profile.trace[0].size),
    ).tocsr()
    matrix.eliminate_zeros()
    starts = ids * op.n if layout is None else layout.starts(ids)
    dofs = (starts[:, None] * 6 + np.arange(op.n * 6)).astype(np.int32).ravel()
    if isinstance(rhs, np.ndarray):

        def stage(t, step=0.0):
            rhs[dofs] += matrix @ profile.sample(t, step).ravel()
    elif hasattr(rhs, "gpudata"):
        from pycuda.elementwise import ElementwiseKernel

        samples, correction = backend.zeros(matrix.shape[1]), backend.zeros(len(dofs))
        project = backend.matrix(matrix, samples, correction)
        indices = backend.gpuarray.to_gpu(dofs)
        add = ElementwiseKernel(
            "const int *ids, const double *v, double *out",
            "out[ids[i]]+=v[i]",
            "dgtd_profile_lift",
        )

        def stage(t, step=0.0):
            samples.set(profile.sample(t, step).ravel())
            project()
            add(indices, correction, rhs)
    else:
        from .plane_wave import _metal_incident

        return _metal_incident(backend, wave, None, matrix, dofs, rhs)
    return stage
