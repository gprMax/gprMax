"""Streaming E/H spectra on a Cartesian lattice inside a 3D DGTD domain."""

import numpy as np

from gprMax.user_objects.user_objects import UserObject


class DGTDVolumeDFT(UserObject):
    """Accumulate the raw time integral of the six fields at frequencies in Hz.

    The regular axes include both corners (metres). Samples outside the physical
    tetrahedra or in the PML are masked. Add one request to a standalone domain.
    """

    order = 20
    hash = "#dgtd_volume_dft"

    def __init__(self, p1, p2, shape, frequencies):
        lo, hi = np.asarray((p1, p2), float)
        n = np.asarray(shape)
        freq = np.asarray(frequencies, float)
        if lo.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
            raise ValueError("Volume DFT needs ordered finite 3D corners")
        if n.shape != (3,) or n.dtype.kind not in "iu" or np.any(n < 2):
            raise ValueError("Volume DFT needs at least two grid points per axis")
        if (
            freq.ndim != 1
            or not freq.size
            or not np.isfinite(freq).all()
            or np.any(freq <= 0)
            or np.any(np.diff(freq) <= 0)
        ):
            raise ValueError("Volume DFT needs increasing positive frequencies in Hz")
        super().__init__(p1=tuple(lo), p2=tuple(hi), shape=tuple(n), frequencies=tuple(freq))


class VolumeSpectrum:
    """Apply the spatial basis after the DFT, once per frequency, not at each step."""

    def __init__(self, request, op, dt, pml_nodes):
        from .field_monitors import FieldLocator

        cfg = request.kwargs
        self.dt = dt
        self.freq = np.asarray(cfg["frequencies"])
        if self.freq[-1] >= 0.5 / dt:
            raise ValueError("Volume DFT frequency reaches or exceeds Nyquist")
        self.shape = cfg["shape"]
        self.axes = [np.linspace(a, b, n) for a, b, n in zip(cfg["p1"], cfg["p2"], self.shape)]
        xyz = np.stack(np.meshgrid(*self.axes, indexing="ij"), axis=-1).reshape(-1, 3)
        cells, weights = FieldLocator(op).locate(xyz)
        self.valid = (cells >= 0) & ~np.isin(cells, np.asarray(pml_nodes, int) // op.n)
        if not self.valid.any():
            raise ValueError("Volume DFT contains no samples in the physical mesh outside PML")
        self.weights = weights[self.valid]
        ids, self.owner = np.unique(cells[self.valid], return_inverse=True)
        self.n = op.n
        # Use the same resident scatter/gather kernels as native surface transforms.
        indices = (ids[:, None] * op.n * 6 + np.arange(op.n * 6)).ravel()
        if indices[-1] > np.iinfo(np.int32).max:
            raise ValueError("Volume DFT exceeds the device index range")
        self.indices = indices.astype(np.int32)
        self.total = self.record = None

    def sample(self, state, index):
        if self.total is None:
            if hasattr(state, "gpudata"):
                from .native_ntff import _cuda_surface_dft

                self.total, self.record = _cuda_surface_dft(
                    self.indices, len(self.freq), field_dtype=state.dtype
                )
            elif hasattr(state, "bind_surface_dft"):
                dft = state.bind_surface_dft(self.indices, len(self.freq))
                self.total, self.record = dft.sums, dft.record
            else:
                self.total = np.zeros((len(self.freq), len(self.indices)), complex)
        coeff = self.dt * np.exp(-2j * np.pi * self.freq * (index * self.dt))
        if self.record is None:
            self.total += coeff[:, None] * np.asarray(state).ravel()[self.indices]
        else:
            self.record(state, coeff)

    def write(self, h5, count):
        sums = self.total.get() if hasattr(self.total, "get") else self.total
        if not np.iscomplexobj(sums):
            sums = sums.view(np.complex64)
        if not np.isfinite(sums).all():
            raise FloatingPointError("Nonfinite volume DFT")
        group = h5.create_group("volume_dft")
        group.attrs.update(
            dt_s=self.dt,
            samples=count,
            kernel="dt*exp(-2j*pi*f*t)",
            trace="lowest",
            axes="frequency,x,y,z,component",
        )
        for label, axis in zip("xyz", self.axes):
            group[label + "_m"] = axis
        group["frequency_hz"] = self.freq
        group["valid"] = self.valid.reshape(self.shape)
        for label, offset, unit in (("E", 0, "V s/m"), ("H", 3, "A s/m")):
            ds = group.create_dataset(
                label,
                (len(self.freq), *self.shape, 3),
                dtype=complex,
                compression="gzip",
                shuffle=True,
            )
            ds.attrs["units"] = unit
            for j, values in enumerate(sums.reshape(len(self.freq), -1, self.n, 6)):
                data = np.full((len(self.valid), 3), np.nan, dtype=complex)
                data[self.valid] = np.einsum(
                    "ij,ijk->ik", self.weights, values[self.owner, :, offset : offset + 3]
                )
                ds[j] = data.reshape(*self.shape, 3)
