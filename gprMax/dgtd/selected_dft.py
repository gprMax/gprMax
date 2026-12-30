"""Streaming Fourier integrals over selected entries of a native DG state."""

import numpy as np


class SelectedDFT:
    """Keep the selected sums on the same device as the evolving fields."""

    def __init__(self, indices, frequencies, dt):
        self.indices = indices
        self.frequencies = np.asarray(frequencies, dtype=float)
        self.dt = dt
        self.total = self.record = None

    def _bind(self, state):
        bins = len(self.frequencies)
        if self.indices.size and hasattr(state, "bind_surface_dft"):
            self.backend = "Metal"
            spectrum = state.bind_surface_dft(self.indices, bins)
            self.total, self.record = spectrum.sums, spectrum.record
        elif self.indices.size and hasattr(state, "gpudata"):
            from .native_ntff import _cuda_surface_dft

            self.backend = "CUDA"
            self.total, self.record = _cuda_surface_dft(self.indices, bins, field_dtype=state.dtype)
        else:
            self.backend = "CPU"
            self.total = np.zeros((bins, len(self.indices)), complex)

    def sample(self, state, index, window=1.0):
        if self.total is None:
            self._bind(state)
        if not self.indices.size:
            return
        phase = np.exp(-2j * np.pi * self.frequencies * (index * self.dt))
        coeff = self.dt * window * phase
        if self.record is None:
            self.total += coeff[:, None] * np.asarray(state).ravel()[self.indices]
        else:
            self.record(state, coeff)

    def read(self):
        values = self.total.get() if hasattr(self.total, "get") else self.total
        if not np.iscomplexobj(values):  # Interleaved single-precision Metal storage.
            values = values.view(np.complex64)
        return values
