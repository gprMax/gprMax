"""Reuse the accumulated Yee port DFTs for transient convergence checks."""

import numpy as np

from . import config


def _tangential_norm(source, envelopes, real, imag):
    """Measure the drive after combining the anchor profiles and quadratures."""
    # The interpolated bases can have long, cancelling temporal tails. A
    # thin QR keeps those cancellations accurate without materialising the
    # whole aperture at every step. Rows follow the (anchor, I/Q) order.
    coefficients = envelopes.reshape(-1, envelopes.shape[-1])
    magnitude = np.zeros(envelopes.shape[-1])
    for axis in range(3):
        if axis == source.normal_axis:
            continue
        profiles = np.asarray(
            [fields[axis].ravel() for pair in zip(real, imag) for fields in pair], dtype=float
        )
        basis = np.linalg.qr(profiles.T, mode="r")
        magnitude = np.hypot(magnitude, np.linalg.norm(basis @ coefficients, axis=0))
    return magnitude


def _drive_end(source, grid, tolerance):
    """Last significant injection, including modal phase, delay and staggering."""
    times = np.arange(grid.iterations) * grid.dt

    def last(values):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite eigenmode excitation in convergence check")
        active = np.flatnonzero(values > tolerance * values.max(initial=0))
        return times[active[-1]] if active.size else 0.0

    if source.broadband_e_envelopes is not None:
        # Both broadband updates test the integer-step time. Actual temporal
        # bases already contain the delays, phases and half-step correction.
        active = (source.start <= times) & (times <= source.stop)
        electric = _tangential_norm(
            source, source.broadband_e_envelopes, source.broadband_modal_e_real,
            source.broadband_modal_e_imag,
        )
        magnetic = _tangential_norm(
            source, source.broadband_h_envelopes, source.broadband_modal_h_real,
            source.broadband_modal_h_imag,
        )
        return max(last(np.where(active, electric, 0)), last(np.where(active, magnetic, 0)))

    def samples(offset):
        return np.fromiter(
            (
                abs(source._waveform_value(t, grid)) if source._source_is_active(t) else 0.0
                for t in times + offset
            ),
            dtype=float,
            count=times.size,
        )

    return max(last(samples(0)), last(samples(source._magnetic_modal_time_offset(grid))))


def _modal_reference(grid):
    """Match the single-drive normalization used for a Yee scattering column."""
    from .dgtd.radiation_sources import has_yee_drive
    from .eigenmode_ports import excitation_modes

    sources = [
        (port, mode) for port in grid.eigenmodeports if getattr(port, "is_source", False)
        for mode in excitation_modes(port)
    ]
    if len(sources) != 1:
        return None
    port, mode = sources[0]
    waveforms = {wave.ID: wave for wave in grid.waveforms}
    if has_yee_drive(grid, waveforms, include_modal=False):
        return None
    if not all(np.array_equal(p.frequency, port.frequency) for p in grid.eigenmodeports):
        return None
    return ("port", port.port_index, "a"), port.mode_indices.index(mode)


class EigenmodeConvergence:
    """Monitor incident and outgoing coefficients of every prepared Yee port."""

    def __init__(self, grid, spec):
        self.grid = grid
        self.ports = grid.eigenmodeports
        self.modal_reference = _modal_reference(grid) if spec.dft_tolerance is not None else None
        self.frequencies = np.unique(np.concatenate([port.frequency for port in self.ports]))
        tolerance = spec.drive_tolerance
        # Matched apertures move all active drives to their auxiliary grids.
        grids = [grid, *(guide.aux_grid for guide in grid.virtual_waveguides)]
        self.eligible = max(
            (_drive_end(source, owner, tolerance) for owner in grids for source in owner.eigenmodesources),
            default=0.0,
        )

    def spectra(self, completed):
        """Yield independent snapshots, with frequency first and one column per mode."""
        backend = config.sim_config.general["solver"]
        if backend != "cpu":
            from .eigenmode_device import finalise_device_eigenmode_monitors

            finalise_device_eigenmode_monitors(self.ports, backend)

        for port in self.ports:
            if port._next_iteration != completed:
                raise RuntimeError("Eigenmode DFT sample count differs from the convergence clock")
            if not np.isfinite(port.electric_dft).all() or not np.isfinite(port.magnetic_dft).all():
                raise FloatingPointError("Nonfinite eigenmode DFT during convergence check")
            # Use the same conditioned Gram solve and phase correction as
            # final output. A small reflection may still change appreciably
            # when the sum of incident and outgoing fields has settled.
            waves = port.project_waves(self.grid)
            yield ("port", port.port_index, "a"), waves.incident.T[..., None]
            yield ("port", port.port_index, "b"), waves.outgoing.T[..., None]
