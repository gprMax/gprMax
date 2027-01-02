"""Residual electromagnetic energy and complex DFT convergence for Yee grids."""

from itertools import product

import numpy as np
from scipy.constants import epsilon_0, mu_0

from .convergence import TransientMonitor
from .fields_outputs import _receiver_time_offset
from .mode2d import ELECTRIC_COMPONENTS, MAGNETIC_COMPONENTS, mode2d_geometry

# Aim for at most 4 MiB of gathered material coefficients or 8 MiB of
# complex phases per block, excluding the persistent DFT accumulators.
_BLOCK_ELEMENTS = 1 << 19


def _drives(grid, steps, tolerance):
    """Find the last significant injection and carriers of active drives.

    Use the actual sampled excitations after gating, including the half-step
    offset and any study scaling. Each source gets its own threshold so a
    small delayed drive cannot be masked by a stronger early one.
    """
    last = 0
    active = set()

    def register(source, values, offset):
        nonlocal last
        amplitude = np.abs(values)
        if not np.isfinite(amplitude).all():
            raise ValueError("Nonfinite FDTD drive in convergence check")
        ids = np.flatnonzero(amplitude > tolerance * amplitude.max(initial=0))
        if ids.size:
            last = max(last, min(steps, ids[-1] + offset))
            active.add(source.waveformID)

    sources = (*grid.hertziandipoles, *grid.magneticdipoles, *grid.voltagesources)
    for source in sources:
        hard = getattr(source, "resistance", None) == 0
        values = getattr(source, "waveformvalues_halfdt", None)
        if values is None:
            values = source.waveformvalues_wholedt
        # A hard voltage imposes E[n+1] directly, including the last sample.
        register(source, values[: steps + int(hard)], int(not hard))
    for terminal in getattr(grid, "networkterminals", ()):
        if terminal.model.allow_active:
            raise ValueError("FDTD convergence requires passive networks without allow_active=True")
        if terminal.excited:
            # The conductance sees half steps. Capacitors and poles see
            # integer samples on both sides of the same update.
            register(terminal, terminal.waveform_half, 1)
            register(terminal, terminal.waveform_whole, 1)
    end = last * grid.dt
    lines = []
    for wave in getattr(grid, "discreteplanewaves", ()):
        # The line prescribes E[n+1] and H[n+1/2]. Each component and
        # source row already includes its individual spatial delay.
        envelope = np.zeros(steps + 1)
        for values in (wave.waveformvalues_wholedt, wave.waveformvalues_halfdt):
            upper = values.max(axis=(1, 2))
            lower = values.min(axis=(1, 2))
            envelope = np.maximum(envelope, np.maximum(upper, -lower))
        if not np.isfinite(envelope).all():
            raise ValueError("Nonfinite FDTD plane-wave drive in convergence check")
        peak = envelope.max()
        ids = np.flatnonzero(envelope > tolerance * peak)
        if not ids.size:
            continue
        active.add(wave.waveformID)
        # Allow the trailing wavefront to traverse the physical domain.
        # Exclude the artificial termination, which can be arbitrarily long.
        span = int(np.abs(wave.m[:3]) @ grid.size)
        first = wave.source_offset_axial if wave.axial else 0
        origin = wave.origin_axial if wave.axial else wave.max_m
        travel = (origin + span - first) * wave.ds / wave.speed
        end = max(end, (ids[-1] + 1) * grid.dt + travel)
        # Also check the live lines for slower propagation, scattering and
        # stored energy in layered/dispersive media. Compare E and Z*H in V/m.
        lines.append((wave, first, origin + span + 1, tolerance * peak))
    frequencies = [
        w.freq for w in grid.waveforms
        if w.ID in active and w.type not in ("user", "impulse") and w.freq
    ]
    return end, frequencies, lines


def _incident_active(wave, first, stop, threshold):
    """Check incident fields that can still reach a TF/SF face."""
    def amplitude(values, end):
        peak = np.abs(values[:, first:end]).max()
        if not np.isfinite(peak):
            raise FloatingPointError("Nonfinite FDTD plane-wave field during convergence check")
        return peak

    peak = max(amplitude(wave.E_fields, stop), wave.materialZ * amplitude(wave.H_fields, stop))
    if wave.axial:
        peak = max(
            peak,
            amplitude(wave.E_fields_s, wave.origin_axial + 1),
            wave.materialZ * amplitude(wave.H_fields_s, wave.origin_axial + 1),
        )
    return peak > threshold


class _YeeEnergy:
    """Integrate each staggered component on its own Yee dual volumes.

    At the outer faces a node represents a half cell in its normal direction.
    In 2-D integrate only the live plane, per metre along the invariant axis.
    The residual uses E and H at their respective leapfrog times and measures
    field energy only (no PML, loss or dispersive auxiliary-state energy).
    """

    def __init__(self, grid, plane):
        self.grid = grid
        invariant = plane.invariant_axis if plane else None
        self.volume = np.prod([dx for axis, dx in enumerate(grid.dl) if axis != invariant])
        self.terms = []
        for names, attribute, constant in (
            (plane.active_electric if plane else ELECTRIC_COMPONENTS, "er", epsilon_0),
            (plane.active_magnetic if plane else MAGNETIC_COMPONENTS, "mr", mu_0),
        ):
            coefficient = np.empty(len(grid.materials))
            for material in grid.materials:
                coefficient[material.numID] = getattr(material, attribute) * constant
            if np.all(coefficient == coefficient[0]):
                coefficient = coefficient[0]
            for name in names:
                axes = []
                for axis, count in enumerate(grid.size):
                    if axis == invariant:
                        axes.append([(slice(plane.live_index, plane.live_index + 1), 1.0)])
                        continue
                    # E is cell-centred along its own direction. H is
                    # cell-centred in the two transverse directions.
                    centred = ("xyz"[axis] == name[1]) == (name[0] == "E")
                    if centred:
                        axes.append([(slice(count), 1.0)])
                    else:
                        # A strided view selects just the two endpoints.
                        axes.append([(slice(1, count), 1.0), (slice(0, count + 1, count), 0.5)])
                # Separate faces from the interior once so the hot loop
                # only needs dot products, with no spatial weight arrays.
                for parts in product(*axes):
                    region, weights = zip(*parts)
                    self.terms.append((name, region, float(np.prod(weights)), coefficient))
        self.boundary_terms = []
        self.wall_states = []
        self.split_terms = []
        system = getattr(grid, "impedance_surfaces", None)
        if system is not None:
            self._impedance_boundary(system, plane)

    def _impedance_boundary(self, system, plane):
        """Replace full-cell field weights by the retained dielectric volume."""
        grid = self.grid
        invariant = plane.invariant_axis if plane else None
        if any(grid.surface_impedance_models[name].allow_active for name in system.model_ids):
            raise ValueError("FDTD convergence requires passive surface impedances")
        # The two histories have different units. Bound each independently,
        # without treating the raw state variables as joules.
        for states in (system.state_y, system.state_p):
            if states.size:
                self.wall_states.append([states, 0.0])
        marker = np.isin(grid.solid, list(grid.impedance_marker_models))
        mr = np.asarray([m.mr for m in grid.materials])
        er = np.asarray([m.er for m in grid.materials])
        split = getattr(system, "split", None)
        if split is not None:
            # The two magnetic half cells can have different permeability.
            # The ordinary Yee sum already counted the low side as full.
            self.split_terms.append((split.extra_h, 0.5 * mu_0 * mr[split.upper_materials]))
            secondary = split.edge_trace >= 0
            axes = system.edge_info[secondary, 0]
            dl = np.asarray(grid.dl)
            area = dl[(axes + 1) % 3] * dl[(axes + 2) % 3]
            eps = system.edge_params[secondary].sum(axis=1, dtype=float) * (0.5 * grid.dt / area)
            self.split_terms.append((split.extra_e, eps))
            for values in (split.extra_e, split.extra_h):
                if values.size:
                    self.wall_states.append([values, 0.0])
        for axis in range(3):
            rows = system.edge_info[:, 0] == axis
            if split is not None:
                rows &= split.edge_trace < 0
            if rows.any():
                coords = tuple(system.edge_info[rows, 1:4].T)
                # In a PML the hold material can have nonunit permittivity.
                # The two sparse Ampere coefficients sum to
                # 2 * integral(epsilon dA) / dt on the clipped dual face.
                area = grid.dl[(axis + 1) % 3] * grid.dl[(axis + 2) % 3]
                eps = system.edge_params[rows].sum(axis=1, dtype=float) * (0.5 * grid.dt / area)
                dense = epsilon_0 * er[grid.ID[axis][coords]]
                for i, index in enumerate(coords):
                    if i != axis and i != invariant:
                        dense[(index == 0) | (index == grid.size[i])] *= 0.5
                self.boundary_terms.append((ELECTRIC_COMPONENTS[axis], coords, eps - dense))
            # A normal H interface sample uses the retained permeability
            # over half a cell. Interior H samples are clamped to zero.
            if axis != invariant and (plane is None or MAGNETIC_COMPONENTS[axis] in plane.active_magnetic):
                interface = np.diff(marker, axis=axis)
                # Count every sheet face once, even if a PEC backing
                # constrains the upper sample to zero. A coincident volume
                # face already has a half-cell adjustment.
                for normal, *point in getattr(grid, "impedance_sheets", {}):
                    if normal == axis:
                        point[axis] -= 1
                        interface[tuple(point)] = True
                coords = np.nonzero(interface)
                coords[axis][...] += 1
                ids = grid.ID[3 + axis][coords]
                self.boundary_terms.append((MAGNETIC_COMPONENTS[axis], coords, -0.5 * mu_0 * mr[ids]))

    def wall_active(self, tolerance):
        active = False
        for history in self.wall_states:
            values = history[0].ravel()
            magnitude2 = np.einsum("i,i->", values, values, dtype=float)
            if not np.isfinite(magnitude2):
                raise FloatingPointError("Nonfinite FDTD surface-impedance state during convergence check")
            history[1] = max(history[1], magnitude2)
            active |= magnitude2 > tolerance * history[1]
        return active

    def __call__(self):
        total = 0.0
        for name, region, scale, coefficient in self.terms:
            field = getattr(self.grid, name)[region]
            if not field.size:
                continue
            if np.isscalar(coefficient):
                total += scale * coefficient * np.einsum("ijk,ijk->", field, field, dtype=float)
                continue
            ids = self.grid.ID[self.grid.IDlookup[name]][region]
            # Bound temporary storage for heterogeneous materials. Never
            # allocate six persistent full-grid weight arrays.
            if field.size > _BLOCK_ELEMENTS:
                axis = np.argmax(field.shape)
                field = field.swapaxes(0, axis)
                ids = ids.swapaxes(0, axis)
            width = max(1, _BLOCK_ELEMENTS // (field.shape[1] * field.shape[2]))
            for start in range(0, len(field), width):
                block = slice(start, start + width)
                u = field[block]
                total += scale * np.einsum("ijk,ijk,ijk->", u, u, coefficient[ids[block]], dtype=float)
        for name, coords, weights in self.boundary_terms:
            field = getattr(self.grid, name)[coords]
            total += np.einsum("i,i,i->", field, field, weights, dtype=float)
        for field, weights in self.split_terms:
            total += np.einsum("i,i,i->", field, field, weights, dtype=float)
        return float(0.5 * self.volume * total)


class FDTDConvergenceMonitor(TransientMonitor):
    """Use the DG stopping policy with Yee energy and cumulative observations.

    Call check(completed) after advancing E and H, with receiver histories
    available through index completed - 1. Extra monitors supply cumulative
    complex spectra with frequency, channel and component axes.
    """

    def __init__(self, spec, grid, mode, steps, *, ports=None):
        self.spec, self.grid = spec, grid
        self.dt, self.steps = float(grid.dt), steps
        self.plane = mode2d_geometry(mode)
        if ports is None and getattr(grid, "ntff_monitors", ()):
            from .convergence_surfaces import SurfaceConvergence

            ports = SurfaceConvergence(grid, spec)
        elif ports is None and getattr(grid, "eigenmodeports", ()):
            from .eigenmode_convergence import EigenmodeConvergence

            ports = EigenmodeConvergence(grid, spec)
        self.ports = ports
        self.modal_reference = getattr(ports, "modal_reference", None)
        spectral = spec.dft_tolerance is not None
        self.traces = [
            (rx, name) for rx in grid.rxs if getattr(rx, "study_record", None) is not False
            for name in rx.outputs
        ]
        self.extra_traces = []
        for rx, name in self.traces:
            if name in getattr(rx, "impedance_fields", {}):
                _, values = rx.impedance_fields[name]
                self.extra_traces.extend((trace, name) for trace in values.T)
        terminals = getattr(grid, "networkterminals", ())
        self.networks = [t for t in terminals if t.output is not None]
        self.state_peaks = [
            (t, np.zeros(t.states.size + int(bool(t.model.capacitance))))
            for t in terminals if t.states.size or t.model.capacitance
        ]
        if spectral and not (self.traces or self.networks or ports is not None):
            raise ValueError("FDTD convergence needs a recorded receiver, terminal, eigenmode port or NTFF transform")
        if spectral and spec.frequencies and not (self.traces or self.networks):
            raise ValueError("Explicit convergence frequencies require a receiver or a recorded terminal")

        tolerance = spec.drive_tolerance
        end, carriers, self.lines = _drives(grid, steps, tolerance)
        bands = np.asarray(ports.frequencies if ports is not None else (), dtype=float)
        self.trace_frequencies = np.asarray(
            spec.frequencies or (bands if bands.size else carriers), dtype=float
        )
        self.frequencies = np.unique(np.concatenate((bands, self.trace_frequencies)))
        if not self.frequencies.size and (spectral or spec.interval is None):
            raise ValueError("Specify convergence frequencies in Hz when no active waveform carrier is available")
        if self.frequencies.size and self.frequencies.max() >= 0.5 / self.dt:
            raise ValueError("FDTD convergence frequencies must be below Nyquist")
        positive = self.frequencies[self.frequencies > 0]
        if spec.interval is None and not positive.size:
            raise ValueError("Supply a convergence interval for a DC-only monitor")
        interval = spec.interval or 1 / positive.min()
        self.stride = max(1, int(np.ceil(interval / self.dt)))
        self.eligible = max(
            spec.min_time,
            end,
            ports.eligible if ports is not None else 0.0,
            max((s.iteration + 1 for s in grid.snapshots), default=0) * self.dt,
        )
        self.integrals = [_YeeEnergy(grid, self.plane)]
        for guide in getattr(grid, "virtual_waveguides", ()):
            self.integrals.append(_YeeEnergy(guide.aux_grid, self.plane))
        self.device_checkpoint = None

        self.peak_energy = 0.0
        self.previous, self.history = {}, []
        self.start = self.streak = 0
        self.converged = False
        if not spectral:
            return

        offsets = [_receiver_time_offset(name, self.dt) for _, name in self.traces]
        offsets.extend(_receiver_time_offset(name, self.dt) for _, name in self.extra_traces)
        # The network output pairs average terminal V with I at n + 1/2.
        offsets.extend([0.5 * self.dt] * (2 * len(self.networks)))
        self.omega = -2j * np.pi * self.trace_frequencies[:, None]
        self.shift = self.dt * np.exp(self.omega * offsets)
        self.dft = np.zeros_like(self.shift)

    def energy(self, grid):
        if self.device_checkpoint is None:
            energy = sum(integral() for integral in self.integrals)
        else:
            energy = self.device_checkpoint[0]
        if not np.isfinite(energy):
            raise FloatingPointError("Nonfinite FDTD field energy during convergence check")
        return energy

    def spectra(self, completed):
        if self.traces or self.networks:
            # Accumulate only new samples. Bound phase and trace matrices even
            # with low frequencies and a correspondingly long check interval.
            width = max(1, _BLOCK_ELEMENTS // max(self.dft.shape))
            increment = np.zeros_like(self.dft)
            for start in range(self.start, completed, width):
                stop = min(start + width, completed)
                channels = [rx.outputs[name][start:stop] for rx, name in self.traces]
                channels.extend(trace[start:stop] for trace, _ in self.extra_traces)
                for terminal in self.networks:
                    voltage = terminal.voltage[start : stop + 1]
                    channels.extend((0.5 * (voltage[:-1] + voltage[1:]), terminal.network_current[start:stop]))
                samples = np.column_stack(channels)
                phase = np.exp(self.omega * (np.arange(start, stop) * self.dt))
                increment += phase @ samples
            # The previous spectrum must remain unchanged for the delta test.
            self.dft = self.dft + increment * self.shift
            if not np.isfinite(self.dft).all():
                raise FloatingPointError("Nonfinite FDTD receiver spectrum during convergence check")
            yield "receivers", self.dft[..., None]
        if self.ports is not None:
            yield from self.ports.spectra(completed)

    def device_norms(self):
        """Use reduced surface spectra when supplied by the device collector."""
        return getattr(self.ports, "device_norms", None) or ()

    def check(self, completed):
        if self.converged or (completed % self.stride and completed != self.steps):
            return self.converged
        if self.device_checkpoint is not None:
            _, active = self.device_checkpoint
        else:
            active = any(_incident_active(*line) for line in self.lines)
            for integral in self.integrals:
                active |= integral.wall_active(self.spec.energy_tolerance)
        if active:
            self.eligible = max(self.eligible, completed * self.dt)
        # Current contributions from individual poles can cancel at the
        # terminal. Require each state and capacitor voltage to decay too,
        # even for passive loads without a requested NetworkPort output.
        for terminal, peak in self.state_peaks:
            amplitude = np.abs(terminal.states)
            if terminal.model.capacitance:
                voltage = terminal.voltage[completed] - terminal.waveform_whole[completed]
                amplitude = np.append(amplitude, abs(voltage))
            if not np.isfinite(amplitude).all():
                raise FloatingPointError("Nonfinite FDTD network state during convergence check")
            np.maximum(peak, amplitude, out=peak)
            if np.any(amplitude > np.sqrt(self.spec.energy_tolerance) * peak):
                self.eligible = max(self.eligible, completed * self.dt)
        self.converged = super().check(completed, self.grid)
        self.device_checkpoint = None
        if self.converged and hasattr(self.ports, "finish"):
            self.ports.finish(completed)
        return self.converged

    def write(self, group, steps, count, converged):
        super().write(group, steps, count, converged)
        if self.plane is not None:
            group.move("field_energy_J", "field_energy_J_per_m")
