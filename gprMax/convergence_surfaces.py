"""Observe accumulated Yee NTFF spectra without finalising the transform."""

import numpy as np

from .eigenmode_convergence import EigenmodeConvergence
from .ntff.frequency_domain import KSIRFrequencyDomainMonitor


def sync_surface_dfts(updates):
    """Copy in-progress device DFTs at a checkpoint after device synchronization."""
    collector = updates.ntff_collector.frequency
    for record in collector.records:
        accumulator = record.monitor._accumulators[record.component]
        inside_re, inside_im, outside_re, outside_im = collector._download(record)
        accumulator.inside_dft.real[:] = inside_re.reshape(record.shape)
        accumulator.inside_dft.imag[:] = inside_im.reshape(record.shape)
        accumulator.outside_dft.real[:] = outside_re.reshape(record.shape)
        accumulator.outside_dft.imag[:] = outside_im.reshape(record.shape)
    for monitor, records in collector.incident_records:
        for axis, record in enumerate(records):
            real, imag, _, _ = collector._download(record)
            monitor._incident_electric[:, axis].real = real.ravel()
            monitor._incident_electric[:, axis].imag = imag.ravel()


class SurfaceConvergence:
    """Use surface field norms and, for KSIR, normal derivative norms."""

    def __init__(self, grid, spec):
        self.monitors = grid.ntff_monitors
        self.ports = EigenmodeConvergence(grid, spec) if grid.eigenmodeports else None
        self.modal_reference = self.ports.modal_reference if self.ports else None
        self.eligible = self.ports.eligible if self.ports else 0.0
        self.device_norms = None
        self.weights = {}
        self.derivative_weights = {}
        equivalent = {
            monitor
            for writer in grid.ntff_output_writers
            for name, monitor in writer.frequency_monitors.items()
            if writer.transforms[name].formulation != "ksir"
        }
        for monitor in self.monitors:
            if not isinstance(monitor, KSIRFrequencyDomainMonitor):
                raise ValueError("FDTD Convergence requires frequency-domain NTFF monitors")
            if monitor.window_name != "rectangular":
                raise ValueError("FDTD Convergence requires rectangular frequency transform windows")
            if monitor.incident_surface_file is not None:
                raise ValueError("FDTD Convergence cannot trim a pre-recorded incident surface")
            if spec.dft_tolerance is None:
                continue
            for acc in monitor._accumulators.values():
                weight = np.sqrt(acc.surface.area_weights)
                self.weights[acc] = 0.5 * weight
                if monitor not in equivalent:
                    spacing = np.concatenate([
                        np.full(face.npatches, face.normal_spacing, dtype=weight.dtype)
                        for face in acc.surface.faces
                    ])
                    self.derivative_weights[acc] = weight / spacing
        bands = [monitor.frequencies for monitor in self.monitors]
        if self.ports:
            bands.append(self.ports.frequencies)
        self.frequencies = np.unique(np.concatenate(bands))

    def groups(self, monitor):
        """Use one vector norm for each field family, and one for its derivative."""
        for family in ("E", "H"):
            parts = [
                acc for component, acc in monitor._accumulators.items()
                if component.startswith(family)
            ]
            if not parts:
                continue
            yield "field", family, parts, self.weights
            if parts[0] in self.derivative_weights:
                yield "derivative", family, parts, self.derivative_weights

    def spectra(self, completed):
        if self.ports:
            yield from self.ports.spectra(completed)
        for index, monitor in enumerate(self.monitors):
            if monitor.associated_plane_wave is not None:
                if monitor._incident_next_iteration != completed:
                    raise RuntimeError("Incident DFT sample count differs from the convergence clock")
                if self.device_norms is None:
                    yield ("incident", index), monitor._incident_electric.copy()[:, None, :]
            if any(acc._next_iteration != completed for acc in monitor._accumulators.values()):
                raise RuntimeError("Surface DFT sample count differs from the convergence clock")
            if self.device_norms is not None:
                continue
            for name, family, parts, weights in self.groups(monitor):
                # Compare the vector norm on the complete surface. For
                # example, Hz around a z dipole can be pure roundoff.
                shape = (monitor.frequencies.size, 1, sum(a.surface.npatches for a in parts))
                combine = np.add if name == "field" else np.subtract
                # A fresh snapshot retains the previous checkpoint for
                # the complex delta. Write each component in place.
                values = np.empty(shape, dtype=monitor.complex_dtype)
                offset = 0
                for acc in parts:
                    stop = offset + acc.surface.npatches
                    block = values[:, 0, offset:stop]
                    combine(acc.outside_dft, acc.inside_dft, out=block)
                    block *= weights[acc]
                    offset = stop
                yield (name, index, family), values

    def finish(self, completed):
        """Use the completed count for validation and stored surface signatures."""
        for monitor in self.monitors:
            monitor.iterations = completed
            monitor.window_values = monitor.window_values[:completed]
            for acc in monitor._accumulators.values():
                acc.iterations = completed
                acc.window_values = monitor.window_values
