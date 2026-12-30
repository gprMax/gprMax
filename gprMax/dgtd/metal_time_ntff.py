"""Collocated DGTD time-domain surface diagnostics on the solver's Metal queue."""

import numpy as np

from gprMax.ntff.device import (
    MetalTimeDomainKSIRCollector,
    _EquivalentCurrentTimeRecord,
    _LayeredEquivalentCurrentTimeCollector,
)
from gprMax.ntff.interface import CARTESIAN_OUTPUTS


def _check_extent(*sizes):
    if any(not 0 < size <= np.iinfo(np.int32).max for size in sizes):
        raise ValueError("DGTD time-domain surface exceeds Metal index range")


class _Receivers(MetalTimeDomainKSIRCollector):
    """Use the shared endpoint rules and Metal KSIR deposition on projected traces."""

    def __init__(self, backend, surface):
        self.backend = backend
        self.monitors = [m for _, m in surface.receivers]
        self.inverse_dt, self.inverse_two_dt = 1 / surface.dt, 0.5 / surface.dt
        # Keep the monitor's time coordinates and file output in host precision.
        self.real_dtype = np.dtype(float)
        self.count = len(surface.trace.xyz)
        self.values = [backend.zeros(6 * self.count) for _ in range(3)]
        self.gradients = [backend.zeros(6 * self.count) for _ in range(3)]
        self.weights = {}
        for monitor in self.monitors:
            monitor.device_backend = "metal"
            monitor.collection_backend = "metal_device"
        self._initialise_records("metal")

    def _allocate(self, record, accumulator):
        b = self.backend
        if record.monitor not in self.weights:
            tables = [
                accumulator._normal_derivative_weight,
                accumulator._field_weight,
                accumulator._time_derivative_weight,
                self._to_int32("source_patch_index", accumulator._source_patch_index),
                self._to_int32("integer_delay", accumulator._integer_delay),
                accumulator._fractional_delay,
                self._to_int32("time_origin_steps", accumulator._time_origin_steps),
            ]
            self.weights[record.monitor] = tuple(map(b.buffer, tables))
        record.device["output"] = b.zeros(record.npoints * record.output_length)
        record.device["deposit"] = b.kernel(
            "deposit_time_domain_ntff", record.npoints, record.npoints,
            record.neffective_patches, record.output_length,
        )
        accumulator.output = None

    def _gather(self, record, iteration):
        """The trace kernel already populated every component of this ring slot."""

    def _deposit(self, record, sample_index, derivative_samples, derivative_coefficients):
        start = CARTESIAN_OUTPUTS.index(record.component) * self.count
        slot = sample_index % 3
        record.device["deposit"](
            sample_index, self.values[slot][start:], self.gradients[slot][start:],
            *(self.values[i % 3][start:] for i in derivative_samples),
            *map(float, derivative_coefficients), *self.weights[record.monitor], record.device["output"],
        )

    def download(self, count):
        for record in self.records:
            self._deposit_endpoint(record, count)
        for record in self.records:
            output = record.device["output"].get().reshape(record.npoints, record.output_length)
            record.monitor.load_device_component_output(record.component, output.astype(float))


class _Layered(_LayeredEquivalentCurrentTimeCollector):
    """Reuse FDTD's response trains with both currents at the same instant."""

    real_dtype = np.dtype(np.float32)

    def __init__(self, backend, monitor, output):
        n, d, length = monitor.npatches, len(monitor.directions), monitor._raw_length
        record = _EquivalentCurrentTimeRecord(monitor, n, d, length, 0, {})
        metadata = self._layered_deposition_metadata(record)
        self.deposit = backend.kernel(
            "deposit_layered_equivalent_current_time", d, d, n, record.ntemplates, length,
        )
        self.origin, self.inverse_dt = int(monitor._time_origin_step), 1 / monitor.dt
        names = (
            "local_basis", "cos_theta", "sin_theta", "cos_phi", "sin_phi", "area_weights",
            "j_common", "m_common", "inverse_eps_ratio", "inverse_mu_ratio", "row_template",
            "row_integer_shift", "row_fractional_shift", "response_offsets", "response_bases",
            "response_integer_delay", "response_fraction", "response_amplitude",
        )
        self.tables = tuple(backend.buffer(metadata[key]) for key in names) + output

    def __call__(self, j, old_j, m, old_m, sample):
        self.deposit(sample, self.origin, 0, self.inverse_dt, j, old_j, *self.tables)
        self.deposit(sample, self.origin, 1, self.inverse_dt, m, old_m, *self.tables)


class TimeProjection:
    """Keep three KSIR samples and two Love-current samples resident per surface."""

    def __init__(self, surface, backend):
        t = surface.trace
        count = len(t.xyz)
        _check_extent(count * 6, t.basis.size)
        self.receivers = _Receivers(backend, surface) if surface.receivers else None
        self.invalid = backend.buffer(np.zeros(1, np.int32))
        self.empty = backend.zeros(1)
        parity = t.images.parity if t.images.active else np.ones((1, 6), np.int32)
        self.project = backend.kernel(
            "dgtd_time_trace", count, backend.buffer(t.rows), backend.buffer(t.indices[::6]),
            backend.buffer(t.face_impedance) if surface.far else self.empty,
            backend.buffer(t.basis), backend.buffer(t.derivative) if self.receivers else self.empty,
            backend.buffer(parity), backend.buffer(t.normals), self.invalid,
            count, len(t.rows), t.n, int(bool(self.receivers)), int(bool(surface.far)), int(t.subgrid),
        )
        self.far, self.outputs = [], {}
        if surface.far:
            self.currents = [(backend.zeros(count * 3), backend.zeros(count * 3)) for _ in range(2)]
            area = backend.buffer(t.area)
        for monitor, _, transform in surface.far:
            length, rays = monitor._raw_length, len(monitor.directions)
            _check_extent(length * rays, count * rays)
            monitor.device_backend = "metal"
            monitor._theta_output = monitor._phi_output = None
            output = (backend.zeros(length * rays), backend.zeros(length * rays))
            self.outputs[monitor] = output
            if transform is not None:
                monitor.collection_backend = "metal_device_layered"
                self.far.append(_Layered(backend, monitor, output))
            else:
                monitor.collection_backend = "metal_device"
                delay, fraction = monitor._delay_maps[0.5]
                self.far.append(backend.kernel(
                    "dgtd_deposit_far", rays, backend.buffer(monitor.theta_basis),
                    backend.buffer(monitor.phi_basis), area,
                    backend.buffer(delay - monitor._time_origin_step), backend.buffer(fraction),
                    *output, monitor.impedance, 1 / surface.dt, count, length,
                ))

    def record(self, fields, iteration):
        slot = iteration % 2
        values = gradient = j = m = self.empty
        if self.receivers:
            values = self.receivers.values[iteration % 3]
            gradient = self.receivers.gradients[iteration % 3]
        if self.far:
            j, m = self.currents[slot]
        self.project(fields, values, gradient, j, m)
        if self.receivers:
            self.receivers._observe(iteration, CARTESIAN_OUTPUTS)
        if iteration and self.far:
            old_j, old_m = self.currents[1 - slot]
            for deposit in self.far:
                deposit(j, old_j, m, old_m, iteration - 1)

    def download(self, count):
        if self.invalid.get()[0]:
            raise FloatingPointError("Nonfinite DGTD time-domain surface samples")
        if self.receivers:
            self.receivers.download(count)
        for monitor, output in self.outputs.items():
            shape = (len(monitor.directions), monitor._raw_length)
            monitor.load_device_far_field_output(*(v.get().reshape(shape) for v in output))
            monitor._next_electric = monitor._next_magnetic = count
