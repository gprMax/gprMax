"""CUDA collocation and retarded-time deposition for a DGTD quadrature surface."""

from pathlib import Path

import numpy as np

from gprMax.cuda_opencl.knl_ntff import (
    build_layered_equivalent_current_time_kernel_source,
    build_time_domain_ntff_kernel_source,
)
from gprMax.ntff.device import (
    CUDALayeredEquivalentCurrentTimeCollector,
    CUDATimeDomainKSIRCollector,
    _EquivalentCurrentTimeRecord,
)
from gprMax.ntff.interface import CARTESIAN_OUTPUTS


def _upload(values, dtype=np.float64):
    from pycuda import gpuarray

    return gpuarray.to_gpu(np.ascontiguousarray(values, dtype=dtype))


def _grid(count):
    if not 0 < count <= np.iinfo(np.int32).max:
        raise ValueError("DGTD time-domain surface exceeds CUDA index range")
    return ((count + 127) // 128, 1)


class _Receivers(CUDATimeDomainKSIRCollector):
    """Use the existing KSIR delay, derivative and endpoint rules on projected traces."""

    def __init__(self, receivers, module, dt, count):
        from pycuda import gpuarray

        self.real_dtype = np.dtype(np.float64)
        self.real_scalar = np.float64
        self.inverse_dt = 1 / dt
        self.inverse_two_dt = 0.5 / dt
        self.deposit_kernel = module.get_function("deposit_time_domain_ntff")
        self.monitors = [m for _, m in receivers]
        self.values = gpuarray.empty((3, 6, count), np.float64)
        self.gradients = gpuarray.empty_like(self.values)
        self.weights = {}
        for monitor in self.monitors:
            monitor.device_backend = "cuda"
            monitor.collection_backend = "cuda_device"
        self._initialise_records("cuda")

    def _allocate(self, record, accumulator):
        from pycuda import gpuarray

        # On a DG surface all components have the same geometry and delays.
        monitor = record.monitor
        if monitor not in self.weights:
            self.weights[monitor] = {
                name: _upload(
                    self._to_int32(name, getattr(accumulator, "_" + name)), np.int32
                )
                for name in ("source_patch_index", "integer_delay", "time_origin_steps")
            }
            for name in (
                "normal_derivative_weight",
                "field_weight",
                "time_derivative_weight",
                "fractional_delay",
            ):
                self.weights[monitor][name] = _upload(getattr(accumulator, "_" + name))
        record.device.update(self.weights[monitor])
        index = CARTESIAN_OUTPUTS.index(record.component)
        record.device["surface"] = [self.values[i, index] for i in range(3)]
        record.device["normal_derivative"] = [
            self.gradients[i, index] for i in range(3)
        ]
        record.device["output"] = gpuarray.zeros(
            (record.npoints, record.output_length), np.float64
        )
        accumulator.output = None

    def _gather(self, record, iteration):
        """TimeProjection has gathered all six components into the shared ring."""

    def download(self, count):
        for record in self.records:
            self._deposit_endpoint(record, count)
            record.monitor.load_device_component_output(
                record.component, self._download_output(record)
            )


class _Layered(CUDALayeredEquivalentCurrentTimeCollector):
    """Reuse the layered FDTD response trains with half-step delays for J and M."""

    def __init__(self, monitors):
        from pycuda import gpuarray
        from pycuda.compiler import SourceModule

        self.real_dtype = np.dtype(np.float64)
        self.real_scalar = np.float64
        source = build_layered_equivalent_current_time_kernel_source(
            "double", "cuda", collocated=True
        )
        module = SourceModule(source, no_extern_c=True)
        self.deposit_kernel = module.get_function(
            "deposit_layered_equivalent_current_time"
        )
        self.records = []
        for monitor in monitors:
            n, d, length = (
                monitor.npatches,
                len(monitor.directions),
                monitor._raw_length,
            )
            _grid(n * d)
            _grid(d * length)
            record = _EquivalentCurrentTimeRecord(monitor, n, d, length, 0, {})
            metadata = self._layered_deposition_metadata(record)
            record.device = {
                key: gpuarray.to_gpu(array) for key, array in metadata.items()
            }
            self.records.append(record)


class TimeProjection:
    """Keep three field levels for KSIR and two current levels for far fields."""

    def __init__(self, surface, dtype):
        from pycuda import gpuarray
        from pycuda.compiler import SourceModule

        t = surface.trace
        count = len(t.xyz)
        self.grid = _grid(count)
        _grid(6 * count)
        field_type = {np.dtype("float64"): "double", np.dtype("float32"): "float"}[
            dtype
        ]
        source = build_time_domain_ntff_kernel_source("double")
        source += (
            "\n#define FIELD "
            + field_type
            + "\n"
            + Path(__file__).with_name("time_ntff.cu").read_text()
        )
        module = SourceModule(source, no_extern_c=True)
        self.project = module.get_function("project_trace")
        self.deposit = module.get_function("deposit_far")
        self.inverse_dt = np.float64(1 / surface.dt)
        self.invalid = gpuarray.zeros(1, np.int32)
        parity = t.images.parity if t.images.active else np.ones((1, 6), dtype=np.int8)
        self.sign = _upload(parity, np.int8)
        self.normals = _upload(t.normals)
        self.projection = (
            np.int32(count),
            np.int32(len(t.rows)),
            np.int32(t.n),
            _upload(t.rows, np.int32),
            _upload(t.indices[::6], np.int32),
            _upload(t.face_impedance) if surface.far and not t.subgrid else np.uintp(0),
            _upload(t.basis),
            _upload(t.derivative) if surface.receivers else np.uintp(0),
        )
        self.receivers = None
        if surface.receivers:
            self.receivers = _Receivers(surface.receivers, module, surface.dt, count)
        self.currents = None
        self.homogeneous = []
        self.layered = None
        if surface.far:
            self.currents = gpuarray.empty((2, 2, count, 3), np.float64)
            self.area = _upload(t.area)
        layered = []
        for monitor, _, transform in surface.far:
            monitor.device_backend = "cuda"
            monitor._theta_output = monitor._phi_output = None
            if transform is not None:
                monitor.collection_backend = "cuda_device_layered"
                layered.append(monitor)
                continue
            monitor.collection_backend = "cuda_device"
            length = monitor._raw_length
            delay, fraction = monitor._delay_maps[0.5]
            _grid(length * len(monitor.directions))
            self.homogeneous.append(
                (
                    monitor,
                    _grid(delay.size),
                    (np.int32(delay.size), np.int32(count), np.int32(length)),
                    (
                        _upload(monitor.theta_basis),
                        _upload(monitor.phi_basis),
                        self.area,
                        _upload(delay - monitor._time_origin_step, np.int32),
                        _upload(fraction),
                    ),
                )
            )
        if layered:
            self.layered = _Layered(layered)
        self.outputs = {}
        for m, _, _ in surface.far:
            shape = (len(m.directions), m._raw_length)
            self.outputs[m] = (
                gpuarray.zeros(shape, np.float64),
                gpuarray.zeros(shape, np.float64),
            )
        if self.layered:
            for record in self.layered.records:
                record.device["output_theta"], record.device["output_phi"] = (
                    self.outputs[record.monitor]
                )

    def record(self, fields, iteration):
        slot = iteration % 2
        values = derivatives = j = m = np.uintp(0)
        if self.receivers:
            values = self.receivers.values[iteration % 3]
            derivatives = self.receivers.gradients[iteration % 3]
        if self.currents is not None:
            j, m = self.currents[slot, 0], self.currents[slot, 1]
        self.project(
            *self.projection,
            fields,
            self.sign,
            self.normals,
            values,
            derivatives,
            j,
            m,
            self.invalid,
            grid=self.grid,
            block=(128, 1, 1),
        )
        if self.receivers:
            self.receivers._observe(iteration, CARTESIAN_OUTPUTS)
        if not iteration or self.currents is None:
            return
        old_j, old_m = self.currents[1 - slot, 0], self.currents[1 - slot, 1]
        for monitor, grid, sizes, geometry in self.homogeneous:
            self.deposit(
                *sizes,
                np.int32(iteration - 1),
                self.inverse_dt,
                np.float64(monitor.impedance),
                j,
                old_j,
                m,
                old_m,
                *geometry,
                *self.outputs[monitor],
                grid=grid,
                block=(128, 1, 1),
            )
        if self.layered:
            for record in self.layered.records:
                self.layered._deposit_layered_equivalent(
                    record, False, iteration - 1, j, old_j
                )
                self.layered._deposit_layered_equivalent(
                    record, True, iteration - 1, m, old_m
                )

    def download(self, count):
        if self.invalid.get().item():
            raise FloatingPointError("Nonfinite DGTD time-domain surface samples")
        if self.receivers:
            self.receivers.download(count)
        for monitor, (theta, phi) in self.outputs.items():
            monitor.load_device_far_field_output(theta.get(), phi.get())
            # The convergence policy may have shortened the observation.
            monitor._next_electric = monitor._next_magnetic = count
