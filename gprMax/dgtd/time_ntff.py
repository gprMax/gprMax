"""Direct time-domain radiation from collocated DG traces on a closed box.

Gather only the intersected elements. Retain a few samples for time derivatives
and deposit into delayed observer bins, independent of the volume history size.
"""

import numpy as np

from gprMax.ntff.equivalent_current_time import EquivalentCurrentTimeMonitor
from gprMax.ntff.interface import (
    CARTESIAN_OUTPUTS,
    SPHERICAL_OUTPUTS,
    component_dependencies,
)
from gprMax.ntff.time_domain import CollocatedSurface, KSIRTimeDomainMonitor
from gprMax.user_objects import cmds_output as output

from .ksir import Receiver


def _bind_samples(fields, indices):
    """Return a host view of only the requested element rows at the current time."""
    if hasattr(fields, "gpudata"):
        import pycuda.gpuarray as ga
        from pycuda.elementwise import ElementwiseKernel

        ids = ga.to_gpu(np.ascontiguousarray(indices, np.int32))
        buffer = ga.empty(indices.size, fields.dtype)
        gather = ElementwiseKernel(
            "double *out, const int *ids, const double *field",
            "out[i] = field[ids[i]]",
            "dgtd_surface_samples",
        )

        def sample(state):
            gather(buffer, ids, state)
            return buffer.get()

        return sample

    # The Metal field implements __array__ using synchronised shared storage.
    return lambda state: np.asarray(state).reshape(-1)[indices]


def _metadata(group, monitor, result):
    group.attrs.update(
        solver="DGTD",
        collection_backend=monitor.collection_backend,
        terminal_decay_threshold=result.terminal_decay_threshold,
        terminal_decay_window_samples=result.terminal_decay_window_samples,
    )
    group["times"] = result.times
    group["terminal_field_ratios"] = result.terminal_field_ratios
    group["terminal_decay_ok"] = result.terminal_decay_ok


def _far_components(monitor, result):
    et, ep = result.fields["Etheta"], result.fields["Ephi"]
    z = np.asarray(monitor.impedance).reshape(-1, 1)
    for name, polar, azimuthal in (("E", et, ep), ("H", -ep / z, et / z)):
        yield name + "theta", polar
        yield name + "phi", azimuthal
        yield name + "r", np.zeros_like(polar)
        for axis, label in enumerate("xyz"):
            yield (
                name + label,
                (
                    polar * monitor.theta_basis[:, axis, None]
                    + azimuthal * monitor.phi_basis[:, axis, None]
                ),
            )


class TimeSurface:
    """Share a trace and a host gather between observers on one physical box."""

    def __init__(self, trace, dt, steps, nthreads):
        self.trace = trace
        self.dt, self.steps, self.nthreads = dt, steps, nthreads
        self.receivers = []
        self.far = []
        self.minimum_samples = 1
        self.count = 0
        self.sample = None

    def add_receiver(self, obj):
        t = self.trace
        receiver = Receiver.from_request(
            obj, t.surface, t.origin, [item for item, _ in self.receivers]
        )
        surfaces = {
            name: CollocatedSurface(
                name,
                t.xyz,
                t.normals,
                t.area,
                np.asarray(t.surface.lower_bound),
                np.asarray(t.surface.upper_bound),
            )
            for name in component_dependencies(receiver.outputs)
        }
        monitor = KSIRTimeDomainMonitor(
            receiver.id,
            surfaces,
            receiver.points,
            self.dt,
            self.steps,
            real_dtype=float,
            wave_speed=t.speed,
            nthreads=self.nthreads,
            time_origin=obj.time_origin,
        )
        self.receivers.append((receiver, monitor))

    def add_far(self, obj, name, transform=None):
        t = self.trace
        outputs = output._ksir_outputs(
            obj.outputs,
            ("Etheta", "Ephi"),
            CARTESIAN_OUTPUTS + SPHERICAL_OUTPUTS,
            "DGTD direct-time far field",
        )
        theta, phi = obj._angles(float)
        if transform is None:
            if t.omitted:
                raise ValueError("DGTD time-domain NTFF requires a closed surface")
            kind = EquivalentCurrentTimeMonitor
            options = dict(wave_speed=t.speed, impedance=t.impedance)
        else:
            from gprMax.ntff.layered_time import LayeredEquivalentCurrentTimeMonitor

            kind = LayeredEquivalentCurrentTimeMonitor
            options = dict(
                medium=t.medium,
                impulse_tolerance=transform.impulse_tolerance,
                max_impulses=transform.max_impulses,
            )
        monitor = kind.from_quadrature(
            name,
            t.xyz,
            t.normals,
            t.area,
            self.dt,
            self.steps,
            theta,
            phi,
            t.origin,
            real_dtype=float,
            nthreads=self.nthreads,
            **options,
        )
        self.minimum_samples = max(self.minimum_samples, monitor.minimum_collocated_samples)
        if self.minimum_samples > self.steps:
            raise ValueError("Time window too short for one complete DGTD retarded surface history")
        self.far.append((monitor, outputs, transform))

    def record(self, fields):
        if self.sample is None:
            self.sample = _bind_samples(fields, self.trace.indices)
        t = self.trace
        nodal = self.sample(fields).reshape(-1, t.n, 6)
        if not np.isfinite(nodal).all():
            raise FloatingPointError("Nonfinite DGTD time-domain surface samples")
        # A sparse multiplication projects all six traces. Matrix columns are
        # the nodes of the selected elements, independent of the full mesh.
        if not self.count:
            from scipy.sparse import csr_matrix

            def projection(basis):
                cols = (t.rows[:, None] * t.n + np.arange(t.n)).ravel()
                offsets = np.arange(len(t.rows) + 1) * t.n
                return csr_matrix(
                    (basis.ravel(), cols, offsets), shape=(len(t.rows), len(nodal) * t.n)
                )

            self.project = projection(t.basis)
            if self.receivers:
                self.gradient = projection(t.derivative)
        values = t.images.reflect(self.project @ nodal.reshape(-1, 6))
        if self.receivers:
            derivative = t.images.reflect(self.gradient @ nodal.reshape(-1, 6))
            for _, monitor in self.receivers:
                monitor.observe_collocated(self.count, values, derivative)
        for monitor, _, _ in self.far:
            monitor.observe_collocated(self.count, values)
        self.count += 1

    def write(self, root):
        parent = root.require_group(f"ntff/{self.trace.surface.ID}")
        for receiver, monitor in self.receivers:
            result = monitor.finish_collocated(self.count)
            group = parent.create_group(f"time/{receiver.id}")
            _metadata(group, monitor, result)
            self.trace.images.write(group)
            group.attrs["time_origin"] = result.time_origin
            for key in ("time_origins", "valid_lengths", "fully_supported_lengths"):
                group[key] = getattr(result, key)
            receiver.write_fields(group, result.fields, time=True)
        for monitor, outputs, transform in self.far:
            result = monitor.finish_collocated(self.count)
            group = parent.create_group(f"time_far_field/{monitor.name}")
            _metadata(group, monitor, result)
            self.trace.images.write(group)
            group.attrs.update(
                formulation="equivalent_current_1997",
                coordinate_system="spherical",
                range_normalized=True,
                interpolation="linear",
                origin=self.trace.origin,
                outputs=np.asarray(outputs, dtype="S20"),
            )
            group["theta"], group["phi"] = result.theta, result.phi
            group["directions"] = result.directions
            if transform is not None:
                from .layered_ntff import write_time_metadata

                write_time_metadata(group, monitor, transform)
            fields = group.create_group("fields")
            for name, values in _far_components(monitor, result):
                if name in outputs:
                    fields[name] = values


def compile_observers(children, surfaces, make_trace, dt, steps, nthreads):
    """Bind declarations once, projecting shared 3D traces for each formulation."""
    kinds = (output.KSIRTimeRx, output.NTFFTimeFarField, output.NTFFLayeredTimeFarField)
    layered = {obj.ID: obj for obj in children if isinstance(obj, output.NTFFLayeredTimeTransform)}
    observers = {}
    names = {}
    for obj in children:
        if not isinstance(obj, kinds):
            continue
        transform = None
        if isinstance(obj, output.NTFFLayeredTimeFarField):
            transform = layered.get(obj.transform_id)
            if transform is None:
                raise ValueError(f"Unknown DGTD layered time transform {obj.transform_id!r}")
            surface_id = transform.surface_id
        else:
            surface_id = obj.surface_id
        if surface_id not in surfaces:
            raise ValueError(f"Unknown DGTD time-domain surface {surface_id!r}")
        key = (surface_id, transform.ID if transform else None)
        if key not in observers:
            derivative = transform is None and any(
                isinstance(o, output.KSIRTimeRx) and o.surface_id == surface_id for o in children
            )
            trace = make_trace(surfaces[surface_id], derivative, transform)
            observers[key] = TimeSurface(trace, dt, steps, nthreads)
        if isinstance(obj, output.KSIRTimeRx):
            observers[key].add_receiver(obj)
        else:
            used = names.setdefault(surface_id, set())
            name = output.validate_identifier("DGTD time far field", obj.ID or f"ff{len(used) + 1}")
            if name in used:
                raise ValueError(f"Duplicate DGTD time far-field ID {name!r}")
            used.add(name)
            observers[key].add_far(obj, name, transform)
    return tuple(observers.values())
