"""Physical scan offsets and weak point-current loads for DGTD."""

from copy import copy

import numpy as np

from gprMax.user_objects import cmds_multiuse as multi
from gprMax.user_objects import cmds_singleuse as single

from .field_monitors import COMPONENTS, FieldLocator
from .geometry import mass_matrices
from .native_ports import _lift, _row
from .rk4 import RK_A, RK_B, RK_C
from .study import scaled_waveform


def stepped_objects(objects, mode, index):
    """Apply physical scan increments to private declarations once per model."""
    offsets = {}
    for obj in objects:
        if isinstance(obj, (single.SrcSteps, single.RxSteps)):
            step = np.asarray(obj.step_size, dtype=float)
            if step.shape != (3,) or not np.isfinite(step).all():
                raise ValueError("DGTD scan steps require three finite increments in metres")
            if mode is not None and step[mode.invariant_axis]:
                raise ValueError("2D DGTD scan steps must be finite and in-plane")
            offsets[type(obj)] = step * index
    if not offsets:
        return objects
    result = []
    for obj in objects:
        if isinstance(obj, (multi.HertzianDipole, multi.MagneticDipole)):
            step = offsets.get(single.SrcSteps)
        elif isinstance(obj, (multi.Rx, multi.RxArray)):
            step = offsets.get(single.RxSteps)
        else:
            step = None
        if step is not None:
            obj = copy(obj)
            for name in (
                ("lower_point", "upper_point") if isinstance(obj, multi.RxArray) else ("point",)
            ):
                setattr(obj, name, tuple(np.asarray(getattr(obj, name)) + step))
        result.append(obj)
    return result


def point_elements(op, points):
    """Price the same shared source cells that will run on the fine clock."""
    if hasattr(op, "perimeter"):
        from .monitors2d import _point, _source_cells

        axes = list(op.axes[:2])
        return np.concatenate([_source_cells(op, _point(op, point)[axes])[0] for point in points])
    return FieldLocator(op).containing(np.asarray(points, dtype=float))[1]


def point_sources(op, objects, waveforms, dt, *, verlet=False):
    """Compile once per shot. Only dipole scenes need a spatial search."""
    sources = [o for o in objects if isinstance(o, (multi.HertzianDipole, multi.MagneticDipole))]
    if not sources:
        return []
    locator = FieldLocator(op)
    return [PointSource(locator, obj, waveforms, dt, verlet) for obj in sources]


def current_moment(wave, start, stop, dt, time, step=0.0):
    """Instantaneous current or mean over a gated AB interval or Verlet shear."""
    if not step:
        return wave.calculate_value(time - start, dt) if start <= time <= stop else 0.0
    # An impulse has a second discontinuity one integration step after onset.
    # Clip both edges before quadrature, even when the gate spans many steps.
    if getattr(wave, "type", None) == "impulse":
        stop = min(stop, start + dt)
    left, right = max(time, start), min(time + step, stop)
    if right <= left:
        return 0.0
    # A two-point Gauss rule integrates a cubic on the active interval.
    midpoint = (left + right) / 2 - start
    radius = (right - left) * (3**0.5 / 6)
    return (right - left) / (2 * step) * (
        wave.calculate_value(midpoint - radius, dt) + wave.calculate_value(midpoint + radius, dt)
    )


def line_current(wave, start, stop, dt, time, interval=None):
    """Keep smooth RK stage values, integrating partial gates on the fine clock."""
    if interval is not None:
        if getattr(wave, "type", None) == "impulse":
            stop = min(stop, start + dt)
        if interval >= stop or interval + dt <= start:
            return 0.0
        if interval < start or interval + dt > stop:
            return current_moment(wave, start, stop, dt, interval, dt)
    return current_moment(wave, start, stop, dt, time)


def interval_currents(wave, start, stop, dt, intervals, startup, *, planar, step=None):
    """Mean load per AB interval or Verlet shear, keeping the fine waveform clock."""
    step = dt if step is None else step
    samples = np.empty(intervals)
    for i in range(intervals):
        time = i * step
        if i < startup:
            mean = residual = 0.0
            for a, b, c in zip(RK_A, RK_B, RK_C):
                stage = time + c * dt
                value = (
                    line_current(wave, start, stop, dt, stage, time)
                    if planar
                    else current_moment(wave, start, stop, dt, stage)
                )
                residual = a * residual + value
                mean += b * residual
        else:
            mean = current_moment(wave, start, stop, dt, time, step)
        samples[i] = mean
    return samples


class PointSource:
    """Current moment in A m (electric) or V m (magnetic), integrated over space.

    With a unit waveform the weak load paired with any test function is
    minus its value at the source. A point on a shared trace uses the mean
    over the adjacent elements of the same medium.
    """

    def __init__(self, locator, obj, waveforms, dt, verlet):
        op = locator.op
        self.position = np.asarray(obj.point, dtype=float)
        if self.position.shape != (3,) or not np.isfinite(self.position).all():
            raise ValueError("DGTD dipoles require three finite coordinates in metres")
        self.magnetic = isinstance(obj, multi.MagneticDipole)
        self.component = ("H" if self.magnetic else "E") + obj.polarisation
        if self.component not in COMPONENTS:
            raise ValueError("DGTD dipole polarisation must be x, y or z")
        self.dt = dt
        self.start = 0.0 if obj.start is None else obj.start
        self.stop = np.inf if obj.stop is None else obj.stop
        if not np.isfinite(self.start) or self.start < 0 or not self.stop > self.start:
            raise ValueError("Require nonnegative DGTD dipole start and a later stop")
        if obj.waveform_id not in waveforms:
            raise ValueError(f"Unknown DGTD dipole waveform {obj.waveform_id!r}")
        self.wave = scaled_waveform(obj, waveforms[obj.waveform_id])

        _, cells, bary = locator.containing(self.position[None])
        if not cells.size:
            raise ValueError(f"DGTD dipole {self.position} is outside the meshed field volume")
        locator.check_interior(cells, bary, f"DGTD dipole {self.position}")
        self.elements = cells
        basis = op.ref.basis(bary)
        weight = np.linalg.solve(mass_matrices(op, cells), basis[..., None])[..., 0]
        component = COMPONENTS.index(self.component)
        # Verlet inserts before the constitutive midpoint solve, which
        # supplies the directional correction to the reference inverse.
        # Standalone loads follow the bulk update and use the exact axis.
        if verlet:
            inverse = op.medium[cells, component // 3]
        else:
            inverse = op.bulk.inverse_mass(cells)[:, component]
        nodes = cells[:, None] * op.n + np.arange(op.n)
        self.row = _row(6 * nodes + component, -weight * inverse[:, None] / len(cells), op.size)

    def check_pml(self, op, pml_nodes):
        if len(pml_nodes) and np.intersect1d(self.elements, pml_nodes // op.n).size:
            raise ValueError(f"DGTD dipole {self.position} overlaps a PML element")

    def bind(self, backend, rhs, *, layout=None):
        """Keep device arrays on the solver instance, separate from reused geometry."""
        source = copy(self)
        row = self.row if layout is None else layout.row(self.row, lift=True)
        source.add = _lift(backend, rhs, row)
        return source

    def value(self, time):
        return self.drive(time)

    def drive(self, time, step=0.0):
        """Instantaneous RK drive or mean over an AB interval or Verlet shear."""
        return current_moment(self.wave, self.start, self.stop, self.dt, time, step)

    def stage(self, time, step=0.0):
        self.add(self.drive(time, step))

    def write(self, group, index):
        source = group.create_group(f"point_sources/src{index}")
        source.attrs.update(
            Position=self.position,
            component=self.component,
            waveform=self.wave.ID,
            start=self.start,
            stop=self.stop,
            normalization="integrated current moment",
            units="V m" if self.magnetic else "A m",
        )
        source.create_dataset("elements", data=self.elements)
