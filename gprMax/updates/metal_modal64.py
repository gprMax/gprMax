"""Binary64 TF/SF injection and modal DFTs on a shared Metal/OpenMP Yee grid."""

import numpy as np

from gprMax.eigenmode_device import eigenmode_source_profiles
from gprMax.eigenmode_ports import DFT_PHASE_REANCHOR_INTERVAL, _dft_phase_at_time

from .modal_geometry import modal_rows


def _plane_indices(grid, source, plane, extent):
    """Flatten one transverse Yee rectangle in the owning grid's axis order."""
    u, v = source.transverse_start
    du, dv = extent
    coordinates = list(np.ogrid[u : u + du, v : v + dv])
    coordinates.insert(source.normal_axis, plane)
    return np.ravel_multi_index(coordinates, grid.Ex.shape).ravel()


def _fields(device, owner, magnetic):
    prefix = "H" if magnetic else "E"
    return tuple(device.fields[prefix + "xyz"[axis]] for axis in owner.transverse_axes)


class _Sheet:
    """Bind one source's ragged tangential edges and any held SIBC edges."""

    def __init__(self, device, grid, source, profiles, magnetic):
        self.source, self.grid, self.magnetic = source, grid, magnetic
        axis = source.normal_axis
        direction = 1 if source.direction == "+" else -1
        plane = source.plane_index - int(magnetic and direction > 0)
        coefficients = grid.updatecoeffsH if magnetic else grid.updatecoeffsE
        indices, gains, bases = [], [], []
        for component in source.transverse_axes:
            # E is shorter along its own axis. H is shorter along the
            # other tangential axis. The normal sign reverses H injection.
            extent = tuple(
                size - int((component == tangent) != magnetic)
                for size, tangent in zip(profiles.shape[-2:], source.transverse_axes)
            )
            locations = _plane_indices(grid, source, plane, extent)
            ids = grid.ID[component + 3 * magnetic].ravel()[locations]
            sign = 1 if (component - axis) % 3 == 1 else -1
            if magnetic:
                sign *= -direction
            indices.append(locations)
            gains.append(sign * coefficients[ids, axis + 1])
            dual = 3 - axis - component
            bases.append(profiles[:, dual, : extent[0], : extent[1]].reshape(len(profiles), -1))

        first, dense = len(indices[0]), sum(map(len, indices))
        self.system = getattr(grid, "impedance_surfaces", None)
        self.rows = None
        if not magnetic and self.system is not None and self.system.edge_count:
            rows, scale = modal_rows(grid, source)
            if len(rows):
                self.rows = rows[:, 0]
                indices.append(self.rows)
                gains.append(scale)
                bases.append(profiles.reshape(len(profiles), -1)[:, rows[:, 1]])

        packed = np.concatenate(bases, axis=1)
        self.envelopes = source.broadband_e_envelopes if magnetic else source.broadband_h_envelopes
        if self.envelopes is not None:
            # CPU injection visits real and imaginary parts of each anchor in turn.
            packed = packed.reshape(2, -1, packed.shape[1]).swapaxes(0, 1).reshape(packed.shape)
        count = packed.shape[1]
        self.weights = device.zeros(len(profiles))
        self.delta = device.zeros(max(1, count - dense))
        self.weight_values = self.weights.get()
        self.delta_values = self.delta.get()
        self.dispatch = device.kernel(
            "modal_inject64",
            count,
            device.buffer(np.concatenate(indices).astype(np.uint64)),
            device.buffer(np.concatenate(gains)),
            device.buffer(np.ascontiguousarray(packed)),
            self.weights,
            *_fields(device, source, magnetic),
            self.delta,
            first,
            dense,
            count,
            len(profiles),
        )

    def inject(self, iteration):
        time = iteration * self.grid.dt
        if self.envelopes is None and not self.magnetic:
            time += self.source._magnetic_modal_time_offset(self.grid)
        if not self.source._source_is_active(time):
            return False
        if self.envelopes is None:
            self.weight_values[0] = self.source._waveform_value(time, self.grid)
        elif iteration < self.envelopes.shape[2]:
            self.weight_values[:] = self.envelopes[:, :, iteration].ravel()
        else:
            return False
        self.dispatch()
        return True

    def capture(self):
        if self.rows is None:
            return
        if getattr(self.system, "_pending_modal_delta", None) is None:
            self.system._pending_modal_delta = np.zeros(self.system.edge_count, float)
        self.system._pending_modal_delta[self.rows] += self.delta_values


class _Projection:
    """Bind staggered E and H samples for one monitor and its complete frequency bank."""

    def __init__(self, device, grid, monitor):
        self.monitor, self.dt = monitor, grid.dt
        owner = monitor.owner
        direction = 1 if owner.direction == "+" else -1
        plane = owner.plane_index
        hplane = plane - int(direction * monitor.magnetic_side < 0)
        nf, nm, nu, nv = monitor.conj_eu.shape
        indices = np.column_stack(
            [_plane_indices(grid, owner, level, (nu, nv)) for level in (plane, hplane)]
        )
        strides = np.array([grid.Ex.strides[i] // grid.Ex.itemsize for i in owner.transverse_axes])
        width = 16
        points = nu * nv
        tiles = (points + width - 1) // width
        partial = device.zeros(4 * nf * nm * tiles)
        self.project = device.kernel(
            "modal_project64",
            nf * nm * tiles,
            device.buffer(indices.astype(np.uint64)),
            device.buffer(strides.astype(np.uint64)),
            *_fields(device, owner, False),
            *_fields(device, owner, True),
            *(
                device.buffer(a.view(float))
                for a in (monitor.conj_eu, monitor.conj_ev, monitor.conj_hu, monitor.conj_hv)
            ),
            partial,
            points,
            tiles,
            width,
        )
        factor = np.float64(0.5 * monitor.handedness * monitor.measure * grid.dt)
        phase = np.column_stack(
            (monitor.electric_phase, monitor.magnetic_phase, monitor.phase_step)
        )
        self.phases = device.buffer(phase.view(float))
        self.electric = device.buffer(monitor.electric_dft.view(float))
        self.magnetic = device.buffer(monitor.magnetic_dft.view(float))
        self.phase_values = self.phases.get().view(complex).reshape(nf, 3)
        self.e_values = self.electric.get().view(complex).reshape(nf, nm)
        self.h_values = self.magnetic.get().view(complex).reshape(nf, nm)
        self.integrate = device.kernel(
            "modal_dft64",
            nf,
            partial,
            self.phases,
            self.electric,
            self.magnetic,
            factor.tobytes(),
            (direction * factor).tobytes(),
            nm,
            tiles,
        )

    def observe(self, iteration):
        if iteration != self.monitor._next_iteration:
            raise ValueError(
                f"expected eigenmode DFT iteration {self.monitor._next_iteration}, received {iteration}"
            )
        self.project()
        self.integrate()

    def publish(self):
        monitor = self.monitor
        monitor._next_iteration += 1
        if monitor._next_iteration % DFT_PHASE_REANCHOR_INTERVAL == 0:
            for slot, delay in enumerate((0, 0.5)):
                self.phase_values[:, slot] = _dft_phase_at_time(
                    monitor.frequency, (monitor._next_iteration + delay) * self.dt, np.complex128
                )
        monitor.electric_phase[:] = self.phase_values[:, 0]
        monitor.magnetic_phase[:] = self.phase_values[:, 1]
        monitor.electric_dft[:] = self.e_values
        monitor.magnetic_dft[:] = self.h_values


class Modal64:
    """Use binary64 Metal arithmetic for each grid's source sheets and port observations."""

    def __init__(self, device, grid):
        self.device = device
        self.e_sheets, self.h_sheets = [], []
        for source in grid.eigenmodesources:
            e, h = eigenmode_source_profiles(source)
            self.e_sheets.append(_Sheet(device, grid, source, h, False))
            self.h_sheets.append(_Sheet(device, grid, source, e, True))
        self.projections = [_Projection(device, grid, m) for m in grid.eigenmodeports]

    def electric(self, iteration):
        """Apply incident H and return held-edge jumps for the implicit SIBC solve."""
        active = [sheet for sheet in self.e_sheets if sheet.inject(iteration)]
        if active:
            self.device.sync()
            for sheet in active:
                sheet.capture()

    def magnetic(self, iteration):
        """Apply incident E before either magnetic sampling or guide coupling."""
        if self.h_sheets:
            for sheet in self.h_sheets:
                sheet.inject(iteration)
            self.device.sync()

    def observe(self, iteration):
        """Project E(n) and H(n+1/2) and advance the complex DFT phases."""
        if self.projections:
            for projection in self.projections:
                projection.observe(iteration)
            self.device.sync()
            for projection in self.projections:
                projection.publish()
