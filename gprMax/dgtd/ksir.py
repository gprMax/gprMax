"""Kirchhoff integrals from collocated traces on tetrahedral DG elements."""

from dataclasses import dataclass

import numpy as np

from gprMax.ntff.evaluator import (
    evaluate_exact_points_patches,
    evaluate_far_zone_patches,
    spherical_observation_points,
)
from gprMax.ntff.interface import (
    CARTESIAN_OUTPUTS,
    SPHERICAL_OUTPUTS,
    _project_frequency_fields,
    _project_time_fields,
    component_dependencies,
)
from gprMax.user_objects import cmds_output as output

from .geometry import geometry_basis, reference_points


def normal_weights(op, elements, xyz, basis, normals):
    """Rows for outward physical derivatives at the same points as the trace.

    For a reference interpolant u, d_n u = (J^{-1} n) . grad_ref u.
    In a curved cell each quadrature point has its own geometry Jacobian.
    """
    if getattr(op, "curved", None) is None:
        directions = np.einsum("qij,qj->qi", op.inverse[elements], normals)
    else:
        geometry = geometry_basis(op.geometry_order)
        directions = np.empty_like(normals)
        for start in range(0, len(xyz), 4096):
            block = slice(start, start + 4096)
            cells = elements[block]
            bary = reference_points(op, cells, xyz[block])
            gradient = geometry.basis(bary) @ geometry.derivative
            nodes = op.geometry_nodes[cells] - op.xyz[cells, :1]
            jac = np.einsum("dqi,qic->qcd", gradient, nodes)
            directions[block] = np.linalg.solve(jac, normals[block, :, None])[:, :, 0]
    # Differentiating at nodes then interpolating is exact in reference space.
    return sum(
        (basis @ derivative) * directions[:, axis, None]
        for axis, derivative in enumerate(op.ref.derivative)
    )


def nodal_spectrum(monitor):
    """Copy only the selected nodal DFTs on device backends, once after collection."""
    total = monitor.total
    if total is None:
        raise ValueError("DGTD NTFF transform has no field samples")
    if hasattr(total, "sums"):
        total = total.sums.get()
        if total.dtype == np.float32:  # Metal stores interleaved float2 bins.
            total = total.view(np.complex64)
    if not np.all(np.isfinite(total)):
        raise FloatingPointError("Nonfinite DGTD NTFF field spectrum")
    return total


def trace_phasors(monitor, *, include_jump=False):
    nodal = nodal_spectrum(monitor).reshape(len(monitor.frequencies), -1, monitor.n, 6)
    matrices = [monitor.basis, monitor.derivative]
    if include_jump:
        # Both blocks already differentiate along the same outward normal.
        # Undo the half weights before subtracting outside from inside.
        jump = 2 * monitor.derivative
        jump[:, monitor.n // 2 :] *= -1
        matrices.append(jump)
    return tuple(
        monitor.images.reflect(
            np.stack([np.einsum("qn,qnc->qc", matrix, f[monitor.rows]) for f in nodal])
        )
        for matrix in matrices
    )


def far_fields(
    positions, normals, area, frequencies, directions, traces, origin, speed, nthreads=1
):
    """Return range-normalized Cartesian E and H, each (frequency, direction, 3)."""
    field, derivative = traces
    values = np.stack(
        [
            evaluate_far_zone_patches(
                positions,
                normals,
                area,
                frequencies,
                directions,
                field[..., i],
                derivative[..., i],
                wave_speed=speed,
                origin=origin,
                nthreads=nthreads,
            )
            for i in range(6)
        ],
        axis=-1,
    )
    return values[..., :3], values[..., 3:]


@dataclass
class Receiver:
    """One named output with Cartesian points and optional projection angles."""

    id: str
    points: np.ndarray
    spherical: np.ndarray | None
    outputs: tuple

    @classmethod
    def from_request(cls, request, surface, origin, previous):
        if surface.omit_faces:
            raise ValueError("DGTD KSIR receivers need a closed NTFF surface")
        spherical = None
        allowed = CARTESIAN_OUTPUTS
        if isinstance(request, (output.KSIRFrequencyRxSpherical, output.KSIRTimeRxSpherical)):
            allowed = SPHERICAL_OUTPUTS
            spherical = output._ksir_spherical_coordinates(
                request.r, request.theta, request.phi, float
            )
            points = spherical_observation_points(origin, *spherical.T, degrees=True)
        elif isinstance(request, (output.KSIRFrequencyRxArray, output.KSIRTimeRxArray)):
            points = output._ksir_array_points(request.p1, request.p2, request.dl, float)
        else:
            points = output._ksir_points(request.position, float)
        if np.any(
            np.all((surface.lower_bound <= points) & (points <= surface.upper_bound), axis=1)
        ):
            raise ValueError("DGTD KSIR observation points must lie strictly outside the surface")
        outputs = output._ksir_outputs(request.outputs, allowed, allowed, "DGTD KSIR")
        identifier = output._ksir_output_id(previous, request.ID, "rx")
        if any(other.id == identifier for other in previous):
            raise ValueError(f"Duplicate DGTD KSIR receiver ID {identifier!r}")
        return cls(identifier, points, spherical, outputs)

    @property
    def output_id(self):
        return self.id

    def write_fields(self, group, values, *, time=False):
        group.attrs.update(
            coordinate_system="cartesian" if self.spherical is None else "spherical",
            range_normalized=False,
            outputs=np.asarray(self.outputs, dtype="S20"),
        )
        group["points"] = self.points
        if self.spherical is not None:
            group["spherical_coordinates"] = self.spherical
            project = _project_time_fields if time else _project_frequency_fields
            values = project(values, self.outputs, self.spherical[:, 1], self.spherical[:, 2])
        fields = group.create_group("fields")
        for name in self.outputs:
            fields[name] = values[name]

    def write_frequency(self, parent, monitor, traces):
        field, derivative = traces
        values = {}
        for name in component_dependencies(self.outputs):
            index = CARTESIAN_OUTPUTS.index(name)
            values[name] = evaluate_exact_points_patches(
                monitor.xyz,
                monitor.normals,
                monitor.area,
                monitor.frequencies,
                self.points,
                field[..., index],
                derivative[..., index],
                wave_speed=monitor.speed,
            )
        self.write_fields(parent.create_group(f"receivers/{self.id}"), values)
