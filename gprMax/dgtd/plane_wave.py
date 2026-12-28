"""Retarded plane-wave traces for a closed tetrahedral TF/SF interface."""

import numpy as np
from scipy.sparse import coo_matrix

from gprMax.user_objects.cmds_multiuse import (
    DiscretePlaneWaveAngles,
    DiscretePlaneWaveAxial,
    DiscretePlaneWaveVector,
    _validate_dpw_precompute,
)

from .study import scaled_waveform

PLANE_WAVES = (DiscretePlaneWaveAngles, DiscretePlaneWaveAxial, DiscretePlaneWaveVector)


def box_planes(obj):
    lo, hi = (np.asarray(obj.kwargs[key], dtype=float) for key in ("p1", "p2"))
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or not np.all(np.isfinite([lo, hi]))
        or np.any(hi <= lo)
    ):
        raise ValueError("A DGTD TF/SF source requires two strictly ordered 3D corners")
    for axis in range(3):
        for bound in (lo[axis], hi[axis]):
            a, b = lo.copy(), hi.copy()
            a[axis] = b[axis] = bound
            yield a.tolist(), b.tolist()


def wave_axes(obj):
    p = obj.kwargs
    if isinstance(obj, DiscretePlaneWaveAngles):
        theta, phi = p["theta"], p["phi"]
        if not (0 <= theta <= 180 and 0 <= phi <= 360):
            raise ValueError("DGTD plane wave requires theta in [0,180] and phi in [0,360]")
        theta, phi = np.deg2rad([theta, phi])
    else:
        if isinstance(obj, DiscretePlaneWaveAxial):
            axis = str(p["axis"]).lower()
            if axis not in ("x", "y", "z"):
                raise ValueError("DGTD axial plane wave requires axis x, y, or z")
            direction = np.eye(3)["xyz".index(axis)]
        else:
            direction = np.asarray(p["m_vec"], dtype=float)
            if (
                direction.shape != (3,)
                or not np.isfinite(direction).all()
                or not direction.any()
                or np.any(direction != np.rint(direction))
            ):
                raise ValueError("m_vec must contain three finite integers and have nonzero length")
            # Equal phase increments on unequal Yee edges correspond to
            # different physical wave numbers. Native DG uses physical axes.
            spacing = getattr(obj, "_dgtd_reference_spacing", None)
            if spacing is not None:
                direction = direction / spacing
        phi = np.arctan2(direction[1], direction[0])
        theta = np.arctan2(np.hypot(*direction[:2]), direction[2])
    psi = p["psi"]
    if not 0 <= psi <= 360:
        raise ValueError("DGTD plane-wave polarization psi must be in [0,360]")
    psi = np.deg2rad(psi)
    radial = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    etheta = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
    ephi = np.array([-np.sin(phi), np.cos(phi), 0])
    return radial, -np.cos(psi) * ephi - np.sin(psi) * etheta


def interface_faces(op, obj, label="DGTD TF/SF box"):
    """Locate both traces and verify that all six specified rectangles are complete."""
    planes = list(box_planes(obj))
    lo, hi = (np.asarray(obj.kwargs[key]) for key in ("p1", "p2"))
    tol = max(np.max(hi - lo) * 1e-9, np.max(np.abs([lo, hi])) * 1e-14)
    physical = op.xyz[: op.physical_count]
    mapped = getattr(op, "curved", None) is not None
    if mapped:
        physical = op.geometry_nodes[: op.physical_count]
    inside = np.all((physical >= lo - tol) & (physical <= hi + tol), axis=(1, 2))
    other = op.plus[: op.physical_count, :, 0] // op.n
    physical_neighbor = (other >= 0) & (other < op.physical_count)
    k, f = np.where(
        physical_neighbor & (inside[:, None] != inside[np.clip(other, 0, op.physical_count - 1)])
    )
    if mapped:
        from .geometry import face_geometry, geometry_basis, quadrature

        # Check every geometry node for coplanarity. Even a planar face
        # may have a nonuniform map and need a variable area weight.
        q = op.geometry_order
        triangles = physical[k[:, None], geometry_basis(q).faces[f]]
        bary, weights = quadrature(2, 2 * (q - 1))
        _, _, jac = face_geometry(op, k, f, bary)
        areas = jac @ weights
    else:
        ids = np.array([np.delete(np.arange(4), i) for i in range(4)])
        triangles = op.xyz[k[:, None], ids[f]]
        areas = 0.5 * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
        )
    found = np.zeros(len(k), bool)
    for i, (a, b) in enumerate(planes):
        axis = i // 2
        mask = np.all(np.abs(triangles[:, :, axis] - a[axis]) <= tol, axis=1)
        found |= mask
        expected = np.delete(np.asarray(b) - a, axis).prod()
        if not np.isclose(areas[mask & inside[k]].sum(), expected, atol=1e-8 * expected, rtol=0):
            raise ValueError(f"{label} needs six complete, conformal interior mesh surfaces")
    if not np.all(found):
        raise ValueError(f"{label} cuts through tetrahedra")
    return k, f, np.where(inside[k], 1.0, -1.0)


def _metal_incident(backend, wave, delay, matrix, dofs, rhs):
    """Bind a retarded trace and its sparse lift for either mesh dimension."""
    # The dispatch order serialises the shared scratch across stages and tiers.
    cache = backend.incident_tables
    if wave not in cache:
        profile = wave.profile
        table = wave.table if profile is None else profile.trace
        if table.size > np.iinfo(np.int32).max:
            raise ValueError("DGTD incident table exceeds Metal index range")
        # Split whole and fractional samples before casting to float to preserve
        # the substep resolution of long delays and late observation times.
        units = (delay if profile is None else profile.arrival - wave.start) / wave.dt
        whole = np.floor(units)
        delays = backend.buffer(np.column_stack((whole, units - whole)))
        samples = backend.zeros(matrix.shape[1])
        if profile is None:
            sample = backend.kernel(
                "dgtd_incident_trace", samples.size, delays, backend.buffer(table), samples,
                len(table), *divmod((wave.stop - wave.start) / wave.dt, 1.0),
            )
        else:
            sample = backend.kernel(
                "dgtd_profile_trace", samples.size, delays, backend.buffer(table), samples,
                len(table), samples.size,
            )
        cache[wave] = samples, sample
    samples, sample = cache[wave]
    correction = backend.zeros(len(dofs))
    project = backend.matrix(matrix, samples, correction)
    add = backend.kernel("dgtd_tfsf_lift", len(dofs), backend.buffer(dofs), correction, rhs)

    def stage(t, step=0.0):
        sample(*divmod((t - wave.start) / wave.dt, 1.0), step / wave.dt)
        project()
        add()

    return stage


class PlaneWave:
    def __init__(self, obj, op, backend, rhs, waveforms, dt, duration, pml_nodes, *, layout=None):
        p = obj.kwargs
        _validate_dpw_precompute(obj, p.get("precompute", True))
        if any(key in p for key in ("termination", "pml_cells", "pml_order", "pml_r0_db")):
            raise ValueError(
                "Auxiliary Yee-line termination options do not apply to a retarded DGTD plane wave"
            )
        self.lo, self.hi = (np.asarray(p[key]) for key in ("p1", "p2"))
        self.direction, electric = wave_axes(obj)
        self.electric = electric
        k, f, sign = interface_faces(op, obj)
        self.elements = np.unique(k)
        medium = op.medium[k[0]]
        self.profile = None
        profiled = not np.all(op.medium[k] == medium) or medium[2:4].any() or op.bulk.special[k].any()
        if np.intersect1d(self.elements, np.asarray(pml_nodes, dtype=int) // op.n).size:
            raise ValueError("DGTD TF/SF faces must be outside PML")
        if not isinstance(obj, DiscretePlaneWaveAxial):
            material = p.get("material_id", "free_space")
            if any(
                m.ID != material
                for group in np.unique(op.bulk.groups[k])
                for m in op.bulk.axes[group]
            ):
                raise ValueError(
                    "DGTD TF/SF material_id must match the medium on both sides of its box"
                )
        self.speed, z = np.sqrt(medium[0] * medium[1]), medium[4]
        self.impedance = z
        self.origin = np.where(self.direction >= 0, self.lo, self.hi)
        if p["waveform_id"] not in waveforms:
            raise ValueError(f"Unknown DGTD plane-wave waveform {p['waveform_id']!r}")
        if (p.get("start") is None) != (p.get("stop") is None):
            raise ValueError("Supply both start and stop for a DGTD plane wave")
        self.start = 0.0 if p.get("start") is None else float(p["start"])
        self.stop = duration if p.get("stop") is None else float(p["stop"])
        if (
            not np.isfinite([self.start, self.stop]).all()
            or self.start < 0
            or self.stop <= self.start
        ):
            raise ValueError("DGTD plane-wave start and stop must specify a positive time interval")
        self.dt = dt
        wave = scaled_waveform(obj, waveforms[p["waveform_id"]])
        self.active = getattr(wave, "amp", 1.0) != 0
        # The retarded-trace kernels read doubles, even for integer impulses.
        self.table = np.array(
            [wave.calculate_value(i * dt, dt) for i in range(2 + int(np.ceil(duration / dt)))],
            dtype=np.float64,
        )
        if not np.isfinite(self.table).all():
            raise ValueError("Plane-wave waveform contains nonfinite values")
        if getattr(op, "curved", None) is None:
            face_xyz = op.ref.nodes[op.ref.faces[f]] @ op.xyz[k]
            lift = op.ref.lift[f] * op.faces[k, f, 3, None, None]
        else:
            from .geometry import face_geometry, face_lifts

            face_xyz, _, _ = face_geometry(op, k, f, op.ref.triangle.nodes)
            lift = face_lifts(op, k, f)
        delay = ((face_xyz - self.origin) @ self.direction / self.speed).ravel()
        normal = op.faces[k, f, :3]
        et = electric - (normal @ electric)[:, None] * normal
        # Add the incident state to the neighbour on the total-field side.
        # Reverse the correction on the scattered-field side.
        # The total/scattered jump uses the same flux as the unforced face.
        # Centered faces have only the two cross-field terms.
        penalty = (op.wall[k, f, 0] >= 0)[:, None]
        nh = np.cross(normal, np.cross(self.direction, electric))
        if profiled:
            from .incident_profile import bind_volume_profile

            self.stage = bind_volume_profile(
                self, op, backend, rhs, k, sign, face_xyz, lift, normal, et, nh, penalty,
                layout=layout,
            )
            return
        dq = (penalty * et + nh) / (2 * z)
        de = -0.5 * np.cross(normal, et + penalty * nh)
        coeff = np.column_stack((medium[0] * dq, medium[1] * de))
        coeff *= sign[:, None]
        values = lift[:, :, None, :] * coeff[:, None, :, None]
        ids, local = np.unique(k, return_inverse=True)
        rows = local[:, None, None] * op.n * 6 + np.arange(op.n * 6).reshape(1, op.n, 6)
        cols = np.arange(len(delay)).reshape(len(k), 1, 1, op.nf)
        matrix = coo_matrix(
            (
                values.ravel(),
                (
                    np.broadcast_to(rows[:, :, :, None], values.shape).ravel(),
                    np.broadcast_to(cols, values.shape).ravel(),
                ),
            ),
            shape=(len(ids) * op.n * 6, len(delay)),
        ).tocsr()
        matrix.eliminate_zeros()
        starts = ids * op.n if layout is None else layout.starts(ids)
        dofs = (starts[:, None] * 6 + np.arange(op.n * 6)).astype(np.int32).ravel()
        if hasattr(rhs, "gpudata"):
            from pycuda.elementwise import ElementwiseKernel

            ga = backend.gpuarray
            delays = ga.to_gpu(delay)
            table = ga.to_gpu(self.table)
            indices = ga.to_gpu(dofs)
            samples, correction = backend.zeros(len(delay)), backend.zeros(len(dofs))
            project = backend.matrix(matrix, samples, correction)
            sample = ElementwiseKernel(
                "double *s, const double *delay, const double *table, double t, double dt, "
                "double span, int count, double step",
                """
                double u=t-delay[i];
                double x=fmax(0.,u)/dt;
                int j=(int)floor(x);
                double value=0.;
                if (j<count-1 && u<=span) {
                    double a=x-j;
                    if (!step) {
                        if (u>=0.) value=table[j]+a*(table[j+1]-table[j]);
                    } else {
                        double b=fmin(step,span-u);
                        double w=(b-fmax(0.,-u))/dt;
                        if (w>0.) {
                            double v=fmin(w,1.-a);
                            value=v*(table[j]+(a+0.5*v)*(table[j+1]-table[j]));
                            if (w>v && j+2<count)
                                value+=(w-v)*(table[j+1]+0.5*(w-v)*(table[j+2]-table[j+1]));
                            value*=dt/step;
                        }
                    }
                }
                s[i]=value;
                """,
                "dgtd_incident_trace",
            )
            add = ElementwiseKernel(
                "const int *ids, const double *v, double *out",
                "out[ids[i]]+=v[i]",
                "dgtd_tfsf_lift",
            )

            def stage(t, step=0.0):
                sample(
                    samples,
                    delays,
                    table,
                    t - self.start,
                    dt,
                    self.stop - self.start,
                    np.int32(len(self.table)),
                    float(step),
                )
                project()
                add(indices, correction, rhs)

        elif not isinstance(rhs, np.ndarray):
            stage = _metal_incident(backend, self, delay, matrix, dofs, rhs)
        else:
            self.lifts = [(dofs, matrix, delay)]

            def stage(t, step=0.0):
                values = self.mean(t - delay, step) if step else self.amplitude(t - delay)
                rhs[dofs] += matrix @ values

        self.stage = stage

    def amplitude(self, time):
        u = np.asarray(time) - self.start
        x = np.clip(u / self.dt, 0, len(self.table) - 1)
        j = x.astype(np.intp)
        value = self.table[j] + (x - j) * (
            self.table[np.minimum(j + 1, len(self.table) - 1)] - self.table[j]
        )
        return np.where((u >= 0) & (u <= self.stop - self.start), value, 0.0)

    def mean(self, time, step):
        """Integrate the clipped retarded signal over at most one table spacing.

        Each face node has a different delay. Split at its next knot and
        integrate each linear piece at its midpoint, including partial gates.
        """
        u = np.asarray(time) - self.start
        width = np.minimum(step, self.stop - self.start - u) - np.maximum(0.0, -u)
        width = np.maximum(0.0, width) / self.dt
        x = np.clip(u / self.dt, 0, len(self.table) - 1)
        j = x.astype(np.intp)
        a = x - j
        first = np.minimum(width, 1.0 - a)
        last = width - first
        v0 = self.table[j]
        v1 = self.table[np.minimum(j + 1, len(self.table) - 1)]
        v2 = self.table[np.minimum(j + 2, len(self.table) - 1)]
        integral = first * (v0 + (a + 0.5 * first) * (v1 - v0))
        integral += last * (v1 + 0.5 * last * (v2 - v1))
        return integral * (self.dt / step)


def bind_plane_waves(
    children, op, backend, rhs, waveforms, dt, duration, *, ab=None, pml_nodes=(), layout=None
):
    declarations = [obj for obj in children if isinstance(obj, PLANE_WAVES)]
    if not declarations:
        return []
    for port in (o.kwargs for o in children if type(o).__name__ == "EigenmodePort"):
        aperture = np.asarray([port["p1"], port["p2"]])
        lo, hi = aperture.min(axis=0), aperture.max(axis=0)
        for obj in declarations:
            for a, b in box_planes(obj):
                if np.all(np.maximum(a, lo) <= np.minimum(b, hi)):
                    raise ValueError(
                        f"Eigenmode port {port['port']} aperture intersects a DGTD TF/SF face"
                    )
    waves = [
        PlaneWave(obj, op, backend, rhs, waveforms, dt, duration, pml_nodes, layout=layout)
        for obj in declarations
    ]
    if ab is not None:
        for wave in waves:
            ab.strides[wave.elements] = 1
    return waves
