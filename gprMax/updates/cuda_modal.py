"""CUDA coupling of modal ports, virtual waveguides, and impedance surfaces."""

from string import Template

import numpy as np

from gprMax import config


def modal_rows(grid, source):
    """Index the same staggered electric TF/SF sheet as the dense modal kernel.

    The dense update has zero curl coefficient at a held edge. On these edges
    the impressed magnetic jump contributes A / (den * dn) to the solved E
    increment, as in ImpedanceSurfaceSystem.capture_modal_source.
    """
    system = grid.impedance_surfaces
    normal = source.normal_axis
    u, v = source.transverse_axes
    u0, v0 = source.transverse_start
    u1, v1 = source.transverse_stop
    component = system.edge_info[:, 0]
    xyz = system.edge_info[:, 1:4]
    rows = np.flatnonzero(
        (component != normal)
        & (xyz[:, normal] == source.plane_index)
        & (xyz[:, u] >= u0)
        & (xyz[:, u] <= u1 - (component == u))
        & (xyz[:, v] >= v0)
        & (xyz[:, v] <= v1 - (component == v))
    )
    component = component[rows]
    magnetic = 3 - normal - component
    nu, nv = u1 - u0, v1 - v0
    profile = (magnetic * (nu + 1) + xyz[rows, u] - u0) * (nv + 1) + xyz[rows, v] - v0
    areas = np.array([np.prod(np.delete(grid.dl, axis)) for axis in range(3)])
    sign = np.where((component - normal) % 3 == 1, 1, -1)
    scale = sign * system.edge_fraction[rows] * areas[component] * system.edge_runtime[rows, 1]
    return (
        np.column_stack((rows, profile)).astype(np.int32),
        (scale / grid.dl[normal]).astype(system.edge_runtime.dtype),
    )


def aperture_copies(guide):
    """Return component and flat source/target offsets for each aperture copy.

    Only tangential H samples read by the sparse solve need to be gathered.
    Both signs use the upper padding layer in the auxiliary grid. Normal H
    there is a real Yee sample owned by the regular aperture kernel.
    """
    normal = guide.normal_axis
    length = guide.spec.length_cells
    system = guide.aux_grid.impedance_surfaces
    main_shape = np.asarray(guide.main_grid.size) + 1
    aux_shape = np.asarray(guide.aux_grid.size) + 1
    offset = np.zeros(3, dtype=np.int64)
    offset[list(guide.transverse_axes)] = (guide.u0, guide.v0)

    def offsets(points, magnetic):
        aux = np.ravel_multi_index(points[:, 1:4].T, aux_shape)
        main = np.ravel_multi_index((points[:, 1:4] + offset).T, main_shape)
        source, target = (main, aux) if magnetic else (aux, main)
        return np.column_stack((points[:, 0], source, target)).astype(np.uintp)

    h = system.h_info
    h = np.unique(h[(h[:, 0] != normal) & (h[:, normal + 1] == length)], axis=0)
    offset[normal] = guide.plane_index - int(guide.direction_sign < 0) - length
    magnetic = offsets(h, True)
    offset[normal] = guide.plane_index - (length if guide.direction_sign > 0 else 0)
    electric = offsets(system.edge_info[guide._impedance_deposit_indices], False)
    return magnetic, electric


_KERNELS = Template(
    """
__global__ void modal_delta(int count, int basis_offset, $REAL envelope,
                            const int2 *rows, const $REAL *scale,
                            const $REAL *profiles, $REAL *delta_e) {
    $CUDA_IDX
    if (i >= count) return;
    int2 row = rows[i];
    delta_e[row.x] += scale[i] * envelope * profiles[basis_offset + row.y];
}

__global__ void aperture_copy(int count, const size_t *rows,
                              const $REAL *sx, const $REAL *sy, const $REAL *sz,
                              $REAL *dx, $REAL *dy, $REAL *dz) {
    $CUDA_IDX
    if (i >= count) return;
    size_t c = rows[3*i], src = rows[3*i+1], dst = rows[3*i+2];
    if (c == 0) dx[dst] = sx[src];
    else if (c == 1) dy[dst] = sy[src];
    else dz[dst] = sz[src];
}
"""
)


def _kernel(updates, name, signature):
    module = updates.source_module(
        _KERNELS.substitute(updates.subs_func), options=config.sim_config.devices["nvcc_opts"]
    )
    kernel = module.get_function(name)
    kernel.prepare(signature)
    return kernel


def _launch(kernel, count, *args):
    kernel.prepared_call(((count + 127) // 128, 1, 1), (128, 1, 1), count, *args)


class ModalCorrections:
    """Project incident H onto the compact, shared set of driven edges."""

    def __init__(self, updates, projections):
        upload = updates.grid.gpuarray.to_gpu
        self.delta = updates.impedance.delta_e
        # Several modes may drive the same row. Their launches are ordered
        # in the same stream, so each sees all preceding increments.
        slots = np.empty(updates.grid.impedance_surfaces.edge_count, dtype=np.int32)
        slots[updates.impedance.delta_rows] = np.arange(self.delta.size, dtype=np.int32)
        self.sources = {}
        for source, (rows, scale) in projections.items():
            rows[:, 0] = slots[rows[:, 0]]
            self.sources[source] = upload(rows), upload(scale)
        self.kernel = _kernel(updates, "modal_delta", "ii" + updates.grid.Ex.dtype.char + "PPPP")

    def add(self, source, basis_offset, envelope):
        if source not in self.sources:
            return
        rows, scale = self.sources[source]
        _launch(
            self.kernel,
            scale.size,
            basis_offset,
            envelope,
            rows.gpudata,
            scale.gpudata,
            source.device_magnetic_profiles.gpudata,
            self.delta.gpudata,
        )


class ImpedanceApertures:
    """Exchange sparse interface samples between grids sharing one CUDA context."""

    def __init__(self, updates):
        upload = updates.grid.gpuarray.to_gpu
        self.kernel = _kernel(updates, "aperture_copy", "i" + 7 * "P")
        self.guides = {
            guide: tuple(upload(rows) if len(rows) else None for rows in aperture_copies(guide))
            for guide in updates.grid.virtual_waveguides
            if guide._impedance_edges
        }

    def _copy(self, rows, source, target):
        if rows is not None:
            _launch(self.kernel, rows.shape[0], rows.gpudata, *source, *target)

    def update(self, guide, main_fields, aux_fields):
        magnetic, electric = self.guides[guide]
        self._copy(magnetic, main_fields[3:], aux_fields[3:])
        guide.aux_updates.update_impedance_surfaces()
        self._copy(electric, aux_fields[:3], main_fields[:3])


_DISPERSIVE_KERNELS = Template(
    """
__global__ void save_aperture(int count, const size_t *rows,
                              const $REAL *ex, const $REAL *ey, const $REAL *ez, $REAL *old) {
    $CUDA_IDX
    if (i >= count) return;
    size_t c = rows[4*i], j = rows[4*i+1];
    old[i] = (c == 0 ? ex : (c == 1 ? ey : ez))[j];
}

__global__ void update_aperture(int count, const size_t *rows, const $REAL *old,
                                int poles, int stride, const $REAL *coeffs,
                                const $COMPLEX *disp, $COMPLEX *tx, $COMPLEX *ty, $COMPLEX *tz,
                                $REAL *ex, $REAL *ey, $REAL *ez,
                                $REAL *mx, $REAL *my, $REAL *mz) {
    $CUDA_IDX
    if (i >= count) return;
    size_t c = rows[4*i], j = rows[4*i+1], m = rows[4*i+2], material = rows[4*i+3];
    $REAL *aux = (c == 0 ? ex : (c == 1 ? ey : ez));
    $REAL *main_e = (c == 0 ? mx : (c == 1 ? my : mz));
    $COMPLEX *history = (c == 0 ? tx : (c == 1 ? ty : tz));
    $REAL phi = 0;
    for (int p = 0; p < poles; ++p) {
        size_t t = (size_t)p * stride + j;
        size_t k = IDX2D_MATDISP(material, 3*p);
        phi += GPRMAX_CREAL(disp[k] * history[t]);
        history[t] = disp[k+1] * history[t] + disp[k+2] * old[i];
    }
    $REAL e = aux[j] - coeffs[IDX2D_MAT(material,4)] * phi;
    aux[j] = main_e[m] = e;
    for (int p = 0; p < poles; ++p)
        history[(size_t)p * stride + j] -= disp[IDX2D_MATDISP(material, 3*p+2)] * e;
}
"""
)


class DispersiveApertures:
    """Complete the missing tangential bulk ADE at a split guide boundary.

    Aperture E is updated outside the auxiliary volume kernel. Save just
    those old values required by the A/B recurrence and use the auxiliary
    material tables and histories. Held impedance rows have no bulk poles.
    """

    def __init__(self, updates):
        gpuarray = updates.grid.gpuarray
        source = updates.knl_common + _DISPERSIVE_KERNELS.substitute(
            updates.subs_func, COMPLEX=updates.grid.dispersiveCdtype
        )
        module = updates.source_module(source, options=config.sim_config.devices["nvcc_opts"])
        self.save_kernel = module.get_function("save_aperture")
        self.save_kernel.prepare("i" + 5 * "P")
        self.update_kernel = module.get_function("update_aperture")
        self.update_kernel.prepare("iPPii" + 11 * "P")
        self.guides = {}
        for guide in updates.grid.virtual_waveguides:
            if not guide._dispersive_aperture:
                continue
            aux = guide.aux_grid
            entries = []
            for component, points, targets, *_ in guide._dispersive_aperture:
                indices = np.ravel_multi_index(points, aux.Ex.shape)
                targets = np.ravel_multi_index(targets, updates.grid.Ex.shape)
                ids = aux.ID[(component,) + points]
                entries.append(
                    np.column_stack((np.full_like(ids, component), indices, targets, ids))
                )
            rows = np.concatenate(entries).astype(np.uintp)
            self.guides[guide] = gpuarray.to_gpu(rows), gpuarray.empty(len(rows), aux.Ex.dtype)

    def save(self, guide, aux_fields):
        rows, old = self.guides[guide]
        _launch(self.save_kernel, old.size, rows.gpudata, *aux_fields[:3], old.gpudata)

    def update(self, guide, main_fields, aux_fields):
        aux = guide.aux_grid
        rows, old = self.guides[guide]
        _launch(
            self.update_kernel,
            old.size,
            rows.gpudata,
            old.gpudata,
            aux.maxpoles,
            aux.Ex.size,
            aux.updatecoeffsE_dev.gpudata,
            aux.updatecoeffsdispersive_dev.gpudata,
            aux.Tx_dev.gpudata,
            aux.Ty_dev.gpudata,
            aux.Tz_dev.gpudata,
            *aux_fields[:3],
            *main_fields[:3],
        )
