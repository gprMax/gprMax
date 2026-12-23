"""Device-resident sparse surface-impedance updates for planar and 3D Yee grids.

Each warp handles edges with the same local curl and boundary model. For a
given pole its histories on adjacent edges are contiguous, even when the
next warp uses a different model order. A single kernel solves the E field
and advances the Foster and polarization states. Only setup and final
history export permute the original system's rows.
"""

from __future__ import annotations

from functools import partial
from string import Template

import numpy as np

from gprMax import config


def _stencil_dtype(real):
    """Layout shared by NumPy and the CUDA Stencil below."""
    return np.dtype(
        [
            ("h_offset", np.int64, 4),
            ("h_component", np.int32, 4),
            ("component", np.int32),
            ("h_count", np.int32),
            ("order", np.int32, 2),
            ("coefficient", np.int32, 2),
            ("poles", np.int32),
            ("frozen", np.int32),
            ("start", np.int32),
            ("size", np.int32),
            ("start_y", np.int32),
            ("start_p", np.int32),
            ("start_delta", np.int32),
            ("start_pml", np.int32),
            ("h_weight", real, 4),
            ("g_over_z", real, 2),
            ("inv_z", real, 2),
            ("runtime", real, 2),
            ("pml_scale", real),
        ],
        align=True,
    )


def _stencils(system, shape):
    """Resolve the compiled H samples relative to each E location once.

    Use the actual sample coordinates, including any virtual-guide padding.
    The offsets can be negative or exceed a signed 32-bit field index.
    """
    edges = system.edge_info
    index = np.ravel_multi_index(edges[:, 1:4].T, shape)
    data = np.zeros(system.edge_count, dtype=_stencil_dtype(system.edge_runtime.dtype))
    data["component"] = edges[:, 0]
    data["runtime"] = system.edge_runtime
    data["h_count"] = edges[:, 5]
    if np.any(edges[:, 5] > 4):
        raise ValueError("A Yee edge has at most four magnetic circulation samples")
    for term in range(4):
        rows = np.flatnonzero(edges[:, 5] > term)
        h = edges[rows, 4] + term
        info = system.h_info[h]
        data["h_component"][rows, term] = info[:, 0]
        data["h_offset"][rows, term] = np.ravel_multi_index(info[:, 1:].T, shape) - index[rows]
        data["h_weight"][rows, term] = system.h_weight[h]
    for port in range(2):
        rows = np.flatnonzero(edges[:, 7] > port)
        p = edges[rows, 6] + port
        models = system.port_info[p, 0]
        data["order"][rows, port] = system.model_info[models, 0]
        data["coefficient"][rows, port] = system.model_info[models, 1]
        data["g_over_z"][rows, port] = system.port_g_over_Z0[p]
        data["inv_z"][rows, port] = system.port_inv_Z0[p]
    if system.pole_coeffs.size:
        data["poles"] = np.diff(system.pole_offsets)
    if len(getattr(system, "pml_edge_indices", ())):
        data["pml_scale"][system.pml_edge_indices] = system.pml_edge_scale
    frozen = getattr(system, "virtual_frozen_edges", None)
    if frozen is not None and len(frozen):
        held = np.ravel_multi_index(np.asarray(frozen).T, (3, *shape))
        data["frozen"] = np.isin(np.ravel_multi_index(edges[:, :4].T, (3, *shape)), held)
    return index, data


def _pack_edges(system, shape, driven=()):
    """Group identical stencils. Return gather maps from the original history arrays."""
    if max(system.edge_count, len(system.state_y), len(system.state_p)) > np.iinfo(np.int32).max:
        raise ValueError("CUDA surface-impedance records exceed the signed 32-bit index range")
    index, data = _stencils(system, shape)
    # Split off driven rows so a warp needs no per-edge lookup for source
    # increments. The zero tag is replaced by a packed offset after sorting.
    data["start_delta"] = -1
    if len(driven):
        data["start_delta"][driven] = 0
    # data is zero-initialized, including padding. Use a byte key to compare
    # all the coefficients exactly, retaining the original order within a class.
    key = data.view(np.dtype((np.void, data.itemsize))).ravel()
    _, unique, groups, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True
    )
    stencils = data[unique]
    rows = np.argsort(groups, kind="stable").astype(np.int32)
    starts = np.cumsum(counts) - counts
    stencils["start"] = starts
    stencils["size"] = counts
    # Each pair gives one warp its stencil and the first local edge.
    warps = (counts + 31) // 32
    group = np.repeat(np.arange(len(counts)), warps)
    first = np.arange(len(group)) - (np.cumsum(warps) - warps)[group]
    schedule = np.column_stack((group, 32 * first)).astype(np.int32)

    # Within a group, use pole-major storage without padding short runs.
    y_map = np.empty(len(system.state_y), dtype=np.int32)
    p_map = np.empty(len(system.state_p), dtype=np.int32)
    ny, npoles = 0, 0
    for stencil in stencils:
        start, size = int(stencil["start"]), int(stencil["size"])
        original = rows[start : start + size]
        stencil["start_y"] = ny
        stencil["start_p"] = npoles
        for port, order in enumerate(stencil["order"]):
            if order:
                p = system.edge_info[original, 6] + port
                offset = system.port_info[p, 1]
                stop = ny + size * int(order)
                y_map[ny:stop] = (offset + np.arange(order, dtype=np.int32)[:, None]).ravel()
                ny = stop
        poles = int(stencil["poles"])
        if poles:
            offset = system.pole_offsets[original]
            stop = npoles + size * poles
            p_map[npoles:stop] = (offset + np.arange(poles, dtype=np.int32)[:, None]).ravel()
            npoles = stop
    return stencils, schedule, index[rows], rows, y_map[:ny], p_map[:npoles]


def _scratch_rows(stencils, mask, start_field):
    """Index only the selected stencil groups, preserving their device order."""
    if not mask.any():
        return np.empty(0, dtype=np.int32)
    sizes = stencils["size"][mask]
    stencils[start_field][mask] = np.cumsum(sizes) - sizes
    return np.flatnonzero(np.repeat(mask, stencils["size"])).astype(np.int32)


_KERNEL = Template(
    r"""
typedef $REAL real;
typedef $INDEX field_index;

struct Stencil {
    long long h_offset[4];
    int h_component[4], component, h_count;
    int order[2], coefficient[2], poles, frozen;
    int start, size, start_y, start_p, start_delta, start_pml;
    real h_weight[4], g_over_z[2], inv_z[2], runtime[2], pml_scale;
};
static_assert(sizeof(Stencil) == $BYTES, "Unexpected CUDA stencil layout");

__device__ __forceinline__ real *electric(int axis, real *x, real *y, real *z) {
    return axis == 0 ? x : (axis == 1 ? y : z);
}

__global__ void save_pml(int n, const int2 *edges, const field_index *cell,
                         real *ex, real *ey, real *ez, real *old_e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int2 edge = edges[i];
    real *e = electric(edge.y, ex, ey, ez) + cell[edge.x];
    old_e[i] = *e;
    *e = 0;
}

__global__ void advance(int warps, int pole_count, const int2 *schedule, const Stencil *table,
                        const field_index *cell,
                        const real *f, const real *q, real *y,
                        const real *pole, real *polarization, const real *old_e, real *delta_e,
                        real *ex, real *ey, real *ez,
                        const real *hx, const real *hy, const real *hz) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= warps) return;
    const int2 task = schedule[warp];
    const Stencil &s = table[task.x];
    const int lane = task.y + (threadIdx.x & 31);
    if (lane >= s.size) return;
    const int row = s.start + lane;
    const field_index pos = cell[row];
    real *e = electric(s.component, ex, ey, ez) + pos;
    real delta = 0;
#if $MODAL
    if (s.start_delta >= 0) {
        const int src = s.start_delta + lane;
        delta = delta_e[src];
        delta_e[src] = 0;
    }
#endif
    real previous = *e;
#if $PML
    if (s.pml_scale != 0) {
        // Native electric PML has left only its stretched derivative in E.
        delta += previous * s.pml_scale * s.runtime[1];
        previous = old_e[s.start_pml + lane];
    }
#endif
#if $FROZEN
    if (s.frozen) {
        *e = previous;
        return;
    }
#endif
    real circulation = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < s.h_count) {
            const int axis = s.h_component[j];
            const real *h = axis == 0 ? hx : (axis == 1 ? hy : hz);
            circulation += s.h_weight[j] * h[(long long)pos + s.h_offset[j]];
        }
    }
    real rhs = s.runtime[0] * previous + circulation;
#if $FOSTER
    real history[2] = {0, 0};
    int state = s.start_y + lane;
    #pragma unroll
    for (int port = 0; port < $PORTS; ++port) {
        for (int j = 0; j < s.order[port]; ++j)
            history[port] += y[state + j * s.size];
        rhs -= s.g_over_z[port] * history[port];
        state += s.order[port] * s.size;
    }
#endif
#if $POLES
    const size_t np = pole_count;
    for (int j = 0; j < s.poles; ++j) {
        const size_t i = s.start_p + lane + j * s.size;
        rhs -= pole[4 * np + i] * polarization[i]
             - pole[5 * np + i] * polarization[np + i];
    }
#endif
    const real next = rhs * s.runtime[1] + delta;
    *e = next;
#if $POLES
    const real change = previous - next;
    for (int j = 0; j < s.poles; ++j) {
        const size_t i = s.start_p + lane + j * s.size;
        const real a = polarization[i], b = polarization[np + i];
        polarization[i] = pole[i] * a - pole[np + i] * b + pole[2 * np + i] * change;
        polarization[np + i] = pole[np + i] * a + pole[i] * b + pole[3 * np + i] * change;
    }
#endif
#if $FOSTER
    const real midpoint = (real)0.5 * (previous + next);
    state = s.start_y + lane;
    #pragma unroll
    for (int port = 0; port < $PORTS; ++port) {
        const real current = (midpoint - history[port]) * s.inv_z[port];
        for (int j = 0; j < s.order[port]; ++j) {
            const int k = s.coefficient[port] + j;
            const int i = state + j * s.size;
            y[i] = f[k] * y[i] + q[k] * current;
        }
        state += s.order[port] * s.size;
    }
#endif
}
"""
)


class CUDAImpedance:
    """Bind one sparse device solve, including optional PML and modal forcing.

    The updater owns the CUDA context and the six live fields. When requested,
    delta_e accepts solved E increments at delta_rows (original edge indices
    in device order). The solve consumes and clears this compact buffer.
    """

    def __init__(self, updates, *, driven=()):
        grid = updates.grid
        self.system = system = grid.impedance_surfaces
        self.delta_e = None
        self._pml = self._advance = None
        if system is None or not system.edge_count:
            return
        stencils, schedule, cells, rows, self._y_map, self._p_map = _pack_edges(
            system, grid.Ex.shape, driven
        )
        dtype = grid.Ex.dtype
        wide = grid.Ex.size > np.iinfo(np.uint32).max
        pml = _scratch_rows(stencils, stencils["pml_scale"] != 0, "start_pml")
        self.delta_rows = rows[_scratch_rows(stencils, stencils["start_delta"] == 0, "start_delta")]
        source = _KERNEL.substitute(
            REAL="float" if dtype == np.float32 else "double",
            INDEX="unsigned long long" if wide else "unsigned int",
            BYTES=stencils.dtype.itemsize,
            MODAL=int(bool(self.delta_rows.size)),
            PML=int(bool(pml.size)),
            FROZEN=int(stencils["frozen"].any()),
            FOSTER=int(bool(self._y_map.size)),
            PORTS=2 if stencils["order"][:, 1].any() else 1,
            POLES=int(bool(self._p_map.size)),
        )
        self.module = updates.source_module(source, options=config.sim_config.devices["nvcc_opts"])
        upload = grid.gpuarray.to_gpu
        self._cells = upload(cells.astype(np.uint64 if wide else np.uint32))
        self._schedule = upload(schedule)
        self._stencils = upload(stencils.view(np.uint8))
        self._f = self._q = self._y = self._pole = self._p = self._old = None
        if self._y_map.size:
            self._f = upload(system.model_f)
            self._q = upload(system.model_q)
            self._y = upload(system.state_y[self._y_map])
        if self._p_map.size:
            self._pole = upload(np.ascontiguousarray(system.pole_coeffs[self._p_map].T))
            self._p = upload(np.ascontiguousarray(system.state_p[self._p_map].T))
        if self.delta_rows.size:
            self.delta_e = grid.gpuarray.zeros(self.delta_rows.size, dtype)

        fields = [getattr(grid, name + "_dev") for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        if pml.size:
            pairs = np.column_stack((pml, system.edge_info[rows[pml], 0]))
            self._pml_edges = upload(pairs)
            self._old = grid.gpuarray.empty(pml.size, dtype)
            self._pml = self._bind(
                "save_pml",
                len(pml),
                (len(pml),),
                self._pml_edges,
                self._cells,
                *fields[:3],
                self._old,
            )
        self._advance = self._bind(
            "advance",
            32 * len(schedule),
            (len(schedule), len(self._p_map)),
            self._schedule,
            self._stencils,
            self._cells,
            self._f,
            self._q,
            self._y,
            self._pole,
            self._p,
            self._old,
            self.delta_e,
            *fields,
        )

    def _bind(self, name, threads, counts, *arrays):
        function = self.module.get_function(name)
        function.prepare(len(counts) * "i" + len(arrays) * "P")
        args = tuple(array.gpudata if array is not None else 0 for array in arrays)
        return partial(
            function.prepared_call, ((threads + 127) // 128, 1, 1), (128, 1, 1), *counts, *args
        )

    def before_pml(self):
        """Save only the impedance-owned PML rows and expose their additive curl."""
        if self._pml is not None:
            self._pml()

    def update(self):
        """Advance all active edge fields and histories on the current CUDA stream."""
        if self._advance is not None:
            self._advance()

    def download(self):
        """Return the completed sparse histories once, in CPU model order."""
        if self._advance is None:
            return
        if self._y is not None:
            self.system.state_y[self._y_map] = self._y.get()
        if self._p is not None:
            self.system.state_p[self._p_map] = self._p.get().T
