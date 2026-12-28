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

from .impedance_packing import _pack_edges, _scratch_rows, _split_traces


_KERNEL = Template(
    r"""
typedef $REAL real;
typedef $INDEX field_index;

struct Stencil {
    long long h_offset[$TERMS];
    int h_component[$TERMS], component, h_count;
    int order[2], coefficient[2], poles, frozen;
    int start, size, start_y, start_p, start_delta, start_pml;
#if $SPLIT
    int start_split;
#endif
    real h_weight[$TERMS], g_over_z[2], inv_z[2], runtime[2], pml_scale;
};
static_assert(sizeof(Stencil) == $BYTES, "Unexpected CUDA stencil layout");

__device__ __forceinline__ real *electric(int axis, real *x, real *y, real *z) {
    return axis == 0 ? x : (axis == 1 ? y : z);
}

#if $SPLIT
// The plan owns each target once, including bulk samples requiring
// corrections from several disconnected sectors. No atomics are needed.
__global__ void split_magnetic(int n, const long long *targets, const real *factors,
                               const long long *sources, const real *weights,
                               const real *extra_e, real *extra_h,
                               const real *ex, const real *ey, const real *ez,
                               real *hx, real *hy, real *hz) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t stride = ${STRIDE}ULL;
    const size_t t = targets[i];
    real *h = t < stride ? hx + t :
              t < 2 * stride ? hy + (t - stride) :
              t < 3 * stride ? hz + (t - 2 * stride) : extra_h + (t - 3 * stride);
    real value = factors[i] * *h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t k = 8 * i + j;
        if (weights[k] == 0) continue;
        const size_t e = sources[k];
        real sample = e < stride ? ex[e] :
                      e < 2 * stride ? ey[e - stride] :
                      e < 3 * stride ? ez[e - 2 * stride] : extra_e[e - 3 * stride];
        value += weights[k] * sample;
    }
    *h = value;
}

// The first six blocks address ordinary Ex..Hz. The two variable-length
// tails address independent E and H samples at coincident geometric points.
__global__ void sample_split_fields(size_t n, size_t base, size_t first_extra_h,
                                    const long long *sources, real *values,
                                    const real *ex, const real *ey, const real *ez,
                                    const real *hx, const real *hy, const real *hz,
                                    const real *extra_e, const real *extra_h) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t stride = ${STRIDE}ULL;
    const size_t p = sources[i];
    values[base + i] = p < stride ? ex[p] :
                       p < 2 * stride ? ey[p - stride] :
                       p < 3 * stride ? ez[p - 2 * stride] :
                       p < 4 * stride ? hx[p - 3 * stride] :
                       p < 5 * stride ? hy[p - 4 * stride] :
                       p < 6 * stride ? hz[p - 5 * stride] :
                       p < first_extra_h ? extra_e[p - 6 * stride] : extra_h[p - first_extra_h];
}
#endif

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
#if $SPLIT
                        const int *traces, real *extra_e, const real *extra_h,
#endif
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
#if $SPLIT
    const size_t trace = 6ull * (s.start_split + lane);
    real *e = s.component == 3 ? extra_e + traces[trace] : electric(s.component, ex, ey, ez) + pos;
#else
    real *e = electric(s.component, ex, ey, ez) + pos;
#endif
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
    for (int j = 0; j < $TERMS; ++j) {
        if (j < s.h_count) {
            const int axis = s.h_component[j];
#if $SPLIT
            if (axis == 3) {
                circulation += s.h_weight[j] * extra_h[traces[trace + j + 1]];
                continue;
            }
#endif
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


class CUDASplitOutputs:
    """Gather requested side fields in the same stream as the Yee steps."""

    def __init__(self, updates, plan):
        grid, wall = updates.grid, updates.impedance
        kernel = wall.module.get_function("sample_split_fields")
        kernel.prepare("QQQ" + "P" * 10)
        first_h = 6 * grid.Ex.size + wall.system.split.extra_e.size
        fields = [getattr(grid, name + "_dev") for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        addresses = tuple(
            a.gpudata if a is not None else 0 for a in (*fields, wall._extra_e, wall._extra_h)
        )
        self._buffers = []

        def bind(batch):
            count = batch.sources.size
            sources = grid.gpuarray.to_gpu(np.ascontiguousarray(batch.sources, dtype=np.int64))
            values = grid.gpuarray.to_gpu(batch.values)
            self._buffers.append((batch, sources, values))
            blocks = ((count + 127) // 128, 1, 1)

            def gather(row):
                kernel.prepared_call(
                    blocks, (128, 1, 1), count, row * count, first_h,
                    sources.gpudata, values.gpudata, *addresses,
                )

            return gather

        self.receivers = bind(plan.receivers) if plan.receivers is not None else None
        self.snapshots = {i: bind(batch) for i, batch in plan.snapshots.items()}

    def store(self, iteration):
        if self.receivers is not None:
            self.receivers(iteration)
        snapshot = self.snapshots.get(iteration)
        if snapshot is not None:
            snapshot(0)

    def download(self):
        for batch, _, values in self._buffers:
            values.get(ary=batch.values)

    def download_receivers(self, start, stop):
        """Copy only the receiver rows used by the current convergence check."""
        if self.receivers is not None and start < stop:
            batch, _, values = self._buffers[0]
            values[start:stop].get(ary=batch.values[start:stop])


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
        self._pml = self._advance = self.magnetic = None
        if system is None or (not system.edge_count and getattr(grid, "split_outputs", None) is None):
            return
        stencils, schedule, cells, rows, self._y_map, self._p_map = _pack_edges(
            system, grid.Ex.shape, driven
        )
        dtype = grid.Ex.dtype
        split = getattr(system, "split", None)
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
            SPLIT=int(split is not None),
            TERMS=stencils["h_component"].shape[1],
            STRIDE=grid.Ex.size,
        )
        self.module = updates.source_module(source, options=config.sim_config.devices["nvcc_opts"])
        upload = grid.gpuarray.to_gpu
        fields = [getattr(grid, name + "_dev") for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        self._split_args = ()
        if split is not None:
            self._extra_e = upload(split.extra_e) if split.extra_e.size else None
            self._extra_h = upload(split.extra_h) if split.extra_h.size else None
            # Fully clamped sheets can still supply normal H samples to
            # receivers or snapshots. There is no electric kernel to launch.
            if not system.edge_count:
                return
            traces = _split_traces(system, stencils, rows)
            self._split_args = (upload(traces) if traces.size else None, self._extra_e, self._extra_h)
            plan = split.magnetic_plan(grid)
            n = len(plan[0])
            if n:
                self._magnetic_plan = tuple(upload(np.ascontiguousarray(a)) for a in plan)
                self.magnetic = self._bind(
                    "split_magnetic", n, (n,), *self._magnetic_plan, self._extra_e, self._extra_h, *fields
                )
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
            *self._split_args,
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

    def convergence_state(self, values):
        """Return the live device buffer for a squared norm or split-field integral.

        Packing only permutes the two history arrays, so their norms need
        no inverse mapping. Split fields retain their original ordering.
        A fully clamped wall and the resistive state_y sentinel never evolve.
        """
        if self._advance is None:
            return None
        if values is self.system.state_y:
            return self._y
        if values is self.system.state_p:
            return self._p
        if self._split_args:
            if values is self.system.split.extra_e:
                return self._extra_e
            if values is self.system.split.extra_h:
                return self._extra_h
        raise ValueError("Unknown surface-impedance state")

    def download(self):
        """Return the completed sparse histories once, in CPU model order."""
        if self._advance is None:
            return
        if self._y is not None:
            self.system.state_y[self._y_map] = self._y.get()
        if self._p is not None:
            self.system.state_p[self._p_map] = self._p.get().T
        if self._split_args:
            if self._extra_e is not None:
                self.system.split.extra_e[:] = self._extra_e.get()
            if self._extra_h is not None:
                self.system.split.extra_h[:] = self._extra_h.get()
