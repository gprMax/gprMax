# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP entry points for validated, contiguous DGTD operator buffers."""

cimport cython
from cython.parallel cimport prange


cdef extern from "../dgtd/maxwell.h" nogil:
    enum:
        DG_MAX_TET_NODES
        DG_MAX_TET_FACE_NODES
    void dg_mapped_face(int, int, int, int, const int *, const int *,
                        const int *, const int *, const double *, const double *, const double *,
                        const int *, const double *, const double *, const double *, double *,
                        double *, double *, const double *, const double *, const double *,
                        int) noexcept
    void dg_mapped_volume(int, int, int, int, const int *, const int *,
                        const int *, const int *, const double *, const double *, const double *,
                        const double *, const double *, const double *, double *) noexcept
    void dg_pml_cell(int, int, int, const double*, const int*, const double*,
                     const double*, double*, double*, double*, double*, int, double,
                     double, double) noexcept
    void dg_verlet_pml(int, int, int, const int*, const double*, const double*,
                       const double*, const double*, const double*, double*, int,
                       const double*, double) noexcept
    void dg_verlet_pml_apply(int, int, int, const int*, const double*, const double*,
                             double*, double*, const double*, int, double) noexcept
    void dg_verlet_wall(int, const int*, const double*, double*, double*, double*, int) noexcept
    void dg_face(int, int, int, const int*, const int*, const double*, const double*,
                 const int*, const double*, const double*, const double*, double*, double*, double*, int) noexcept
    void dg_point_flux(int, int, int, int, const double*, const double*, const int*,
                       const double*, const double*, const double*, double*, double*, double*, int) noexcept
    void dg_volume(int, int, int, const double*, const double*, const double*, const double*,
                   const double*, const double*, double*) noexcept
    double dg_ab_mean(double, double, double, int, int) noexcept
    void dg_ab_wall(int, int, int, const int*, const double*, const double*, const int*,
                    const double*, const double*, const double*, const double*, double*, double*) noexcept


MAX_TET_NODES = DG_MAX_TET_NODES
PML_NODE_OFFSETS = True


def native_pml(int threads, int n, const int[::1] cells, const int[::1] starts,
               const double[::1] loss, const int[::1] offsets, const double[::1] matrices,
               const double[::1] state, double[::1] rhs, double[::1] q, double[::1] past,
               double[::1] older, int ab, double a, double b, double dt):
    cdef int i
    if n < 1 or n > DG_MAX_TET_NODES:
        raise ValueError("Unsupported DGTD PML tetrahedral node count")
    for i in prange(cells.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_pml_cell(cells[i], n, starts[cells[i]], &loss[0], &offsets[0], &matrices[0],
                    &state[0], &rhs[0], &q[0], &past[0], &older[0], ab, a, b, dt)


def native_verlet_pml(int threads, int n, int axis, const int[::1] elements, const double[::1] loss,
                      const double[::1] d, const double[::1] state, const double[::1] rhs,
                      const double[::1] q, double[::1] y, int magnetic,
                      const double[::1] transverse, double half_step):
    cdef int i
    for i in prange(3 * n * elements.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_verlet_pml(i, n, axis, &elements[0], &loss[0], &d[0], &state[0], &rhs[0], &q[0],
                      &y[0], magnetic, &transverse[0], half_step)


def native_verlet_pml_apply(int threads, int n, int axis, const int[::1] elements,
                            const double[::1] loss, const double[::1] state, double[::1] rhs,
                            double[::1] q, const double[::1] y, int magnetic, double step):
    cdef int i
    for i in prange(3 * n * elements.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_verlet_pml_apply(i, n, axis, &elements[0], &loss[0], &state[0], &rhs[0],
                            &q[0], &y[0], magnetic, step)


def verlet_backing(int threads, int nodes, const int[::1] elements, const double[::1] loss,
                   double[::1] state, double[::1] rhs, double[::1] saved, bint magnetic, double step):
    """Predict the backing field or restore it and undo the predictor's extra loss."""
    cdef int k, i, j, node, c
    for k in prange(elements.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=elements.shape[0]*nodes>=1024, schedule="static"):
        for node in range(nodes):
            i = 3*(k*nodes + node)
            j = 6*(elements[k]*nodes + node) + 3*magnetic
            for c in range(3):
                if step:
                    saved[i+c] = state[j+c]
                    state[j+c] += step*rhs[j+c]
                else:
                    rhs[j+c] += loss[2*k+magnetic]*(state[j+c] - saved[i+c])
                    state[j+c] = saved[i+c]


def add_indexed(int threads, const int[::1] indices, const double[::1] values, double[::1] dst):
    """Add the solved wall increments, one per distinct magnetic DOF."""
    cdef int i
    for i in prange(indices.shape[0], nogil=True, num_threads=threads, use_threads_if=indices.shape[0]>=2048, schedule="static"):
        dst[indices[i]] += values[i]


def verlet_wall(int threads, const int[::1] rows, const double[::1] maps,
                double[::1] current, double[::1] state, double[::1] scratch, int commit):
    cdef int i
    for i in prange(rows.shape[0] // 3, nogil=True, num_threads=threads, schedule="static"):
        dg_verlet_wall(i, &rows[0], &maps[0], &current[0], &state[0], &scratch[0], commit)


def faces(int threads, int np, int nf, const int[::1] nodes, const int[::1] plus,
          const double[::1] geometry, const double[::1] medium, const int[::1] walls,
          const double[::1] coeff, const double[::1] state, const double[::1] yee,
          double[::1] flux, double[::1] history, double[::1] scratch, int stage):
    cdef int i
    for i in prange(plus.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_face(i, np, nf, &nodes[0], &plus[0], &geometry[0], &medium[0], &walls[0],
                &coeff[0], &state[0], &yee[0], &flux[0], &history[0], &scratch[0], stage)


def volume(int threads, int np, int nf, const double[::1] diff, const double[::1] lift,
           const double[::1] inverse, const double[::1] medium, const double[::1] state,
           const double[::1] flux, double[::1] rhs):
    cdef int i
    for i in prange((medium.shape[0] // 5)*np, nogil=True, num_threads=threads, schedule="static"):
        dg_volume(i, np, nf, &diff[0], &lift[0], &inverse[0], &medium[0], &state[0], &flux[0], &rhs[0])


def planar_rhs(int threads, const int[::1] start, const int[::1] columns,
               const double[::1] coefficients, const double[::1] state,
               const double[::1] drive, double[::1] rhs):
    """Evaluate the selected rows of the lifted triangular curl and local histories."""
    cdef int i, j
    cdef double value
    for i in prange(rhs.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=rhs.shape[0]>=4096, schedule="static"):
        value = drive[i]
        for j in range(start[i], start[i+1]):
            value = value + coefficients[j] * state[columns[j]]
        rhs[i] = value


def planar_ab(int threads, const int[::1] ids, double[::1] state, const double[::1] rhs,
              double[::1] previous, double[::1] older, int stride, int phase, double dt):
    """Integrate the local rate polynomial over a single fine interval."""
    cdef int i
    for i in prange(ids.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=ids.shape[0]>=4096, schedule="static"):
        state[ids[i]] += dt * dg_ab_mean(rhs[i], previous[i], older[i], stride, phase)
        if phase == stride-1:
            older[i] = previous[i]
            previous[i] = rhs[i]


def stage(int threads, double a, double b, double dt, double[::1] state,
          double[::1] residual, const double[::1] rhs):
    cdef int i
    for i in prange(state.shape[0], nogil=True, num_threads=threads, schedule="static"):
        residual[i] = a*residual[i] + dt*rhs[i]
        state[i] += b*residual[i]


def verlet_stage(int threads, double[::1] state, const double[::1] rhs, int volume_size,
                 bint magnetic, double dt):
    """Advance three components per volume node and the shared Yee edges on E steps."""
    cdef int i, j, c, nodes = volume_size // 6
    cdef int count = nodes if magnetic else nodes + (state.shape[0] - volume_size)
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=1024, schedule="static"):
        if i < nodes:
            j = 6*i + 3*magnetic
            for c in range(3):
                state[j+c] += dt*rhs[j+c]
        else:
            j = volume_size + (i - nodes)
            state[j] += dt*rhs[j]


def verlet_restrict(int threads, int width, const int[::1] elements,
                    const double[::1] state, double[::1] restricted):
    """Copy a tier directly into its zero-padded field without gathering a temporary."""
    cdef int i, j, k
    for i in prange(elements.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=elements.shape[0]*width>=6144, schedule="static"):
        j = elements[i]*width
        for k in range(width):
            restricted[j+k] = state[j+k]


def verlet_indexed(int threads, int nodes, const int[::1] elements,
                   double[::1] state, const double[::1] rhs, int offset, double dt):
    cdef int i, j, node, c
    for i in prange(elements.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=elements.shape[0]*nodes>=1024, schedule="static"):
        for node in range(nodes):
            j = 6*(elements[i]*nodes + node) + offset
            for c in range(3):
                state[j+c] += dt*rhs[j+c]


# Node and neighbour maps here are packed by curved row and face.
def mapped_face(int threads, int np, int nf, int nq,
                  const int[::1] rows, const int[::1] cells, const int[::1] nodes,
                  const int[::1] plus, const double[::1] basis, const double[::1] normal,
                  const double[::1] medium, const int[::1] walls, const double[::1] coeff,
                  const double[::1] mean, const double[::1] yee, double[::1] flux,
                  double[::1] history, double[::1] scratch, const double[::1] state,
                  const double[::1] past1, const double[::1] past2, int stage):
    cdef int i, count = rows.shape[0]*4*nq
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=128, schedule="static"):
        dg_mapped_face(i, np, nf, nq, &rows[0], &cells[0],
                        &nodes[0], &plus[0], &basis[0], &normal[0], &medium[0],
                        &walls[0], &coeff[0], &mean[0], &yee[0], &flux[0],
                        &history[0], &scratch[0], &state[0], &past1[0], &past2[0],
                        stage)


def mapped_volume(int threads, int np, int nf, int nq,
                  const int[::1] rows, const int[::1] cells, const int[::1] nodes,
                  const int[::1] plus, const double[::1] gradient, const double[::1] lift,
                  const double[::1] medium, const double[::1] state, const double[::1] yee,
                  const double[::1] flux, double[::1] rhs):
    cdef int i, count = rows.shape[0]*np
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=128, schedule="static"):
        dg_mapped_volume(i, np, nf, nq, &rows[0], &cells[0],
                        &nodes[0], &plus[0], &gradient[0], &lift[0], &medium[0],
                        &state[0], &yee[0], &flux[0], &rhs[0])


# Validate divisors before prange. Python division checks otherwise make each
# OpenMP worker acquire the GIL on every launch, even with nogil=True.
@cython.cdivision(True)
def indexed_faces(int threads, int np, int nf, const int[::1] elements,
                  const int[::1] nodes, const int[::1] plus, const double[::1] geometry,
                  const double[::1] medium, const int[::1] walls, const double[::1] coeff,
                  const double[::1] state, const double[::1] yee, double[::1] flux,
                  double[::1] history, double[::1] scratch, int stage):
    cdef int i, count = elements.shape[0]*4*nf
    if nf <= 0:
        raise ValueError("Expected a positive face node count")
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=128, schedule="static"):
        dg_face(elements[i//(4*nf)]*4*nf+i%(4*nf), np, nf, &nodes[0], &plus[0],
                        &geometry[0], &medium[0], &walls[0], &coeff[0], &state[0],
                        &yee[0], &flux[0], &history[0], &scratch[0], stage)


@cython.cdivision(True)
def ab_faces(int threads, int np, int nf, const int[::1] elements,
             const int[::1] nodes, const int[::1] plus, const double[::1] geometry,
             const double[::1] medium, const int[::1] walls, const double[::1] coeff,
             const double[::1] mean, const double[::1] yee, double[::1] flux,
             double[::1] history, double[::1] scratch, const double[::1] state,
             const double[::1] past1, const double[::1] past2):
    cdef int i, j, stride = 4*nf, count = elements.shape[0]*stride
    if nf <= 0:
        raise ValueError("Expected a positive face node count")
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=256, schedule="static"):
        j = elements[i//stride]*stride + i%stride
        if walls[3*(j//nf)+1]:
            dg_ab_wall(j, np, nf, &nodes[0], &geometry[0], &medium[0], &walls[0],
                       &coeff[0], &state[0], &past1[0], &past2[0], &history[0], &scratch[0])
        dg_face(j, np, nf, &nodes[0], &plus[0], &geometry[0], &medium[0], &walls[0],
                &coeff[0], &mean[0], &yee[0], &flux[0], &history[0], &scratch[0], 6)


@cython.cdivision(True)
def ab_volume(int threads, int np, int nf, const int[::1] elements,
              const double[::1] diff, const double[::1] lift, const double[::1] inverse,
              const double[::1] medium, const double[::1] mean, const double[::1] flux, double[::1] rhs):
    cdef int i, j, count = elements.shape[0]*np
    if np <= 0:
        raise ValueError("Expected a positive volume node count")
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=128, schedule="static"):
        j = elements[i//np]*np + i%np
        dg_volume(j, np, nf, &diff[0], &lift[0], &inverse[0], &medium[0], &mean[0], &flux[0], &rhs[0])


cdef inline void _hp_cell(int k, int n, int nf, const int* starts, const int* links,
                          const int* donors, const double* weights, const double* geometry,
                          const double* medium, const int* walls, const double* coeff,
                          const double* inverse, const int* nodes, const double* diff,
                          const double* lift, const double* state, double* rhs) noexcept nogil:
    # Local flux scratch avoids allocating the common-degree face grid.
    cdef double flux[24 * DG_MAX_TET_FACE_NODES]
    cdef double projected[6]
    cdef const double* u = state + 6 * starts[k]
    cdef const double* v
    cdef const double* other
    cdef const int* link
    cdef const int* ids
    cdef int i, j, f, face, q, c, m
    for f in range(4):
        face = 4*k + f
        link = links + 4*face
        ids = donors + link[2]
        other = state + 6*link[1]
        for j in range(nf):
            q = f*nf+j
            if link[0] < 0:
                v = u  # Static exterior walls have no neighbour trace.
            elif link[3] < 0:
                v = other + 6*ids[j+1]
            else:
                for c in range(6):
                    projected[c] = 0
                for m in range(ids[0]):
                    for c in range(6):
                        projected[c] += weights[link[3]+m*nf+j] * other[6*ids[m+1]+c]
                v = projected
            # links stores the neighbour cell directly, hence unit stride
            # for the impedance lookup in the shared Riemann flux.
            dg_point_flux(1, face, j, link[0], geometry+4*face, medium, walls, coeff,
                          u+6*nodes[q], v, flux+6*q, NULL, NULL, 0)
    for i in range(n):
        dg_volume(i, n, nf, diff, lift, inverse+9*k, medium+5*k, u, flux, rhs+6*starts[k])


def hp_maxwell(int threads, int n, int nf, const int[::1] cells, const int[::1] starts,
               const int[::1] links, const int[::1] donors, const double[::1] weights,
               const double[::1] geometry, const double[::1] medium, const int[::1] walls,
               const double[::1] coeff, const double[::1] inverse, const int[::1] nodes,
               const double[::1] diff, const double[::1] lift,
               const double[::1] state, double[::1] rhs):
    """Apply one affine degree bucket using the packed face transfer tables."""
    if nf < 1 or nf > DG_MAX_TET_FACE_NODES or n < 1 or n > DG_MAX_TET_NODES:
        raise ValueError("Unsupported compact DGTD tetrahedral node count")
    cdef int i
    for i in prange(cells.shape[0], nogil=True, num_threads=threads,
                    use_threads_if=cells.shape[0]*n>=512, schedule="static"):
        _hp_cell(cells[i], n, nf, &starts[0], &links[0], &donors[0], &weights[0],
                 &geometry[0], &medium[0], &walls[0], &coeff[0], &inverse[0],
                 &nodes[0], &diff[0], &lift[0], &state[0], &rhs[0])


@cython.cdivision(True)
def tier_mean(int threads, const int[::1] ids, int width, const double[::1] state,
              const double[::1] past1, const double[::1] past2, double[::1] mean):
    cdef int i, j, count = ids.shape[0]*width
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=2048, schedule="static"):
        j = ids[i//width]*width + i%width
        mean[j] = dg_ab_mean(state[j], past1[j], past2[j], 1, 0)


@cython.cdivision(True)
def tier_step(int threads, const int[::1] ids, int width, double[::1] state, double[::1] past1,
              double[::1] past2, const double[::1] rhs, double dt):
    cdef int i, j, count = ids.shape[0]*width
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=2048, schedule="static"):
        j = ids[i//width]*width + i%width
        past2[j] = past1[j]
        past1[j] = state[j]
        if dt != 0:
            state[j] += dt*rhs[j]


def ab_mean(int threads, const int[::1] ids, const double[::1] state, const double[::1] past1,
            const double[::1] past2, double[::1] mean, int ratio, int phase):
    cdef int i, j
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        mean[j] = dg_ab_mean(state[j], past1[j], past2[j], ratio, phase)


def ab_advance(int threads, const int[::1] ids, double[::1] state, double[::1] past1,
               double[::1] past2, const double[::1] rhs, double dt):
    cdef int i, j
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        past2[j] = past1[j]
        past1[j] = state[j]
        if dt != 0:
            state[j] += dt*rhs[j]


@cython.cdivision(True)
def ab_register(int threads, const int[::1] ids, double[::1] mean, double[::1] saved, int ratio, int phase):
    cdef int i, j
    if ratio <= 0:
        raise ValueError("Expected a positive time-step ratio")
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        if phase == ratio:
            mean[j] = saved[i] / ratio
        elif phase == 0:
            saved[i] = mean[j]
        else:
            saved[i] += mean[j]
