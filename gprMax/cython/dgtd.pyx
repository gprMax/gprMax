# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP entry points for validated, contiguous DGTD operator buffers."""

from cython.parallel cimport prange

cdef extern from "../subgrids/dgtd/maxwell.h" nogil:
    void dg_pml(int, const int*, const double*, const double*, double*, double*,
                double*, double, double, double) noexcept
    void dg_ab_pml(int, const int*, const int*, const double*, const double*, double*,
                   double*, double*, double*, double) noexcept
    void dg_face(int, int, int, const int*, const int*, const double*, const double*,
                 const int*, const double*, const double*, const double*, double*, double*, double*, int) noexcept
    void dg_volume(int, int, int, const double*, const double*, const double*, const double*,
                   const double*, const double*, double*) noexcept
    double dg_ab_mean(double, double, double, int) noexcept
    void dg_ab_wall(int, int, int, const int*, const double*, const double*, const int*,
                    const double*, const double*, const double*, const double*, double*, double*) noexcept


def native_pml(int threads, const int[::1] nodes, const double[::1] rates,
               const double[::1] state, double[::1] rhs, double[::1] q,
               double[::1] residual, double a, double b, double dt):
    cdef int i
    for i in prange(q.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_pml(i, &nodes[0], &rates[0], &state[0], &rhs[0], &q[0], &residual[0], a, b, dt)


def native_ab_pml(int threads, const int[::1] ids, const int[::1] nodes,
                  const double[::1] rates, const double[::1] mean, double[::1] rhs,
                  double[::1] q, double[::1] q1, double[::1] q2, double dt):
    cdef int i
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, schedule="static"):
        dg_ab_pml(i, &ids[0], &nodes[0], &rates[0], &mean[0], &rhs[0], &q[0], &q1[0], &q2[0], dt)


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


def stage(int threads, double a, double b, double dt, double[::1] state,
          double[::1] residual, const double[::1] rhs):
    cdef int i
    for i in prange(state.shape[0], nogil=True, num_threads=threads, schedule="static"):
        residual[i] = a*residual[i] + dt*rhs[i]
        state[i] += b*residual[i]


def ab_faces(int threads, int np, int nf, const int[::1] elements,
             const int[::1] nodes, const int[::1] plus, const double[::1] geometry,
             const double[::1] medium, const int[::1] walls, const double[::1] coeff,
             const double[::1] mean, const double[::1] yee, double[::1] flux,
             double[::1] history, double[::1] scratch, const double[::1] state,
             const double[::1] past1, const double[::1] past2):
    cdef int i, j, stride = 4*nf, count = elements.shape[0]*stride
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=256, schedule="static"):
        j = elements[i//stride]*stride + i%stride
        if walls[3*(j//nf)+1]:
            dg_ab_wall(j, np, nf, &nodes[0], &geometry[0], &medium[0], &walls[0],
                       &coeff[0], &state[0], &past1[0], &past2[0], &history[0], &scratch[0])
        dg_face(j, np, nf, &nodes[0], &plus[0], &geometry[0], &medium[0], &walls[0],
                &coeff[0], &mean[0], &yee[0], &flux[0], &history[0], &scratch[0], 6)


def ab_volume(int threads, int np, int nf, const int[::1] elements,
              const double[::1] diff, const double[::1] lift, const double[::1] inverse,
              const double[::1] medium, const double[::1] mean, const double[::1] flux, double[::1] rhs):
    cdef int i, j, count = elements.shape[0]*np
    for i in prange(count, nogil=True, num_threads=threads, use_threads_if=count>=128, schedule="static"):
        j = elements[i//np]*np + i%np
        dg_volume(j, np, nf, &diff[0], &lift[0], &inverse[0], &medium[0], &mean[0], &flux[0], &rhs[0])


def ab_mean(int threads, const int[::1] ids, const double[::1] state, const double[::1] past1,
            const double[::1] past2, double[::1] mean, int phase):
    cdef int i, j
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        mean[j] = dg_ab_mean(state[j], past1[j], past2[j], phase)


def ab_advance(int threads, const int[::1] ids, double[::1] state, double[::1] past1,
               double[::1] past2, const double[::1] rhs, double dt):
    cdef int i, j
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        past2[j] = past1[j]
        past1[j] = state[j]
        if dt != 0:
            state[j] += dt*rhs[j]


def ab_register(int threads, const int[::1] ids, double[::1] mean, double[::1] saved, int combine):
    cdef int i, j
    for i in prange(ids.shape[0], nogil=True, num_threads=threads, use_threads_if=ids.shape[0]>=2048, schedule="static"):
        j = ids[i]
        if combine:
            mean[j] = 0.5*(saved[i]+mean[j])
        else:
            saved[i] = mean[j]
