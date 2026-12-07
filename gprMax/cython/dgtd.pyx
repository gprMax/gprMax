# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP entry points for validated, contiguous DGTD operator buffers."""

from cython.parallel cimport prange

cdef extern from "../subgrids/dgtd/maxwell.h" nogil:
    void dg_face(int, int, int, const int*, const int*, const double*, const double*,
                 const int*, const double*, const double*, const double*, double*, double*, double*, int) noexcept
    void dg_volume(int, int, int, const double*, const double*, const double*, const double*,
                   const double*, const double*, double*) noexcept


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
