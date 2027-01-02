# cython: language_level=3, boundscheck=False, wraparound=False
"""OpenMP volume-node updates for diagonal and pole-based material laws."""

from cython.parallel cimport prange


cdef extern from "../dgtd/maxwell.h" nogil:
    void dg_bulk_verlet(int, int, int, const int*, const double*, const double*, double*, double*, double) noexcept
    void dg_bulk_rk(int, int, int, const int*, const double*, const double*, double*, double*, double*,
                    double, double, double) noexcept
    void dg_bulk_ab(int, int, int, const int*, const double*, const double*, double*, double*, double*,
                    double*, double) noexcept


def bulk_verlet(int threads, int poles, const int[::1] ids, const double[::1] coeff, const double[::1] state,
                double[::1] rhs, double[::1] aux, double dt):
    cdef int i, n = ids.shape[0]
    for i in prange(n, nogil=True, num_threads=threads, use_threads_if=n>=512, schedule="static"):
        dg_bulk_verlet(i,n,poles,&ids[0],&coeff[0],&state[0],&rhs[0],&aux[0],dt)


def bulk_rk(int threads, int poles, const int[::1] ids, const double[::1] coeff, const double[::1] state,
            double[::1] rhs, double[::1] aux, double[::1] residual, double a, double b, double dt):
    cdef int i, n = ids.shape[0]
    for i in prange(n, nogil=True, num_threads=threads, use_threads_if=n>=512, schedule="static"):
        dg_bulk_rk(i,n,poles,&ids[0],&coeff[0],&state[0],&rhs[0],&aux[0],&residual[0],a,b,dt)


def bulk_ab(int threads, int poles, const int[::1] ids, const double[::1] coeff, const double[::1] mean,
            double[::1] rhs, double[::1] aux, double[::1] old, double[::1] older, double dt):
    cdef int i, n = ids.shape[0]
    for i in prange(n, nogil=True, num_threads=threads, use_threads_if=n>=512, schedule="static"):
        dg_bulk_ab(i,n,poles,&ids[0],&coeff[0],&mean[0],&rhs[0],&aux[0],&old[0],&older[0],dt)
