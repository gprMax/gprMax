"""Complex sparse shift-invert solves on a PyCUDA context."""

import ctypes as ct

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from gprMax.dgtd import cuda_port_sparse

pytestmark = pytest.mark.gpu


@pytest.fixture
def cuda(gpu_device):
    from pycuda import driver, gpuarray

    context = driver.Device(gpu_device).make_context()
    try:
        yield gpuarray
    finally:
        context.pop()
        context.detach()


def test_shifted_solve_pivoting_and_phase(cuda, monkeypatch):
    from pycuda import driver

    lib = cuda_port_sparse._cusparse()
    solve = lib.cusparseSpSV_solve

    def checked_solve(handle, op, alpha, *args):
        # Catch an unaligned host double2 before it faults inside Windows cuSPARSE.
        assert ct.cast(alpha, ct.c_void_p).value % 16 == 0
        return solve(handle, op, alpha, *args)

    monkeypatch.setattr(lib, "cusparseSpSV_solve", checked_solve)
    rng = np.random.default_rng(102)
    n = 257  # Include a partial CUDA block.
    matrix = sparse.diags(
        [-1j, 0.3, 3 + 0.02j, -0.25j, 0.4 + 0.1j], [-19, -1, 0, 1, 19], shape=(n, n), format="csc"
    )[rng.permutation(n)]
    reference = splu(matrix)
    for permutation in (reference.perm_r, reference.perm_c):
        assert not np.array_equal(permutation, np.argsort(permutation))
    load = cuda.empty(n + 2, np.complex128)[1:-1]
    out = cuda.empty(n, np.complex128)
    strided = cuda.empty(2 * n, np.complex128)[::2]
    rhs = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    def unexpected(*args, **kwargs):
        pytest.fail("Repeated solve allocated device memory or refactored the matrix")

    with cuda_port_sparse.ShiftedSolve(matrix) as lu:
        monkeypatch.setattr(driver, "mem_alloc", unexpected)
        monkeypatch.setattr(cuda_port_sparse, "splu", unexpected)
        for angle in (0, np.pi / 2, 1.43, -2.8):
            b = np.exp(1j * angle) * rhs
            load.set(b)
            lu.solve(load, out)
            np.testing.assert_array_equal(load.get(), b)
            np.testing.assert_allclose(out.get(), reference.solve(b), rtol=1e-12, atol=1e-13)
            lu.solve(load, load)
            np.testing.assert_allclose(matrix @ load.get(), b, rtol=1e-12, atol=1e-13)
        for invalid in (rhs, load[1:], strided):
            with pytest.raises(ValueError, match="contiguous"):
                lu.solve(invalid, out)
    with pytest.raises(RuntimeError, match="context manager"):
        lu.solve(load, out)


def test_shifted_solve_preserves_active_context(cuda, gpu_device):
    from pycuda import driver

    context = driver.Context.get_current()
    vector = cuda.to_gpu(np.array([1 + 2j]))
    with cuda_port_sparse.ShiftedSolve(sparse.eye(1, format="csc")) as lu:
        other = driver.Device(gpu_device).make_context()
        try:
            with pytest.raises(RuntimeError, match="original PyCUDA context"):
                lu.solve(vector, vector)
            assert driver.Context.get_current() == other
        finally:
            other.pop()
            other.detach()
        lu.solve(vector, vector)
    assert driver.Context.get_current() == context
    np.testing.assert_array_equal(vector.get(), [1 + 2j])


def test_shifted_solve_cleans_up_partial_analysis(cuda, monkeypatch):
    lib = cuda_port_sparse._cusparse()
    analysis, destroy = lib.cusparseSpSV_analysis, lib.cusparseSpSV_destroyDescr
    created, released = [], []

    def fail_second(*args):
        created.append(args[-2].value)
        if len(created) == 2:
            raise RuntimeError("failed upper analysis")
        analysis(*args)

    def release(descriptor):
        released.append(descriptor.value)
        destroy(descriptor)

    matrix = sparse.eye(5, format="csc", dtype=complex)
    with monkeypatch.context() as patch:
        patch.setattr(lib, "cusparseSpSV_analysis", fail_second)
        patch.setattr(lib, "cusparseSpSV_destroyDescr", release)
        with pytest.raises(RuntimeError, match="failed upper"):
            with cuda_port_sparse.ShiftedSolve(matrix):
                pytest.fail("Expected analysis failure")
    assert released == created[::-1]
    vector = cuda.to_gpu(np.arange(5, dtype=complex))
    with cuda_port_sparse.ShiftedSolve(matrix) as lu:
        lu.solve(vector, vector)
    np.testing.assert_array_equal(vector.get(), np.arange(5))
