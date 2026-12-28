"""Verify the software binary64 boundary and the hybrid Yee curl on real Metal."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.cython import fields_updates_normal as reference
from gprMax.dgtd import metal
from gprMax.updates.metal64 import Metal64

pytestmark = pytest.mark.gpu


def test_metal_binary64_rounding(metal_dgtd_device, monkeypatch):
    """Subnormals, cancellation, halfway ties, infinities and random exponent gaps."""
    source = Path(metal.__file__).with_name("soft64.h").read_text() + """
    kernel void check64(device const ulong *a, device const ulong *b,
                        device const uint *c, device ulong *out,
                        uint i [[thread_position_in_grid]]) {
        out[4*i] = add64(a[i], b[i]);
        out[4*i+1] = mul64(a[i], b[i]);
        out[4*i+2] = from32(c[i]);
        out[4*i+3] = from32(to32(a[i]));
    }
    """
    monkeypatch.setitem(metal._shader_sources(), "check64", ("check64", source))
    device = Metal64.standalone(None, metal_dgtd_device)
    rng = np.random.default_rng(1001)
    edge = np.array([
        0., -0., 1., -1., 2.0**-53, 2.0**-24, 2.0**-150, 2.0**-149, 2.0**-126,
        2.0**-1022, 2.0**-1074, np.nextafter(1., 0.), np.nextafter(1., 2.),
        np.finfo(float).max, np.finfo(np.float32).max, np.inf, -np.inf, np.nan,
    ])
    x, y = np.meshgrid(edge, edge)
    a, b = rng.bytes(8 * 65536), rng.bytes(8 * 65536)
    a = np.r_[x.ravel(), np.frombuffer(a, float)]
    b = np.r_[y.ravel(), np.frombuffer(b, float)]
    c = np.frombuffer(rng.bytes(4 * a.size), np.float32)
    out = device.zeros(4 * len(a))
    device.kernel(
        "check64", len(a), device.buffer(a), device.buffer(b), device.buffer(c.view(np.int32)), out
    )()
    result = out.get().reshape(-1, 4)
    with np.errstate(all="ignore"):
        expected = np.column_stack((a + b, a * b, c.astype(float), a.astype(np.float32).astype(float)))
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    keep = ~np.isnan(expected)
    np.testing.assert_array_equal(result[keep].view(np.uint64), expected[keep].view(np.uint64))


@pytest.mark.parametrize("mode", range(-1, 6))
def test_metal_binary64_yee_curl(metal_dgtd_device, mode):
    """Check both staggered grids, all reductions and untouched ghost planes."""
    rng = np.random.default_rng(211)
    grid = SimpleNamespace(nx=6, ny=5, nz=7, eigenmodeports=(), eigenmodesources=())
    device = Metal64.standalone(None, metal_dgtd_device)
    device.allocate(grid)
    grid.ID = rng.integers(0, 4, (6, *grid.Ex.shape), dtype=np.uint32)
    grid.updatecoeffsE, grid.updatecoeffsH = rng.normal(size=(2, 4, 5))
    arrays = [getattr(grid, name) for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
    for a in arrays:
        a[:] = rng.normal(size=a.shape)
    native = [a.copy() for a in arrays]
    device.bind(SimpleNamespace(grid=grid, mode2d=mode, bulk_coefficients=grid))
    for electric, update, coeff in (
        (False, reference.update_magnetic, grid.updatecoeffsH),
        (True, reference.update_electric, grid.updatecoeffsE),
    ):
        update(grid.nx, grid.ny, grid.nz, mode, 1, coeff, grid.ID, *native)
        device.curl(electric)
        np.testing.assert_allclose(arrays, native, rtol=2e-14, atol=2e-14)
