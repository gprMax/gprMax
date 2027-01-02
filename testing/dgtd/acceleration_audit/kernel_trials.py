"""Time alternating FP64 kernel variants with CUDA events. Device zero."""

from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from pycuda import driver, gpuarray
from pycuda.compiler import SourceModule
from scipy.sparse import csr_matrix

from gprMax import config
from gprMax.dgtd.backends import CUDA
from gprMax.dgtd.cuda_graph import capture


def _sliced_rows(matrix):
    """Pack a short-row CSR projection into column-major slices of 32 rows.

    Sorting by length limits padding and keeps neighbouring lanes reading
    adjacent entries. The original summation order within each row is unchanged.
    """
    width = 32
    lengths = np.diff(matrix.indptr)
    order = np.argsort(-lengths, kind="stable")
    counts = lengths[order]
    # The longest row in each slice determines its storage.
    offsets = width * np.r_[0, np.cumsum(counts[::width], dtype=np.int64)]
    if offsets[-1] + width > np.iinfo(np.int32).max:
        raise ValueError("Sliced DGTD projection exceeds CUDA index range")
    position = np.arange(len(order))
    start = offsets[position // width] + position % width
    rows = np.column_stack((order, start, start + width * counts))
    # Map each original CSR entry to its slot without a Python loop over faces.
    base = np.empty_like(start)
    base[order] = start
    slots = np.repeat(base - width * matrix.indptr[:-1].astype(np.int64), lengths)
    slots += width * np.arange(matrix.nnz)
    indices = np.zeros(offsets[-1], np.int32)
    values = np.zeros(offsets[-1], np.float64)
    indices[slots] = matrix.indices
    values[slots] = matrix.data
    return rows.astype(np.int32), indices, values


def sequence(*actions):
    def invoke():
        for action in actions:
            action()

    return invoke


def measure(backend, label, variants):
    # One graph launch per event interval keeps Python dispatch out of
    # these timings. Convert milliseconds per 100 operations to microseconds.
    variants = {key: capture(backend, [fn] * 100) for key, fn in variants.items()}
    if any(fn is None for fn in variants.values()):
        raise RuntimeError("The kernel trials require CUDA graph support")
    samples = {name: [] for name in variants}
    a, b = driver.Event(), driver.Event()
    for j in range(8):
        for name in list(variants) if j % 2 else reversed(variants):
            fn = variants[name]
            fn()
            a.record()
            fn()
            b.record()
            b.synchronize()
            if j:
                samples[name].append(b.time_since(a) * 10)
    print(
        label, {k: np.round(np.percentile(v, [0, 50, 100]), 3).tolist() for k, v in samples.items()}
    )


def maxwell(b, rng, copies, backing):
    from gprMax.dgtd.native_pml import VerletBacking
    from tests.dgtd.test_curved_maxwell import _mesh

    op = _mesh(2, 1, centered=not backing, copies=copies)
    initial = rng.normal(size=op.size)
    u, drive = b.buffer(initial), b.zeros(1)
    rates = rng.normal(size=op.size)
    base, out = b.buffer(rates), b.buffer(rates)
    cells = np.arange(op.k, dtype=np.int32)
    tile = b.tiled_maxwell(
        op, u, drive, base, [b.zeros(1) for _ in range(2)], elements=b.buffer(cells)
    )
    table = b.tile_tables(op)
    faces = tuple(table[k] for k in ("nodes", "plus", "geometry"))
    volume = tuple(table[k] for k in ("diff", "lift", "inverse", "medium")) + (u,)
    for magnetic in [0, 1]:
        if not backing:
            flux = b.zeros(op.k * 72)
            face = b.ab_kernel(
                "trial_faces", op.k * 24, "PPPPPPi", *faces, table["medium"], u, flux, magnetic
            )
            curl = b.ab_kernel("trial_volume", op.k * 10, "PPPPPPPi", *volume, flux, out, magnetic)
            ref, alt = tile, sequence(face, curl)
            label = "centered"
        else:
            swap = VerletBacking._swap(b, op, cells, u, base)
            half = 1e-5
            ref = sequence(partial(swap, magnetic, half), tile, partial(swap, magnetic, 0.0))
            alt = b.ab_kernel(
                "trial_backing",
                op.k * 32,
                "P" * 12 + "id",
                *faces,
                table["wall"],
                b.buffer(op.wall_coeff),
                *volume,
                b.buffer(rates),
                out,
                magnetic,
                half,
            )
            label = "backing"
        base.set(rates)
        out.set(rates)
        ref()
        alt()
        select = np.arange(op.size) % 6 // 3 == magnetic
        np.testing.assert_allclose(out.get()[select], base.get()[select], rtol=2e-12, atol=2e-12)
        np.testing.assert_array_equal(out.get()[~select], rates[~select])
        np.testing.assert_array_equal(u.get(), initial)
        measure(b, f"{label} {op.k} cells magnetic={magnetic}", {"tiled": ref, "trial": alt})


def run():
    config.sim_config = SimpleNamespace(devices={"nvcc_opts": ["-w"]})
    grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))

    def module(source, **opts):
        return SourceModule(
            source + "\n" + Path(__file__).with_name("experiments.cu").read_text(), **opts
        )

    b = CUDA(SimpleNamespace(grid=grid, source_module=module))
    rng = np.random.default_rng(17)
    for copies in (32, 512):
        for backing in [False, True]:
            maxwell(b, rng, copies, backing)
    rng = np.random.default_rng(17)
    for n, w in [
        (1, 36),
        (64, 128),
        (512, 256),
        (1024, 8),
        (4096, 16),
        (16384, 16),
        (4096, 128),
        (16384, 64),
    ]:
        k = rng.integers(0, 2 * w + 1, n)
        ptr = np.r_[0, np.cumsum(k)].astype(np.int32)
        m = csr_matrix(
            (rng.normal(size=ptr[-1]), rng.integers(0, n * 3, ptr[-1], dtype=np.int32), ptr),
            shape=(n, n * 3),
        )
        x = rng.normal(size=n * 3)
        src, dst = b.buffer(x), b.zeros(n)
        t = perf_counter()
        packed = tuple(map(b.buffer, _sliced_rows(m)))
        driver.Context.synchronize()
        pack = (perf_counter() - t) * 1e3
        variants = {}
        for name in ("csr", "csr_warp", "csr_sliced"):
            tables = packed if name == "csr_sliced" else b.csr_buffers(m)
            fn = b.ab_kernel(
                name, n * (32 if name == "csr_warp" else 1), "PPPPPP", *tables, src, dst, 0
            )
            fn()
            np.testing.assert_allclose(dst.get(), m @ x, atol=1e-12)
            variants[name] = fn
        measure(b, f"{n} rows {w} mean pack_ms={pack:.3f}", variants)
    for cells in [128, 1500, 16000]:
        group = np.arange(cells, dtype=np.int32)
        n = 60 * cells
        ids = b.buffer(np.arange(n, dtype=np.int32))
        elements = b.buffer(group)
        u, p, q, v = [b.buffer(rng.normal(size=n)) for _ in range(4)]
        mean = b.ab_kernel("ab_mean", n, "PPPPPii", ids, u, p, q, v, 1, 0)
        step = b.ab_kernel("ab_advance", n, "PPPPPd", ids, u, p, q, v, 0.0)
        fast = b.ab_kernel("tier_mean", n, "PiPPPP", elements, 60, u, p, q, v)
        advance = b.ab_kernel("tier_step", n, "PiPPPPd", elements, 60, u, p, q, v, 0.0)
        measure(
            b,
            f"tier {cells}",
            {"indexed": sequence(mean, step), "element": sequence(fast, advance)},
        )
        coeff = b.buffer(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))

        def bind(ids, coeff=coeff, u=u, v=v):
            return b.ab_kernel(
                "bulk_ab",
                len(ids),
                "iPPPPPPPd",
                1,
                b.buffer(ids),
                coeff,
                u,
                v,
                *(b.zeros(2 * len(ids)) for _ in range(3)),
                1e-12,
            )

        electric = np.arange(n, dtype=np.int32).reshape(-1, 6)[:, :3]
        split = [bind(electric[:, j]) for j in range(3)]
        joined = bind(electric.ravel())
        measure(b, f"bulk {cells}", {"split": sequence(*split), "joined": joined})


if __name__ == "__main__":
    driver.init()
    ctx = driver.Device(0).make_context()
    try:
        run()
    finally:
        ctx.pop()
        ctx.detach()
