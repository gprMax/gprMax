"""Maxwell action on affine tetrahedra with a local field degree.

Traces of a linear Riemann flux commute with the receiver's face mass
projection. Each local lift can therefore consume just its own face nodes.
Only the exterior trace crossing a degree jump needs a transfer matrix.
"""

from itertools import permutations
from pathlib import Path

import numpy as np

from .backends import OpenMP
from .hp import transfer
from .reference import ReferenceTet


def _face_tables(op, refs):
    """Build one oriented donor-node list per degree and ordered vertex triple."""
    degrees = op.hp.orders
    shape = (op.spec.order + 1,)
    orientations = np.full(shape + (4, 4, 4), -1, dtype=np.int32)
    indices = []
    weights = []
    maps = np.full(shape * 2, -1, dtype=np.int32)
    for p, ref in refs.items():
        # A face of the donor is addressed in the vertex order of the receiver.
        lookup = {tuple(power): i for i, power in enumerate(ref.powers)}
        for vertices in permutations(range(4), 3):
            orientations[(p, *vertices)] = len(indices)
            powers = np.zeros((ref.triangle.count, 4), dtype=int)
            powers[:, vertices] = ref.triangle.powers
            indices.append(len(powers))
            indices.extend(lookup[tuple(power)] for power in powers)
        for q in refs:
            if p == q:
                continue
            # Exterior q -> local p. Store the receiver coordinate contiguously.
            maps[p, q] = len(weights)
            B, R = transfer(2, min(p, q), max(p, q))
            weights.extend((B if p > q else R).T.ravel())

    # The three corners survive every order change, including non-nested
    # grids. Their images uniquely determine the entire face permutation.
    vertices = op.ref.triangle.powers.argmax(axis=0)
    corners = op.ref.powers.argmax(axis=1)
    links = np.zeros((op.k, 4, 4), dtype=np.int32)
    for f in range(4):
        plus = op.plus[:, f]
        k = np.flatnonzero(plus[:, 0] >= 0)
        other = plus[k, 0] // op.n
        a, b, c = corners[plus[k[:, None], vertices] % op.n].T
        p, q = degrees[k], degrees[other]
        links[:, f, 0] = plus[:, 0]
        links[k, f, 0] = other
        links[k, f, 1] = op.hp.offsets[other]
        links[k, f, 2] = orientations[q, a, b, c]
        links[k, f, 3] = maps[p, q]
    return links, np.array(indices, dtype=np.int32), np.array(weights or [0.0])


def _flux_weights(op):
    """Affine impedance factors for the electric and magnetic jumps.

    A zero exterior trace with the wall's impedance is the static wall
    Riemann solve. This includes the short (PEC) and open (PMC) limits.
    """
    other = op.plus[:, :, 0]
    z = op.medium[:, 4, None]
    zr = np.where(
        other >= 0,
        op.medium[np.maximum(other, 0) // op.n, 4],
        op.wall_coeff[np.maximum(op.wall[:, :, 0], 0)],
    )
    area = op.faces[:, :, 3]
    scale = area / (z + zr)
    weights = np.stack((scale, scale * zr), axis=-1)
    pmc = other == -2
    weights[pmc, 0] = 0
    weights[pmc, 1] = area[pmc]
    return weights


_SIGNATURE = "P" * 15


def _compile(backend, refs):
    """Register only the specializations in use with the graph-aware launcher."""
    from pycuda.compiler import SourceModule

    from gprMax import config

    source = []
    for ref in refs.values():
        n, f = ref.count, ref.triangle.count
        if f"hp_maxwell_{n}" not in backend.functions:
            source.append(f"HP_MAXWELL({n}, {f}, {_threads(n)})")
    if not source:
        return
    here = Path(__file__).parent
    module = SourceModule(
        "\n".join(
            [(here / "maxwell_tile.h").read_text(), (here / "hp_maxwell.cu").read_text(), *source]
        ),
        options=config.sim_config.devices["nvcc_opts"],
    )
    for ref in refs.values():
        name = f"hp_maxwell_{ref.count}"
        if name not in backend.functions:
            fun = module.get_function(name)
            fun.prepare("i" + _SIGNATURE)
            backend.functions[name] = fun


def _threads(n):
    # A warp per small cell. Larger cells share a whole block.
    if n <= 10:
        return 32
    return 128 if n <= 35 else 256


class CompactMaxwell:
    """Share affine geometry and reference tables across RK stages and AB tiers."""

    def __init__(self, backend, op):
        if op.curved is not None or op.history_size or op.yee:
            raise ValueError("Compact Maxwell requires static, affine standalone faces")
        self.backend = backend
        self.degrees = op.hp.orders
        self.size = int(op.hp.offsets[-1]) * 6
        self.table_bytes = 0
        refs = {int(p): ReferenceTet(int(p)) for p in np.unique(self.degrees)}
        self.metal = hasattr(backend, "kernel")
        self.openmp = isinstance(backend, OpenMP)
        if not self.metal and not self.openmp:
            _compile(backend, refs)
        offsets = op.hp.offsets[:-1].astype(np.int32)
        traces = _face_tables(op, refs)
        transfers = self._buffers(offsets, *traces)
        self.transfer_bytes = self.table_bytes
        # The OpenMP path shares the general affine Riemann flux and
        # volume row kernels. GPUs store the receiver index contiguously.
        walls = (
            (op.wall, op.wall_coeff)
            if self.openmp
            else (op.wall[:, :, 0], _flux_weights(op))
        )
        self.common = transfers + self._buffers(op.faces, op.medium, *walls, op.inverse)
        self.local = {}
        for p, ref in refs.items():
            diff, lift = ref.derivative, ref.lift
            if not self.openmp:
                diff, lift = diff.transpose(0, 2, 1), lift.transpose(0, 2, 1)
            self.local[p] = (
                ref.count,
                ref.triangle.count,
                self._buffers(ref.faces, diff, lift),
            )

    def _buffers(self, *tables):
        buffers = tuple(self.backend.buffer(array) for array in tables)
        self.table_bytes += sum(array.size * array.dtype.itemsize for array in buffers)
        return buffers

    def bind(self, state, drive, rhs, elements=None):
        """Apply a whole step or evaluate only the given receiver cells."""
        dtype = np.float32 if self.metal else np.float64
        if any(a.dtype != dtype or a.size != self.size for a in (state, rhs)):
            raise ValueError(f"Compact Maxwell requires packed {np.dtype(dtype)} fields and rates")
        if elements is None:
            elements = np.arange(self.degrees.size, dtype=np.int32)
        else:
            elements = elements.get() if hasattr(elements, "gpudata") else np.asarray(elements)
            # Negative indices are valid NumPy lookups but invalid device addresses.
            if elements.ndim != 1 or (
                elements.size
                and (
                    elements.dtype.kind not in "iu"
                    or elements.min() < 0
                    or elements.max() >= self.degrees.size
                )
            ):
                raise ValueError("Compact Maxwell requires valid receiver cell indices")
            elements = elements.astype(np.int32, copy=False)
        degrees = self.degrees[elements]
        kernels = []
        for p, (n, nf, tables) in self.local.items():
            cells = elements[degrees == p]
            if not cells.size:
                continue
            args = (*self._buffers(cells), *self.common, *tables, state, rhs)
            if self.openmp:
                kernels.append(self.backend.ab_kernel("hp_maxwell", cells.size, "", n, nf, *args))
            elif self.metal:
                # One threadgroup evaluates all 4*nf faces then the n volume rows.
                threads = 32 * ((4 * nf + 31) // 32)
                kernels.append(
                    self.backend.kernel(
                        "hp_maxwell", threads * cells.size, *args, n, nf, block_size=threads
                    )
                )
            else:
                kernels.append(
                    self.backend.ab_kernel(
                        f"hp_maxwell_{n}",
                        _threads(n) * cells.size,
                        _SIGNATURE,
                        *args,
                        block_size=max(128, _threads(n)),
                    )
                )

        def evaluate(stage=0):
            if stage != 5:  # Stage 5 updates dynamic walls only.
                for kernel in kernels:
                    kernel()

        return evaluate
