"""Check the CUDA port stencil against the independent CPU injection without a GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.cython.eigenmode_source import update_eigenmode_electric
from gprMax.impedance_surfaces import ImpedanceSurfaceSystem
from gprMax.updates.cuda_modal import aperture_copies, modal_rows


@pytest.mark.unit
@pytest.mark.parametrize("normal", range(3))
@pytest.mark.parametrize("direction", (-1, 1))
def test_sparse_modal_jump_matches_cpu(normal, direction):
    """Exercise every aperture rim, inactive row, and both transverse signs."""
    shape = (7, 8, 9)
    grid = SimpleNamespace(
        dl=np.array([2.0, 3.0, 5.0]),
        ID=np.zeros((6, *shape), dtype=np.uint32),
        updatecoeffsE=np.zeros((1, 5)),
        Ex=np.zeros(shape),
        Ey=np.zeros(shape),
        Ez=np.zeros(shape),
    )
    rng = np.random.default_rng(42)
    # Include held samples at and outside the plane and cropped aperture.
    edge = np.indices((3, *shape), dtype=np.int32).reshape(4, -1).T
    system = grid.impedance_surfaces = SimpleNamespace(
        edge_info=edge,
        edge_count=len(edge),
        edge_fraction=rng.integers(1, 5, len(edge)) / 4,
        edge_runtime=rng.random((len(edge), 2)),
    )
    source = SimpleNamespace(
        normal_axis=normal,
        transverse_axes=tuple(i for i in range(3) if i != normal),
        transverse_start=(1, 2),
        transverse_stop=(4, 6),
        plane_index=3,
    )
    profiles = rng.standard_normal((2, 3, 4, 5))
    envelopes = np.array([0.42, -0.17])

    def inject(iteration, grid):
        update_eigenmode_electric["double"](
            1,
            normal,
            direction,
            *source.transverse_start,
            *source.transverse_stop,
            source.plane_index,
            np.zeros(3, dtype=np.int32),
            np.array(shape, dtype=np.int32),
            envelopes[iteration],
            *profiles[iteration],
            grid.updatecoeffsE,
            grid.ID,
            grid.Ex,
            grid.Ey,
            grid.Ez,
        )

    source.update_eigenmode_electric = inject
    rows, scale = modal_rows(grid, source)
    actual = np.zeros(len(edge))
    for basis, envelope in enumerate(envelopes):
        ImpedanceSurfaceSystem.capture_modal_source(system, grid, source, basis)
        actual[rows[:, 0]] += scale * envelope * profiles[basis].ravel()[rows[:, 1]]
    np.testing.assert_allclose(actual, system._pending_modal_delta, rtol=2e-14)


@pytest.mark.unit
@pytest.mark.parametrize("direction", (-1, 1))
def test_sparse_aperture_translates_only_used_ghost_samples(direction):
    """Exercise a main-grid field offset beyond 32 bits without allocating a volume."""
    aperture = 6 if direction > 0 else 0
    inside = 5 if direction > 0 else 0
    system = SimpleNamespace(
        # Two rows share one tangential ghost. Normal H at the same index
        # belongs to the regular aperture update, not the ghost exchange.
        h_info=np.array([(2, 1, 6, 2), (2, 1, 6, 2), (1, 1, 6, 2), (2, 1, 5, 2)]),
        edge_info=np.array([(0, 1, aperture, 2), (1, 2, inside, 4)]),
    )
    guide = SimpleNamespace(
        main_grid=SimpleNamespace(size=(100000, 2048, 32)),
        aux_grid=SimpleNamespace(size=(5, 6, 8), impedance_surfaces=system),
        normal_axis=1,
        transverse_axes=(0, 2),
        plane_index=10,
        direction_sign=direction,
        u0=90000,
        v0=2,
        spec=SimpleNamespace(length_cells=6),
        _impedance_deposit_indices=np.array([0, 1]),
    )
    h, e = aperture_copies(guide)
    main_h = 10 if direction > 0 else 9
    main_e = 9 if direction > 0 else 10
    main_shape = np.asarray(guide.main_grid.size) + 1
    aux_shape = np.asarray(guide.aux_grid.size) + 1
    np.testing.assert_array_equal(h[:, 0], [2])
    np.testing.assert_array_equal(np.unravel_index(h[0, 1], main_shape), (90001, main_h, 4))
    np.testing.assert_array_equal(np.unravel_index(h[0, 2], aux_shape), (1, 6, 2))
    np.testing.assert_array_equal(e[:, 0], [0, 1])
    np.testing.assert_array_equal(np.unravel_index(e[:, 1], aux_shape), system.edge_info[:, 1:].T)
    np.testing.assert_array_equal(
        np.unravel_index(e[:, 2], main_shape), [[90001, 90002], [10, main_e], [4, 6]]
    )
