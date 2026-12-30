"""The HSG surfaces must not turn a static field into one that grows in time.

A static E field is the gradient of a potential. Its Yee circulation is zero, so
no H may build up. If a surface hands over a tangential field with circulation,
the total magnetic flux out of some Yee cell changes at every step. The same
holds for static H and electric charge. The unit tests check that condition
exactly on both surfaces, and the solves check its effect and the stability of
the default settings on cells that are not cubes.

Models in which a conductor or an object crosses the Inner Surface, and
``filter=False``, keep the earlier transfer, which does not meet the condition.
"""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.subgrids.precursor_nodes import PrecursorNodesCurlFree, PrecursorNodesFiltered
from gprMax.subgrids.surface_transfer import InnerSurfaceTransfer, edge_weights, node_weights
from gprMax.subgrids.updates import create_updates

AXES = "xyz"
SPACING = (1.0, 1.5, 0.7)


def gradient(potential, spacing, magnetic):
    """Field components on Yee-shaped arrays (one sample larger than the cells).

    E nodes are cell corners and H nodes are cell centres, so H edges start at
    index one: edge q joins cells q - 1 and q.
    """
    field = []
    for axis in range(3):
        values = np.zeros_like(potential)
        target = [slice(None)] * 3
        target[axis] = slice(1, None) if magnetic else slice(None, -1)
        values[tuple(target)] = np.diff(potential, axis=axis) / spacing[axis]
        field.append(values)
    return field


def divergence(field, spacing, magnetic):
    """Charge at the nodes of the opposite family, away from the array ends."""
    total = 0
    for axis in range(3):
        # H flux through a cell uses faces q and q + 1; E charge uses q - 1 and q.
        change = np.diff(field[axis], axis=axis) / spacing[axis]
        inner = [slice(1, -2) if magnetic else slice(2, -1)] * 3
        inner[axis] = slice(1, -1)
        total = total + change[tuple(inner)]
    return total


def assert_no_charge(field, spacing, magnetic):
    largest = max(abs(values).max() for values in field)
    assert largest > 0.1
    assert abs(divergence(field, spacing, magnetic)).max() < 1e-10 * largest / min(spacing)


def unit_grid(shape, spacing):
    """Grid of one material whose curl coefficients are the inverse cell sizes."""
    coefficients = np.array([[1.0, *(1 / d for d in spacing), 0.0]])
    names = {name + axis: np.zeros(shape) for name in "EH" for axis in AXES}
    lookup = {name: i for i, name in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"))}
    return dict(
        updatecoeffsE=coefficients,
        updatecoeffsH=coefficients,
        ID=np.zeros((6, *shape), np.uint32),
        IDlookup=lookup,
        **names,
    )


@pytest.fixture
def model(coupled_grids):
    """Factory for a coupled pair with unit coefficients and unequal cell sizes."""

    def _make(ratio=3, order=1):
        pair = coupled_grids(ratio=ratio, interpolation=order, filtered=True, filter=True)
        for grid, spacing in ((pair.main, SPACING), (pair.sub, [d / ratio for d in SPACING])):
            for name, value in unit_grid(grid.Ex.shape, spacing).items():
                setattr(grid, name, value)
            grid.dl = np.array(spacing)
        if ratio > 1:
            pair.precursors = PrecursorNodesCurlFree(pair.main, pair.sub)
        return pair

    return _make


@pytest.mark.unit
@pytest.mark.parametrize("ratio", [3, 5, 7])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_edge_weights_are_differences_of_the_node_weights(ratio, order):
    source = np.arange(8.0)
    nodes = node_weights(source, np.arange(7 * ratio + 1) / ratio, order)
    potential = np.random.default_rng(0).normal(size=8)
    np.testing.assert_allclose(
        edge_weights(nodes, ratio) @ np.diff(potential),
        np.diff(nodes @ potential) * ratio,
        atol=1e-11,
    )


def sample_main_grid(precursors, family):
    """Run the solver's own steps from main grid fields to Inner Surface values."""
    kind = "electric" if family == "E" else "magnetic"
    getattr(precursors, f"update_{kind}")()
    getattr(precursors, f"calc_exact_{kind}_in_time")()


@pytest.mark.unit
@pytest.mark.parametrize("static", ["E", "H"])
@pytest.mark.parametrize("ratio,order", [(3, 1), (5, 1), (7, 1), (3, 2), (3, 3), (5, 5)])
def test_inner_surface_adds_no_charge(model, static, ratio, order):
    pair = model(ratio, order)
    main, fine = pair.main, pair.sub
    potential = np.random.default_rng(1).normal(size=main.Ex.shape)
    for axis, values in zip(AXES, gradient(potential, SPACING, magnetic=static == "H")):
        getattr(main, static + axis)[:] = values
    sample_main_grid(pair.precursors, static)
    other = "H" if static == "E" else "E"
    (fine.update_magnetic_is if static == "E" else fine.update_electric_is)(pair.precursors)
    changed = [getattr(fine, other + axis) for axis in AXES]
    assert_no_charge(changed, fine.dl, magnetic=other == "H")


@pytest.mark.unit
@pytest.mark.parametrize("family", ["E", "H"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_filter_removes_a_field_that_alternates_from_cell_to_cell(coupled_grids, family, axis):
    """Along any axis, including those in the plane of a face."""
    pair = coupled_grids(ratio=3)
    for component in AXES:
        field = getattr(pair.main, family + component)
        field[:] = (-1.0) ** np.indices(field.shape)[axis]
    largest = {}
    for name, precursors in (
        ("plain", pair.precursors),
        ("filtered", PrecursorNodesCurlFree(pair.main, pair.sub)),
    ):
        sample_main_grid(precursors, family)
        names = precursors.fn_e if family == "E" else precursors.fn_m
        largest[name] = max(abs(getattr(precursors, name)).max() for name in names)
    assert largest["filtered"] < 1e-12
    assert largest["plain"] > 0.3


@pytest.mark.unit
@pytest.mark.parametrize("curl_free,share", [(True, 1 / 3), (False, 1.0)])
def test_outer_surface_averages_only_with_the_curl_free_transfer(coupled_grids, curl_free, share):
    pair = coupled_grids(ratio=3, filtered=True)
    fine, main = pair.sub, pair.main
    if curl_free:
        PrecursorNodesCurlFree(main, fine)
    # Lower x face: Ey correction from the fine Hz at the centre of one main grid edge.
    first = fine.n_boundary_cells - fine.ratio * fine.is_os_sep
    normal = first - fine.ratio + fine.ratio // 2
    fine.Hz[normal, first + fine.ratio + fine.ratio // 2, first + fine.ratio] = 1
    fine.update_electric_os(main)
    assert abs(main.Ey).max() == pytest.approx(share)


# Main grid index ranges that hold a material, measured from the lower corner of
# the Inner Surface, which is five cells wide. None leaves an axis unbounded.
MEDIA = {
    "uniform": (None, "soil", True),
    "half-space": ((None, None, (-99, 1)), "soil", True),
    "layer": ((None, (1, 2), None), "soil", True),
    "object inside": (((2, 3), (2, 3), (2, 3)), "pec", True),
    "object beyond the filter": ((None, None, (-99, -3)), "pec", True),
    "rod": (((1, 2), (1, 2), None), "soil", False),
    "metal rod": (((1, 2), (1, 2), None), "pec", False),
    "metal plate": ((None, None, (1, 2)), "pec", False),
    "magnetic wall": ((None, (1, 2), None), "pmc", False),
    "metal next to one face": ((None, None, (-1, 0)), "pec", False),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", MEDIA)
def test_transfer_follows_the_medium_at_the_inner_surface(coupled_grids, make_material, name):
    region, material, suits = MEDIA[name]
    pair = coupled_grids(ratio=3, filtered=True, is_lower=(5, 5, 5), is_upper=(10, 10, 10))
    main, fine = pair.main, pair.sub
    main.materials += [make_material(ID="pmc", numID=2), make_material(ID="soil", numID=3)]
    number = {m.ID: m.numID for m in main.materials}[material]
    corner = (fine.i0, fine.j0, fine.k0)
    cells = [
        slice(None) if part is None else slice(max(0, start + part[0]), start + part[1])
        for start, part in zip(corner, region or (None,) * 3)
    ]
    main.ID[(slice(None), *cells)] = number

    assert InnerSurfaceTransfer(fine, np.float64).suits(main) is suits
    updater = create_updates(SimpleNamespace(G=main, subgrids=[fine])).updaters[0]
    assert type(updater.precursors) is (PrecursorNodesCurlFree if suits else PrecursorNodesFiltered)
    # The two surfaces must change together
    assert fine.os_samples == (3 if suits else 1)


@pytest.mark.unit
@pytest.mark.parametrize("static", ["E", "H"])
@pytest.mark.parametrize("ratio", [1, 3, 5])
def test_outer_surface_adds_no_charge(model, static, ratio):
    pair = model(ratio, 1)
    main, fine = pair.main, pair.sub
    assert fine.os_samples == ratio
    potential = np.random.default_rng(2).normal(size=fine.Ex.shape)
    for axis, values in zip(AXES, gradient(potential, fine.dl, magnetic=static == "H")):
        setattr(fine, static + axis, values)
    other = "H" if static == "E" else "E"
    (fine.update_magnetic_os if static == "E" else fine.update_electric_os)(main)
    changed = [getattr(main, other + axis) for axis in AXES]
    assert_no_charge(changed, main.dl, magnetic=other == "H")


def _magnetic_history(path, subgrid):
    d = 0.003
    scene = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=(22 * d,) * 3),
        gprMax.Discretisation(p1=(d,) * 3),
        gprMax.TimeWindow(iterations=300),
        gprMax.PMLThickness(thickness=4),
        gprMax.OMPThreads(n=1),
        # A Gaussian current leaves two static charges at the ends of the dipole.
        gprMax.Waveform(wave_type="gaussian", amp=1, freq=4e9, id="pulse"),
        gprMax.HertzianDipole(polarisation="z", p1=(5 * d, 11 * d, 11 * d), waveform_id="pulse"),
        gprMax.Rx(p1=(17 * d, 10 * d, 11 * d)),
    ):
        scene.add(obj)
    if subgrid:
        scene.add(gprMax.SubGridHSG(p1=(9 * d,) * 3, p2=(13 * d,) * 3, ratio=3, id="empty"))
    gprMax.run(
        scenes=[scene],
        outputfile=path,
        subgrid=subgrid,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as output:
        return np.stack([output[f"rxs/rx1/H{axis}"][()] for axis in AXES])


@pytest.mark.integration
def test_empty_subgrid_does_not_make_the_magnetic_field_grow(tmp_path):
    plain = _magnetic_history(tmp_path / "plain", False)
    empty = _magnetic_history(tmp_path / "empty", True)
    peak = abs(plain).max()
    late = slice(200, 300)
    assert abs(plain[:, late]).max() < 0.01 * peak
    assert abs(empty[:, late] - plain[:, late]).max() < 0.002 * peak


@pytest.mark.integration
def test_default_subgrid_is_stable_on_cells_that_are_not_cubes(tmp_path):
    """A pulse must keep decaying after it has left an empty subgrid.

    Flat cells are the hard case. A filter whose weights depend on the cell shape
    kept static fields exact here but amplified the shortest waves, and the field
    was above the pulse by step 560.
    """
    dx, dz = 0.003, 0.00075

    def at(i, j, k):
        return (i * dx, j * dx, k * dz)

    scene = gprMax.Scene()
    for obj in (
        gprMax.Domain(p1=at(18, 18, 18)),
        gprMax.Discretisation(p1=(dx, dx, dz)),
        gprMax.TimeWindow(iterations=600),
        gprMax.PMLThickness(thickness=4),
        gprMax.OMPThreads(n=1),
        gprMax.Waveform(wave_type="ricker", amp=1, freq=4e9, id="pulse"),
        gprMax.HertzianDipole(polarisation="z", p1=at(4, 9, 8), waveform_id="pulse"),
        gprMax.Rx(p1=at(13, 9, 9)),
        gprMax.SubGridHSG(p1=at(8, 8, 8), p2=at(10, 10, 10), ratio=5, id="empty"),
    ):
        scene.add(obj)
    path = tmp_path / "flat"
    gprMax.run(scenes=[scene], outputfile=path, subgrid=True, hide_progress_bars=True, log_level=40)
    with h5py.File(path.with_suffix(".h5")) as output:
        size = np.sqrt(sum(output[f"rxs/rx1/E{axis}"][()] ** 2 for axis in AXES))
    assert size[-50:].max() < 0.15 * size[:400].max()
