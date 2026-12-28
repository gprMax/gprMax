"""Check automatic selection, the six-face assembly and real CPU/CUDA updates."""

import inspect
from importlib.util import find_spec
from itertools import combinations, permutations

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import BROADBAND_PROFILES
from gprMax.dgtd.matching import (
    BROADBAND,
    EDGE,
    EDGE_TRANSVERSE,
    PERIMETER,
    SPATIAL,
    TRANSVERSE,
    transverse_transform,
)

DX = 0.003


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, None, "", "whitney", "three-row", "spatial-only", "broadband-edge", "broadband-aperture", 1])
def test_interface_profile_is_keyword_only(bad):
    parameter = inspect.signature(g.SubGridDGTD).parameters["interface_matching"]
    assert parameter.kind == inspect.Parameter.KEYWORD_ONLY and parameter.default == "auto"
    with pytest.raises(ValueError, match="interface_matching"):
        g.SubGridDGTD(interface_matching=bad)
    with pytest.raises(TypeError):
        g.DGTDDomain(interface_matching="compact")


@pytest.mark.unit
@pytest.mark.parametrize("matching", ["auto", "none", "compact", *BROADBAND_PROFILES])
@pytest.mark.parametrize("aligned", [False, True])
def test_matching_and_triangulation_are_independent(matching, aligned):
    region = g.SubGridDGTD((0.01,) * 3, (0.02,) * 3, interface_matching=matching)
    region.add(g.DGTDMesh(max_frequency=3e9, match_yee=aligned))
    spec = region.make_spec()
    assert spec.interface_matching == matching and spec.match_yee is aligned


def _mesh():
    """Divide each of eight host cells into six tetrahedra."""
    offsets = np.array(
        [
            np.vstack((np.zeros(3, dtype=int), np.eye(3, dtype=int)[list(order)].cumsum(0)))
            for order in permutations(range(3))
        ]
    )
    shape = np.array([2, 2, 2])
    xyz = np.indices(shape + 1).reshape(3, -1).T
    cubes = np.indices(shape).reshape(3, -1).T
    tet = np.ravel_multi_index(
        np.moveaxis((cubes[:, None, None, :] + offsets).reshape(-1, 4, 3), -1, 0), shape + 1
    )
    facets = np.concatenate([tet[:, f] for f in combinations(range(4), 3)])
    faces, counts = np.unique(np.sort(facets, axis=1), axis=0, return_counts=True)
    outer = faces[counts == 1]
    return dict(
        vertices=(6 + xyz) * DX,
        tet=tet,
        tet_names=np.array(["background"]),
        tet_group=np.zeros(len(tet), int),
        tri=outer,
        tri_names=np.array(["yee"]),
        tri_group=np.zeros(len(outer), int),
        gmsh_version="explicit Cartesian array",
    )


def _auto_scene(
    monkeypatch, factor, er, integrator, options, moving=False, source_x=2, *, se=0, sm=0
):
    monkeypatch.setattr("gprMax.dgtd.require_gmsh", lambda: None)
    monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: _mesh())
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(14 * DX,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeStepStabilityFactor(f=factor),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=64),
        g.Material(id="background", er=er, mr=1, se=se, sm=sm),
        g.Box(p1=(0.0,) * 3, p2=(14 * DX,) * 3, material_id="background"),
        g.Waveform(id="wave", wave_type="ricker", amp=1, freq=8e9 / np.sqrt(er)),
        g.HertzianDipole(
            p1=(source_x * DX, (4 if moving else 6) * DX, 5 * DX), polarisation="z", waveform_id="wave"
        ),
        g.Rx(id="probe", p1=(10 * DX, 7 * DX, 7 * DX), outputs=("Ez", "Hy")),
    ):
        scene.add(obj)
    region = g.SubGridDGTD((6 * DX,) * 3, (8 * DX,) * 3, **options)
    region.add(g.DGTDMesh("coarser", max_frequency=8e9))
    region.add(g.DGTDSolver(field_order=2, time_integrator=integrator))
    scene.add(region)
    if moving:
        scene.add(g.SrcSteps(p1=(5 * DX, 0, 0)))
    return scene


def _lossy_trace(tmp_path, monkeypatch, integrator, er, se, sm, gpu=None):
    scene = _auto_scene(monkeypatch, 1, er, integrator, {}, se=se, sm=sm)
    name = "cuda" if gpu else "cpu"
    g.run(
        scenes=[scene],
        outputfile=tmp_path / name,
        cpu_precision="double",
        gpu_precision="double",
        gpu=gpu,
        hide_progress_bars=True,
    )
    with h5py.File(tmp_path / (name + ".h5")) as h:
        a = h["dgtd"].attrs
        assert h.attrs["dt"] == pytest.approx(DX / (np.sqrt(3) * g.config.c), abs=0, rel=1e-12)
        assert a["interface_matching"] == "none"
        assert "No validated conductive profile" in a["interface_matching_reason"]
        assert a["yee_electric_loss_rate"] == pytest.approx(se / (g.config.e0 * er))
        assert a["yee_magnetic_loss_rate"] == pytest.approx(sm / g.config.m0)
        np.testing.assert_allclose(h["dgtd/volume_properties"][0], [er, se, 1, sm])
        traces = np.stack([h["rxs/rx1/" + name][:] for name in ("Ez", "Hy")])
        assert np.isfinite(traces).all() and np.all(np.linalg.norm(traces, axis=1) > 0)
        return traces


@pytest.mark.integration
@pytest.mark.parametrize(
    "integrator,er,se,sm",
    [("verlet", 1, 0.02, 0), ("lts-verlet", 4, 0, 1000), ("lts-verlet", 4, 0.05, 1000)],
)
def test_homogeneous_lossy_subgrid(tmp_path, monkeypatch, integrator, er, se, sm):
    _lossy_trace(tmp_path, monkeypatch, integrator, er, se, sm)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("integrator,sm", [("verlet", 0), ("lts-verlet", 1000)])
def test_homogeneous_lossy_subgrid_cuda(tmp_path, monkeypatch, gpu_device, integrator, sm):
    args = (tmp_path, monkeypatch, integrator, 4, 0.05, sm)
    cpu = _lossy_trace(*args)
    cuda = _lossy_trace(*args, gpu=[gpu_device])
    for actual, expected in zip(cuda, cpu):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11 * np.max(abs(expected)))


@pytest.mark.integration
def test_automatic_matching_rebinds_on_fixed_mesh(tmp_path, monkeypatch):
    # Only the middle source position intersects the optional exterior layers.
    scene = _auto_scene(monkeypatch, 1, 1, "verlet", {}, moving=True)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "shot",
        n=3,
        geometry_fixed=True,
        cpu_precision="double",
        hide_progress_bars=True,
    )
    profiles, hashes = [], set()
    for path in sorted(tmp_path.glob("shot*.h5")):
        with h5py.File(path) as h:
            dg = h["dgtd"]
            profiles.append(dg.attrs["interface_matching"])
            hashes.add(dg.attrs["mesh_sha256"])
            matched = profiles[-1] == "compact"
            assert ("yee_storage" in dg) == matched
            assert ("interface_corrected_e" in dg.attrs) == matched
            assert np.isfinite(h["rxs/rx1/Ez"][:]).all()
    assert profiles == ["compact", "none", "compact"]
    assert len(hashes) == 1


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "factor,er,integrator,source_x,expected",
    [
        (1, 1, "verlet", 1, "broadband"),
        (1, 1, "verlet", 2, "compact"),
        (0.9, 1, "verlet", 1, "none"),
        (1, 4, "verlet", 1, "none"),
        (1, 1, "lts-verlet", 1, "broadband"),
        (1, 1, "lts-verlet", 2, "compact"),
    ],
)
def test_automatic_matching_matches_explicit_fields(
    tmp_path, monkeypatch, request, backend, factor, er, integrator, source_x, expected
):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    records = []
    for label, options in (("default", {}), ("explicit", {"interface_matching": expected})):
        scene = _auto_scene(monkeypatch, factor, er, integrator, options, source_x=source_x)
        g.run(
            scenes=[scene],
            outputfile=tmp_path / label,
            cpu_precision="double",
            gpu_precision="double",
            gpu=gpu,
            hide_progress_bars=True,
        )
        with h5py.File(tmp_path / (label + ".h5")) as h:
            dg = h["dgtd"]
            a = dg.attrs
            assert a["interface_matching_requested"] == options.get("interface_matching", "auto")
            assert a["interface_matching"] == expected
            assert a["interface_matching_reason"]
            assert a["interface_matching_version"] == 1
            assert a["interface_matching_rows"] == {"none": 1, "compact": 3, "broadband": 4}[expected]
            assert a["phase_correction"] == "none"
            assert a["yee_trace"] == ("transverse-whitney" if expected == "broadband" else "whitney")
            assert ("yee_storage" in dg) == (expected != "none")
            if expected != "none":
                np.testing.assert_array_equal(dg["yee_storage/rows"][:], BROADBAND if expected == "broadband" else SPATIAL)
            records.append(
                (
                    a["mesh_sha256"],
                    a["dt"],
                    a["exchange_filter_s2"],
                    np.stack([h["rxs/rx1/" + name][:] for name in ("Ez", "Hy")]),
                )
            )
    assert records[0][:3] == records[1][:3]
    assert np.all(np.linalg.norm(records[0][-1], axis=1) > 0)
    np.testing.assert_allclose(records[0][-1], records[1][-1], rtol=1e-12, atol=1e-15)


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["compact", *BROADBAND_PROFILES])
def test_matched_profile_preserves_local_clock(profile):
    region = g.SubGridDGTD((0.01,) * 3, (0.02,) * 3, interface_matching=profile)
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(g.DGTDSolver(time_integrator="lts-verlet"))
    spec = region.make_spec()
    assert spec.time_integrator == "lts-verlet" and spec.lts_levels == 4
    assert spec.interface_matching == profile


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows,edge",
    [(SPATIAL, None), (BROADBAND, None), (BROADBAND, EDGE)],
    ids=["compact", "perimeter-control", "broadband"],
)
@pytest.mark.parametrize("widths", [(1, 1, 1), (2, 3, 5), (6, 4, 3), (8, 9, 6)])
@pytest.mark.parametrize("magnetic", [False, True])
def test_exterior_storage_by_incident_cell_quadrature(widths, magnetic, rows, edge):
    """Enumerate every edge and face of exterior cells, including concave dual volumes."""
    from itertools import product

    from gprMax.dgtd.yee_storage import Storage

    lo = (4, 5, 4)
    hi = tuple(x + w for x, w in zip(lo, widths))
    shape = tuple(x + 5 for x in hi)
    perimeter = PERIMETER if rows is BROADBAND else None
    storage = Storage(lo, hi, shape, magnetic, rows, perimeter, edge)
    fraction = np.zeros((3, *shape))
    mass = np.zeros_like(fraction)
    part = 0.5 if magnetic else 0.25
    # An E edge may be reached by four voxels. A magnetic face may be
    # reached by two. Build the weights with no face-prism clipping logic.
    offsets = [
        list(product(*(range(2) if (c == d) == magnetic else range(1) for d in range(3))))
        for c in range(3)
    ]
    for cell in np.ndindex(*(n - 1 for n in shape)):
        outside = [d for d, x in enumerate(cell) if x < lo[d] or x >= hi[d]]
        if not outside:
            continue
        d = outside[0]
        weight, corner = 1.0, 1.0
        if perimeter is not None and len(outside) == 1:
            for axis in range(3):
                if axis != d:
                    dist = min(cell[axis] - lo[axis], hi[axis] - 1 - cell[axis])
                    w = (0, 0.25, 0.75, 1)[min(3, dist)]
                    weight *= w
                    corner *= 1 - w
        border = 1 - weight - corner if edge is not None else 0
        for c in range(3):
            for offset in offsets[c]:
                point = tuple(x + dx for x, dx in zip(cell, offset))
                rate = 1.0
                if len(outside) == 1:
                    # Use half-cell coordinates so that j handles both staggerings.
                    x2 = 2 * point[d] + int((c == d) != magnetic)
                    j = min(abs(x2 - 2 * lo[d]), abs(x2 - 2 * hi[d])) // 2
                    if j < len(rows):
                        f = 0.5 if j == 0 else 1.0
                        rate = 0.0
                        for parts, table in (
                            (weight, rows), (border, edge), (1 - weight - border, perimeter)
                        ):
                            if parts:
                                ce, mh, rh, be = table[j]
                                if magnetic:
                                    rate += parts * (f / rh if c == d else mh)
                                else:
                                    rate += parts * (1 / be if c == d else ce / f)
                fraction[(c, *point)] += part
                mass[(c, *point)] += part * rate
    if perimeter is None:
        np.testing.assert_array_equal(storage.ids, np.flatnonzero(mass != fraction))
    else:
        # Unit entries in the fourth row at a crease still need clearance.
        assert np.isin(np.flatnonzero(mass != fraction), storage.ids).all()
    np.testing.assert_array_equal(storage.fraction, fraction.ravel()[storage.ids])
    np.testing.assert_allclose(storage.mass, mass.ravel()[storage.ids], rtol=2e-15, atol=0)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("profile", ["auto", "compact", *BROADBAND_PROFILES])
def test_matched_cavity_conserves_modified_energy(tmp_path, profile):
    from testing.dgtd.subgrid_stability.run_dgtd import run

    report = run(tmp_path, 2, 160, 5, host_courant=1.0, interface_matching=profile)
    assert report["interface_matching"] == ("broadband" if profile == "auto" else profile)
    if report["interface_matching"] in BROADBAND_PROFILES:
        with h5py.File(tmp_path / "dgtd_subgrid_p2.h5") as h:
            np.testing.assert_array_equal(h["dgtd/yee_storage/rows"][:], BROADBAND)
            np.testing.assert_array_equal(h["dgtd/yee_storage/perimeter_rows"][:], PERIMETER)
            np.testing.assert_array_equal(h["dgtd/yee_storage/aperture"][:], [0, 0.25, 0.75, 1])
            np.testing.assert_array_equal(h["dgtd/yee_storage/transverse"][:], TRANSVERSE)
            data = h["dgtd/yee_storage"]
            np.testing.assert_array_equal(data["edge_rows"][:], EDGE)
            np.testing.assert_array_equal(data["edge_transverse"][:], EDGE_TRANSVERSE)
            projected = profile == "broadband-phase"
            assert h["dgtd"].attrs["phase_correction"] == ("aperture" if projected else "none")
            assert ("phase_weights" in data) == projected
            if projected:
                from gprMax.dgtd.matching import APERTURE_PHASE, APERTURE_SLOPES

                np.testing.assert_array_equal(data["phase_weights"][:], APERTURE_PHASE)
                np.testing.assert_array_equal(data["aperture_slopes"][:], APERTURE_SLOPES)
                for prefix in ("E", "H"):
                    ids = data[prefix + "_lines"][:]
                    delta = data[prefix + "_additions"][:]
                    assert ids.shape[1] == 3 and np.unique(ids).size == ids.size > 0
                    groups = data[prefix + "_groups"][:]
                    modes = data[prefix + "_projection"][:]
                    assert modes.shape == ids.shape and len(groups) == len(ids)
                    assert np.isfinite(modes).all() and np.all(modes[:, 0] > 0)
                    np.testing.assert_array_equal(np.unique(groups), np.arange(len(delta)))
                    np.testing.assert_allclose(delta.sum(axis=2), 0, atol=1e-15)
                    np.testing.assert_array_equal(delta, delta.transpose(0, 2, 1))
    assert report["outcome"] == "completed"
    samples = np.genfromtxt(tmp_path / "dgtd_subgrid_p2.csv", names=True, delimiter=",")
    energy = samples["modified_energy_J"][samples["time_s"] > 1.1 * report["source_stop_s"]]
    assert energy.size > 10 and energy[0] > 0
    np.testing.assert_allclose(energy / energy[0], 1.0, rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("rows", [BROADBAND, PERIMETER, EDGE], ids=["interior", "perimeter", "edge"])
def test_broadband_planar_mass_and_band_margins(rows):
    """At q²=8, eliminate the uniform Yee tail at the slow Verlet limit 4/T²=12."""
    assert np.all(rows > 0)
    np.testing.assert_allclose(rows[:, 1:].sum(axis=0), [4.0, 3.5, 4.0], atol=1e-14, rtol=0)
    c, m, r, b = np.vstack([rows, np.ones(4)]).T
    magnetic = 12 * m - 8 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]]
    electric = 12 * c[1:] - 8 * r[1:] - 1 / m[1:] - 1 / m[:-1]
    for diagonal, off in ((magnetic, 1 / c[1:]), (electric, 1 / m[1:-1])):
        diagonal[-1] -= 1
        matrix = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
        assert np.linalg.eigvalsh(matrix)[0] > 0.025


@pytest.mark.unit
@pytest.mark.parametrize("edge_matching", [False, True])
def test_transverse_transform_symbol_and_constants(edge_matching):
    """Probe both edge staggerings, including the sign of polarization mixing."""
    tiles = [(0, 0, i, j) for i in range(12) for j in range(12)]
    edges = {
        (c, 0, i, j): k
        for k, (c, i, j) in enumerate(
            (c, i, j) for c in (1, 2) for i in range(12 + (c == 2)) for j in range(12 + (c == 1))
        )
    }
    transform = transverse_transform(edges, tiles, [0, 0, 0], [1, 12, 12], edge_matching=edge_matching)
    # A pure circulation couples orthogonal edges of the same tile.
    bottom = edges[1, 0, 6, 0]
    right = edges[2, 0, 7, 0]
    assert transform[bottom, right] == pytest.approx(EDGE_TRANSVERSE[2] if edge_matching else 0)
    assert transform[edges[1, 0, 0, 0], edges[2, 0, 1, 0]] == 0
    np.testing.assert_allclose(transform.toarray(), transform.T.toarray(), atol=1e-15)
    a, b, d = TRANSVERSE
    c, _, i, j = np.array(list(edges)).T
    basis = np.eye(2)[c - 1]
    np.testing.assert_allclose(transform @ basis, basis, atol=1e-15)
    for k in ([0.61, 0.0], [0.42, -0.57], [0.53, 0.53]):
        phase = np.exp(1j * ((np.stack((i, j), axis=1) + 0.5 * basis) @ k))
        q = 2 * np.sin(np.asarray(k) / 2)
        longitudinal = np.outer(q, q)
        symbol = (
            np.eye(2) + a * longitudinal + b * (q @ q * np.eye(2) - longitudinal)
            + d * (q[0] ** 2 - q[1] ** 2) * np.diag([1, -1])
        )
        field = phase[:, None] * basis
        interior = (i == 6) & (j == 6)
        np.testing.assert_allclose((transform @ field)[interior], field[interior] @ symbol, atol=1e-14)


@pytest.mark.unit
def test_public_profiles():
    assert g.dgtd.INTERFACE_MATCHING == (
        "auto",
        "auto-scan",
        "none",
        "compact",
        "broadband",
        "broadband-phase",
    )
