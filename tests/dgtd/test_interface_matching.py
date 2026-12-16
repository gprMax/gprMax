"""Check automatic selection, the six-face assembly and real CPU/CUDA updates."""

import inspect
from importlib.util import find_spec
from itertools import combinations, permutations

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.matching import SPATIAL

DX = 0.003


@pytest.mark.unit
@pytest.mark.parametrize("bad", [True, None, "", "whitney", "three-row", 1])
def test_interface_profile_is_keyword_only(bad):
    parameter = inspect.signature(g.SubGridDGTD).parameters["interface_matching"]
    assert parameter.kind == inspect.Parameter.KEYWORD_ONLY and parameter.default == "auto"
    with pytest.raises(ValueError, match="interface_matching"):
        g.SubGridDGTD(interface_matching=bad)
    with pytest.raises(TypeError):
        g.DGTDDomain(interface_matching="spatial-only")


@pytest.mark.unit
@pytest.mark.parametrize("matching", ["auto", "none", "spatial-only"])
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


def _auto_scene(monkeypatch, factor, er, integrator, options, moving=False):
    monkeypatch.setattr("gprMax.dgtd.runtime.read_mesh", lambda *args, **kwargs: _mesh())
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(14 * DX,) * 3),
        g.Discretisation(p1=(DX,) * 3),
        g.TimeStepStabilityFactor(f=factor),
        g.OMPThreads(n=1),
        g.PMLThickness(thickness=0),
        g.TimeWindow(iterations=64),
        g.Material(id="background", er=er, mr=1, se=0, sm=0),
        g.Box(p1=(0.0,) * 3, p2=(14 * DX,) * 3, material_id="background"),
        g.Waveform(id="wave", wave_type="ricker", amp=1, freq=8e9 / np.sqrt(er)),
        g.HertzianDipole(
            p1=(2 * DX, (4 if moving else 6) * DX, 5 * DX), polarisation="z", waveform_id="wave"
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
            matched = profiles[-1] == "spatial-only"
            assert ("yee_storage" in dg) == matched
            assert ("interface_corrected_e" in dg.attrs) == matched
            assert np.isfinite(h["rxs/rx1/Ez"][:]).all()
    assert profiles == ["spatial-only", "none", "spatial-only"]
    assert len(hashes) == 1


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "factor,er,integrator,expected",
    [
        (1, 1, "verlet", "spatial-only"),
        (0.9, 1, "verlet", "none"),
        (1, 4, "verlet", "none"),
        (1, 1, "lts-verlet", "none"),
    ],
)
def test_automatic_matching_matches_explicit_fields(
    tmp_path, monkeypatch, request, backend, factor, er, integrator, expected
):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    records = []
    for label, options in (("default", {}), ("explicit", {"interface_matching": expected})):
        scene = _auto_scene(monkeypatch, factor, er, integrator, options)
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
            assert ("yee_storage" in dg) == (expected != "none")
            if expected != "none":
                np.testing.assert_array_equal(dg["yee_storage/rows"][:], SPATIAL)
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
def test_three_row_rejects_local_clock():
    region = g.SubGridDGTD((0.01,) * 3, (0.02,) * 3, interface_matching="spatial-only")
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(g.DGTDSolver(time_integrator="lts-verlet"))
    with pytest.raises(ValueError, match="uniform Verlet"):
        region.make_spec()


@pytest.mark.unit
@pytest.mark.parametrize("widths", [(1, 1, 1), (2, 3, 5), (6, 4, 3)])
@pytest.mark.parametrize("magnetic", [False, True])
def test_exterior_storage_by_incident_cell_quadrature(widths, magnetic):
    """Enumerate every edge and face of exterior cells, including concave dual volumes."""
    from itertools import product

    from gprMax.dgtd.yee_storage import Storage

    lo = (3, 4, 3)
    hi = tuple(x + w for x, w in zip(lo, widths))
    shape = tuple(x + 4 for x in hi)
    storage = Storage(lo, hi, shape, magnetic)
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
        for c in range(3):
            for offset in offsets[c]:
                point = tuple(x + dx for x, dx in zip(cell, offset))
                rate = 1.0
                if len(outside) == 1:
                    # Use half-cell coordinates so that j handles both staggerings.
                    x2 = 2 * point[d] + int((c == d) != magnetic)
                    j = min(abs(x2 - 2 * lo[d]), abs(x2 - 2 * hi[d])) // 2
                    if j < 3:
                        ce, mh, rh, be = SPATIAL[j]
                        f = 0.5 if j == 0 else 1.0
                        if magnetic:
                            rate = f / rh if c == d else mh
                        else:
                            rate = 1 / be if c == d else ce / f
                fraction[(c, *point)] += part
                mass[(c, *point)] += part * rate
    np.testing.assert_array_equal(storage.ids, np.flatnonzero(mass != fraction))
    np.testing.assert_array_equal(storage.fraction, fraction.ravel()[storage.ids])
    np.testing.assert_allclose(storage.mass, mass.ravel()[storage.ids], rtol=2e-15, atol=0)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_matched_cavity_conserves_modified_energy(tmp_path):
    from testing.dgtd.subgrid_stability.run_dgtd import run

    report = run(tmp_path, 2, 160, 5, host_courant=1.0, interface_matching="auto")
    assert report["interface_matching"] == "spatial-only"
    assert report["outcome"] == "completed"
    samples = np.genfromtxt(tmp_path / "dgtd_subgrid_p2.csv", names=True, delimiter=",")
    energy = samples["modified_energy_J"][samples["time_s"] > 1.1 * report["source_stop_s"]]
    assert energy.size > 10 and energy[0] > 0
    np.testing.assert_allclose(energy / energy[0], 1.0, rtol=1e-12)


@pytest.mark.unit
def test_spatial_courant_warning(monkeypatch):
    """Exercise the warning boundary without changing any simulation time step."""
    from unittest.mock import Mock

    from gprMax import model

    warning = Mock()
    monkeypatch.setattr(model.logger, "warning", warning)
    for profile, factor in (("none", 0.5), ("auto", 0.5), ("spatial-only", 1.0)):
        model._warn_spatial_courant(profile, factor)
    warning.assert_not_called()
    model._warn_spatial_courant("spatial-only", 0.5)
    warning.assert_called_once()
    text = warning.call_args.args[0]
    assert "half Courant" in text and "full Courant" in text
