"""Radial feed sizing under a fixed LTS work budget."""

from dataclasses import replace
from importlib.util import find_spec
from itertools import permutations, product
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import _MeshSizing, _RegionSpec
from gprMax.dgtd.feed_refinement import refine_feeds
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import Material


def _plan(reach, *, dt=1.0, stride=8, width=1.0):
    # Unit cross section along x. The neighbour at y=0 has a long tangential
    # edge. The neighbour on the x=0 end cap must also be ignored.
    vertices = list(product((0, 2.0), (0, 1.0), (0, width)))
    vertices.extend([(1.0, -reach, 10.0), (-20.0, 0.5, 0.5)])
    gap = [[0, a, a + b, 7] for a, b, _ in permutations((1, 2, 4))]
    tets = np.asarray([*gap, [0, 1, 5, 8], [0, 1, 3, 9]])
    faces = np.concatenate([np.delete(tets, f, axis=1) for f in range(4)])
    unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    walls = unique[counts == 1]
    mesh = dict(
        vertices=np.asarray(vertices), tet=tets, tet_names=np.array(["gap", "air"]),
        tet_group=np.array([0] * 6 + [1, 1]), tri=walls, tri_names=np.array(["pec"]),
        tri_group=np.zeros(len(walls), int),
    )
    spec = _RegionSpec(
        None, order=2, materials={"gap": "air"}, solid_cad={"outer": "pec"},
        mesh_sizing=_MeshSizing(1e9), time_integrator="lts-ab3", geometry_order=1,
    )
    op = DGOperator(mesh, spec, [Material(0, "air")], {}, 1.0, 1.0)
    return SimpleNamespace(op=op, mesh=mesh, dt=dt, strides=np.full(op.k, stride))


@pytest.mark.parametrize("kind", [g.TransmissionLine, g.VoltageSource, g.NetworkTerminal])
def test_one_radial_trial_uses_real_terminal_strides(kind):
    options = (
        dict(network_id="net", id="n")
        if kind is g.NetworkTerminal
        else dict(resistance=50, waveform_id="w")
    )
    source = kind(gap="gap", polarisation="x", **options)
    base, better = _plan(1.0), _plan(0.4, stride=1)
    marks = []

    def prepare(targets):
        marks.append(targets)
        return better

    selected = refine_feeds(base, [source], prepare)
    assert selected is better and len(marks) == 1
    np.testing.assert_allclose(marks[0], [[2 / 3, 0, 2 / 3, 0.6]])
    info = selected.mesh["feed_refinement"]
    assert info["accepted"] and info["limit"] == pytest.approx(0.995276, abs=1e-6)
    assert info["base_span_ratio"] == pytest.approx(np.sqrt(np.pi))
    assert info["candidate_span_ratio"] == pytest.approx(0.4 * np.sqrt(np.pi))
    assert info["work_ratio"] == pytest.approx(8 / (6 + 2 / 8))
    assert np.all(base.strides == 8)
    assert selected.op.spec.order == base.op.spec.order


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(reach=0.4, dt=0.45), "work budget exceeded"),
        (dict(reach=0.4, width=1.1), "feed area changed"),
        (dict(reach=0.99), "insufficient improvement"),
    ],
)
def test_reject_unhelpful_remesh(options, reason):
    source = g.TransmissionLine(gap="gap", polarisation="x", resistance=50, waveform_id="w")
    base = _plan(1.0, stride=1)
    selected = refine_feeds(base, [source], lambda targets: _plan(**options))
    assert selected is base
    info = base.mesh["feed_refinement"]
    assert not info["accepted"] and info["reason"] == reason
    # The fine-step guard is independent of the aggregate work estimate.
    assert info["work_ratio"] < 2


def test_expensive_or_invalid_trial_retains_original_mesh():
    source = g.TransmissionLine(gap="gap", polarisation="x", resistance=50, waveform_id="w")
    base = _plan(1.0)
    candidate = _plan(0.4, dt=0.6, stride=1)
    assert refine_feeds(base, [source], lambda _: candidate) is base
    info = base.mesh["feed_refinement"]
    assert info["work_ratio"] > 2 and base.dt / candidate.dt < 2

    def invalid(_):
        raise ValueError("inverted tetrahedron")

    assert refine_feeds(base, [source], invalid) is base
    assert "inverted tetrahedron" in base.mesh["feed_refinement"]["reason"]


def test_no_trial_for_resolved_fixed_and_imported_meshes(tmp_path):
    source = g.VoltageSource(gap="gap", polarisation="x", resistance=50, waveform_id="w")
    path = tmp_path / "fixed.msh"
    path.touch()
    for settings in (
        dict(time_integrator="ab3"),
        dict(lts_levels=1),
        dict(hp_refinement=_DegreePolicy(orders=(2,) * 8)),
        dict(solid_cad=None, geometry=path),
        dict(solid_cad={"step": {}}),
        dict(mesh_sizing=None),
        dict(mesh_sizing=_MeshSizing(1e9, growth_rate=1.0)),
        dict(mesh_sizing=_MeshSizing(1e9, min_size=0.8, max_size=0.8)),
        {},
    ):
        base = _plan(1.0 if settings else 0.3)
        base.op.spec = replace(base.op.spec, **settings)
        assert refine_feeds(base, [source], lambda _: pytest.fail("unexpected remesh")) is base
    assert base.mesh["feed_refinement"]["reason"] == "resolved"


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_two_point_trial_and_fixed_mesh_output(tmp_path):
    for enabled in (False, True):
        scene = g.Scene()
        box = g.DGTDDomain((-0.005,) * 3, (0.005,) * 3)
        box.add(g.DGTDMesh("coarse", max_frequency=3e9, geometry_order=1, feed_refinement=enabled))
        box.add(g.DGTDSolver(field_order=2, convergence=g.Convergence(frequencies=(3e9,))))
        box.add(g.TimeWindow(iterations=8))
        box.add(g.Waveform(wave_type="gaussian", amp=1, freq=3e9, id="w"))
        box.add(g.TransmissionLine(p1=(0, 0, 0.001), p2=(0, 0, -0.001), resistance=50, waveform_id="w"))
        scene.add(box)
        scene.add(g.OMPThreads(n=1))
        path = tmp_path / str(enabled)
        g.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40)
        with h5py.File(path.with_suffix(".h5")) as h:
            mesh, line = h["dgtd"], h["tls/tl1"]
            assert mesh.attrs["order"] == 2
            if not enabled:
                assert "feed_refinement" not in mesh
                base_area = line.attrs["FeedArea"]
                base_radius = line.attrs["FeedRadius"]
                continue
            assert line.attrs["FeedArea"] == pytest.approx(base_area)
            report = mesh["feed_refinement"].attrs
            # Enabling automatic sizing grades the initial line support before
            # the optional second mesh is compared against that graded base.
            assert line.attrs["FeedRadius"] == pytest.approx(base_radius)
            assert report["base_tetrahedra"] > 0
            if report["accepted"]:
                assert report["candidate_span_ratio"] < report["base_span_ratio"]
                assert report["work_ratio"] <= 2 and report["base_dt"] <= 2 * report["candidate_dt"]
                assert mesh.attrs["tetrahedra"] == report["candidate_tetrahedra"]
            else:
                assert mesh.attrs["tetrahedra"] == report["base_tetrahedra"]
