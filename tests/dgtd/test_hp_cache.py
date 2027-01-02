"""Pilot-only reuse on distinct hp solves, including safe invalidation."""

from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.bulk import BulkMedia
from gprMax.dgtd.hp_cache import evolve_pilot
from gprMax.dgtd.refinement import Pilot
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import DispersiveMaterial
from testing.dgtd.hp_refinement.controls import with_orders
from testing.dgtd.hp_refinement.volume.run import cube
from tests.dgtd.test_hp_coupled import _run
from tests.dgtd.test_mesh_refinement import requires_gmsh, run, scene_for
from tests.dgtd.test_standalone2d import _scene


@pytest.mark.parametrize(
    "options",
    [
        {"pilot_cache": ""},
        {"pilot_cache": True},
        {"pilot_group": "survey"},
        {"pilot_cache": "cache", "pilot_group": " "},
        {"pilot_cache": "cache", "orders": [1, 2]},
        {"pilot_cache": "cache", "pilot": False},
    ],
)
def test_invalid_cache_controls(options):
    with pytest.raises(ValueError, match="pilot_cache|pilot_group"):
        _DegreePolicy(**options)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    op = cube(1, 2)
    op.spec.precision, op.spec.time_integrator = "native", "rk4"
    op.spec.mode, op.spec.interface_matching = None, "none"
    medium = SimpleNamespace(dt=op.dt_limit, waveforms=[])
    source = g.HertzianDipole((0.1, 0.2, 0.3), "z", "pulse")
    policy = _DegreePolicy(selector="cost", pilot_cache=tmp_path)
    sim = SimpleNamespace(general={"solver": "cpu"}, dtypes={"float_or_double": np.float64})
    monkeypatch.setattr(config, "sim_config", sim)
    return op, medium, source, policy


def _evaluate(op, medium, source, policy, *extra, steps=3):
    pilot = Pilot(SimpleNamespace(hp=policy, indicator="auto"), op, steps, medium.dt)

    def advance():
        state = np.random.default_rng(12).normal(size=(op.k, op.n, 6))
        for i in range(steps):
            pilot.sample((i + 1) * state, i)

    return evolve_pilot(pilot, medium, [source, *extra], steps, advance)


def test_reuse_only_indicator_energies(setup):
    op, medium, source, policy = setup
    first = _evaluate(*setup)
    assert not first.cache_report["pilot_cache_hit"]
    receiver = g.Rx((0.5, 0.1, 0.2), outputs=["Ez"])
    second = _evaluate(op, medium, source, replace(policy, refine_fraction=0.8), receiver)
    assert second.cache_report["pilot_cache_hit"]
    assert second.cache_report["pilot_cache_same_excitation"]
    assert second.cache_report["pilot_advance_seconds"] == 0
    assert second.cache_report["pilot_saved_seconds"] == first.cache_report["pilot_advance_seconds"]
    assert first.count == second.count == 3
    for key in ("total", "jump", "tail"):
        np.testing.assert_array_equal(getattr(first.sensor, key), getattr(second.sensor, key))
    assert first.marks(1)[0].size > second.marks(0.1)[0].size
    np.testing.assert_array_equal(first.indicators.residual, second.indicators.residual)


def test_exact_cache_keys_include_mutable_inputs(setup):
    op, medium, source, policy = setup
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    assert not _evaluate(*setup, steps=4).cache_report["pilot_cache_hit"]
    source.point = (0.2, 0.2, 0.3)
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    source._dgtd_scale = 0.2
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    table = SimpleNamespace(x=np.arange(5), y=np.ones(5))
    medium.waveforms = [SimpleNamespace(type="user", ID="pulse", amp=1, userfunc=table)]
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    table.y[3] = 4
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    assert _evaluate(*setup).cache_report["pilot_cache_hit"]


def test_feed_radius_changes_the_pilot_on_a_fixed_mesh(setup):
    op, medium, source, policy = setup
    line = g.TransmissionLine(p1=(0.1, 0.2, 0.3), p2=(0.5, 0.2, 0.3), waveform_id="pulse", resistance=50)
    for radius in (0.1, 0.08):
        op.spec.terminal_columns = ((line.point, line.p2, radius, 0.15),)
        assert not _evaluate(*setup, line).cache_report["pilot_cache_hit"]
        assert _evaluate(*setup, line).cache_report["pilot_cache_hit"]


def test_shared_excitation_still_keys_physics_and_clock(setup):
    op, medium, source, policy = setup
    group = replace(policy, pilot_group="array")
    assert not _evaluate(op, medium, source, group).cache_report["pilot_cache_hit"]
    source.point = (0.2, 0.4, 0.6)
    result = _evaluate(op, medium, source, group)
    assert result.cache_report["pilot_cache_hit"]
    assert not result.cache_report["pilot_cache_same_excitation"]
    for prop in (op.bulk.inverse_by_group, op.plus):
        prop.flat[0] += 1
        assert not _evaluate(op, medium, source, group).cache_report["pilot_cache_hit"]
    op.mesh_hash = "new mesh"
    assert not _evaluate(op, medium, source, group).cache_report["pilot_cache_hit"]
    medium.dt *= 0.5
    assert not _evaluate(op, medium, source, group).cache_report["pilot_cache_hit"]
    assert not _evaluate(op, medium, source, replace(group, pilot_group="two")).cache_report[
        "pilot_cache_hit"
    ]
    config.sim_config.general["solver"] = "cuda"
    assert not _evaluate(op, medium, source, group).cache_report["pilot_cache_hit"]


def test_conductivity_pole_and_load_invalidation_at_fixed_dt(setup):
    op, medium, source, policy = setup
    grouped = replace(policy, pilot_group="array")
    mesh = dict(tet_names=["sample"], tet_group=np.zeros(op.k, dtype=int))
    material = DispersiveMaterial(0, "sample")
    material.type, material.poles, material.deltaer = "debye", 1, [1.1]
    for loss, relaxation, load in (
        (0.1, 1e-10, 50),
        (0.2, 1e-10, 50),
        (0.2, 2e-10, 50),
        (0.2, 2e-10, 75),
    ):
        material.se, material.tau = loss, [relaxation]
        op.bulk = BulkMedia(mesh, op.spec, [material], 1.0, 1.0)
        gap = g.VoltageSource((0.1, 0.2, 0.3), "z", load, "pulse", id="gap")
        args = (op, medium, source, grouped, gap)
        assert not _evaluate(*args).cache_report["pilot_cache_hit"]
        assert _evaluate(*args).cache_report["pilot_cache_hit"]


def test_malformed_entries_are_regenerated(setup, tmp_path):
    _evaluate(*setup)
    (path,) = tmp_path.glob("*.npz")
    path.write_bytes(b"incomplete")
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    assert _evaluate(*setup).cache_report["pilot_cache_hit"]
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["energies"][0, 0] = np.nan
    np.savez(path, **arrays)
    assert not _evaluate(*setup).cache_report["pilot_cache_hit"]
    assert _evaluate(*setup).cache_report["pilot_cache_hit"]


def test_nonserializable_waveform_bypasses_cache(setup, tmp_path):
    setup[1].waveforms = [SimpleNamespace(type="user", userfunc=lambda t: t)]
    pilot = _evaluate(*setup)
    assert pilot.count == 3 and "pilot_cache_bypass" in pilot.cache_report
    assert not list(tmp_path.glob("*.npz"))


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("dimension", [2, 3])
def test_cached_remesh_and_production_replay(tmp_path, dimension):
    mesh = g.DGTDMeshRefinement(max_work_ratio=12, target_size=0.0011 if dimension == 3 else 0.009)
    hp = _DegreePolicy(selector="cost", pilot_cache=tmp_path / "cache")
    for i in range(2):
        if dimension == 2:
            scene = _scene("TM", "z", refine=mesh)
            scene.add(g.OMPThreads(n=2))
        else:
            scene = scene_for(mesh, method="rk4")
        region = scene.dgtd_domain
        region.solver = with_orders(region.solver, hp_refinement=hp)
        with h5py.File(run(scene, tmp_path / f"repeat{i}")) as f:
            group = f["dgtd"]
            step = group["mesh_refinement/pass_1"]
            assert step.attrs["pilot_cache_hit"] == bool(i)
            assert step.attrs["pilot_seconds"] >= step.attrs["pilot_advance_seconds"]
            assert step.attrs["accepted"]
            values = [
                step["hp_residual"][:],
                step["marked_centers"][:],
                group["hp/orders"][:],
                f["rxs/rx1/Ez"][:],
                group["final_fields"][:],
            ]
            if i == 0:
                first = values
            else:
                for expected, actual in zip(first, values):
                    np.testing.assert_array_equal(actual, expected)


@requires_gmsh
@pytest.mark.integration
def test_coupled_cache_rebuilds_fresh_field(tmp_path):
    hp = _DegreePolicy(selector="cost", pilot_cache=tmp_path / "cache")
    first = _run(tmp_path / "a", "TM", "lts-verlet", hp=hp)
    second = _run(tmp_path / "b", "TM", "lts-verlet", hp=hp)
    np.testing.assert_array_equal(first, second)
    with h5py.File(tmp_path / "b.h5") as f:
        assert f["dgtd/mesh_refinement/pass_1"].attrs["pilot_cache_hit"]


def test_coupled_pilot_tracks_yee_volume_support(setup):
    from gprMax.dgtd.hp_cache import _keys

    op, medium, source, policy = setup
    sim = config.sim_config
    sim.get_scene = lambda: SimpleNamespace(subgrid_objects=[])
    sim.study = None
    medium.dl = medium.ID = medium.updatecoeffsE = medium.updatecoeffsH = 1
    medium.pmls = {"thickness": 0, "formulation": "HORIPML"}
    medium.srcsteps = np.zeros(3)
    medium.dgtd_geometry = SimpleNamespace(dt=medium.dt, strides=None)
    volume = SimpleNamespace(polarisation="z", volume={"edges": np.array([[1, 1, 1]])})
    medium.voltagesources = [volume]
    pilot = Pilot(SimpleNamespace(hp=policy, indicator="auto"), op, 3, medium.dt)
    key, _ = _keys(pilot, medium, [source], 3, True)
    volume.volume["edges"][0, 0] += 1
    assert _keys(pilot, medium, [source], 3, True)[0] != key
