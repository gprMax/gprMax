"""GPR terrain uses fitted interfaces and reproducible physical-space mixing."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def scene(planar, *, seed=42, grass=False, rough=True, mixture="list"):
    extent = np.inf if planar else 0.1
    region = g.DGTDDomain((0, 0, 0), (0.1, 0.1, extent))
    region.add(g.DGTDSolver(field_order=1))
    region.add(
        g.DGTDMesh(
            max_frequency=1e9, terrain_intervals=4, max_size=0.015, min_size=0.001,
            curvature_points=8,
        )
    )
    for i in range(3):
        region.add(g.Material(id=f"m{i}", er=2 + i, se=0, mr=1, sm=0))
    if mixture == "list":
        region.add(g.MaterialList(id="soil", list_of_materials=["m0", "m1", "m2"]))
    elif mixture == "range":
        region.add(
            g.MaterialRange(
                id="soil",
                er_lower=2,
                er_upper=4,
                sigma_lower=0,
                sigma_upper=0.01,
                mr_lower=1,
                mr_upper=1,
                ro_lower=0,
                ro_upper=0,
            )
        )
    elif mixture == "peplinski":
        region.add(
            g.SoilPeplinski(
                id="soil",
                sand_fraction=0.5,
                clay_fraction=0.2,
                bulk_density=1.5,
                sand_density=2.66,
                water_fraction_lower=0.05,
                water_fraction_upper=0.2,
            )
        )
    elif mixture == "crim":
        region.add(g.AddDebyeDispersion(poles=1, er_delta=[10.0], tau=[9e-12], material_ids=["m2"]))
        region.add(
            g.MaterialCrim(
                id="soil",
                matrix_id="m0",
                matrix_fraction=0.5,
                dispersive_id="m2",
                fraction_lower=0.1,
                fraction_upper=0.3,
                f_min=1e8,
                f_max=3e9,
                a=0.5,
            )
        )
    region.add(
        g.FractalBox(
            p1=(0, 0, 0),
            p2=(0.1, 0.05, extent),
            id="dirt",
            mixing_model_id="soil",
            n_materials=3,
            weighting=(1, 1, 1),
            frac_dim=1.5,
            seed=seed,
        )
    )
    face = dict(p1=(0, 0.05, 0), p2=(0.1, 0.05, extent), fractal_box_id="dirt")
    if rough:
        region.add(
            g.AddSurfaceRoughness(
                **face, weighting=(1, 1), limits=(0.044, 0.057), frac_dim=1.5, seed=seed
            )
        )
        region.add(g.AddSurfaceWater(**face, depth=0.051))
    if grass:
        region.add(g.AddGrass(**face, limits=(0.064, 0.069), frac_dim=1.5, seed=seed, n_blades=2))
    s = g.Scene()
    s.add(region)
    s.add(g.OMPThreads(1))
    s.add(g.TimeWindow(iterations=6))
    s.add(g.Waveform(id="w", wave_type="impulse", amp=1, freq=1e9))
    point = (0.025, 0.023, 0 if planar else 0.033)
    s.add(g.HertzianDipole(p1=point, polarisation="z", waveform_id="w"))
    s.add(g.Rx(p1=point, outputs=["Ez"]))
    return s


def run(path, model):
    g.run(scenes=[model], outputfile=path, log_level=40, hide_progress_bars=True)
    with h5py.File(path.with_suffix(".h5")) as f:
        fields = f["rxs/rx1/Ez"][:]
        assert np.isfinite(fields).all() and np.any(fields)
        return json.loads(f["dgtd"].attrs["materials"]), f["dgtd"].attrs["mesh_sha256"]


@pytest.mark.parametrize("planar", [True, False])
def test_mesh_soil_water_grass(tmp_path, planar):
    materials, _ = run(tmp_path / "ground", scene(planar, grass=True))
    assert set(materials.values()) == {"free_space", "water", "grass", "m0", "m1", "m2"}
    with h5py.File(tmp_path / "ground.h5") as f:
        mesh = f["dgtd"]
        name = "tri" if planar else "tet"
        labels = mesh[name + "_names"].asstr()[:][mesh[name + "_group"][:]]
        cells = mesh[name][:][labels == "grass"]
        y = mesh["vertices"][:, 1][cells]
        assert 0.064 <= y.max() <= 0.069
        assert y.min() < 0.057


@pytest.mark.parametrize("mixture", ["range", "peplinski", "crim"])
def test_material_bins(tmp_path, mixture):
    materials, _ = run(tmp_path / "mixed", scene(True, mixture=mixture, rough=False))
    assert len(materials) == 4


def test_repeated_seed(tmp_path):
    hashes = [
        run(tmp_path / f"m{i}", scene(True, seed=seed))[1] for i, seed in enumerate((19, 21, 19))
    ]
    assert hashes[0] == hashes[2] != hashes[1]


def test_bad_seed():
    with pytest.raises(ValueError, match="nonnegative seed"):
        scene(True, seed=-1).dgtd_domain.make_spec(mode="TM")


@pytest.mark.parametrize("planar", [True, False])
def test_terrain_preview_preserves_named_groups(tmp_path, planar):
    from gprMax.dgtd.operator import read_mesh

    path = tmp_path / "terrain"
    model = scene(planar, rough=False)
    g.run(
        scenes=[model], geometry_only=True, outputfile=path, hide_progress_bars=True, log_level=40
    )
    imported = g.DGTDDomain((0, 0, 0), model.dgtd_domain.p2)
    imported.add(g.GmshGeometry(path.with_suffix(".dgtd.msh")))
    imported.add(g.DGTDMesh(preset=None))
    mesh = read_mesh(imported.make_spec())
    labels = set(mesh.tri_group) if planar else set(mesh["tet_names"])
    assert labels == {"free_space", "m0", "m1", "m2"}


@pytest.mark.parametrize("planar", [True, False])
def test_shared_material_tags(tmp_path, planar):
    model = scene(planar, rough=False)
    region = model.dgtd_domain
    height = np.inf if planar else 0.04
    for x, name in ((0.01, "left"), (0.06, "right")):
        region.add(g.Box(p1=(x, 0.06, 0), p2=(x + 0.02, 0.08, height), material_id="m1", tag=name))
    path = tmp_path / "tagged"
    run(path, model)
    with h5py.File(path.with_suffix(".h5")) as f:
        mesh = f["dgtd"]
        if planar:
            tags = mesh["tri_tag_names"].asstr()[:][mesh["tri_tag"][:]]
            labels = mesh["tri_names"].asstr()[:][mesh["tri_group"][:]]
            for name in ("left", "right"):
                assert np.any(tags == name) and np.all(labels[tags == name] == "m1")
        else:
            labels = json.loads(mesh.attrs["materials"])
            assert labels["left"] == labels["right"] == "m1"
            assert {"left", "right"} <= set(mesh["tet_names"].asstr()[:])
