"""Check benchmark configurations and the DGTD subgrid's discrete energy diagnostic."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

pytest.importorskip("pandas", reason="validation plot scripts require pandas")

from testing.dgtd.subgrid_pec_sphere import plot as sphere
from testing.dgtd.subgrid_pec_sphere.run_dgtd import build_scene
from testing.dgtd.subgrid_stability import plot as cavity
from testing.dgtd.subgrid_stability.run_dgtd import run
from testing.validation.mie_dielectric import dielectric_sphere_bistatic_rcs


@pytest.mark.unit
def test_sphere_rejects_mismatched_integrator(tmp_path):
    with h5py.File(tmp_path / "dgtd_subgrid_p2.h5", "w") as h:
        attrs = h.create_group("dgtd").attrs
        attrs.update(cavity.SUBGRID, coupling="dgtd_subgrid")
        attrs["time_integrator"] = "rk4"
    with pytest.raises(ValueError, match="benchmark configuration"):
        sphere.extract(tmp_path, 2)


@pytest.mark.unit
@pytest.mark.parametrize("debye", [False, True])
def test_sphere_uses_dielectric_response_at_each_frequency(tmp_path, debye):
    dielectric = dict(er=4, se=0.1, mr=1, sm=0)
    if debye:
        dielectric.update(law="debye", deltaer=[2], tau=[4e-11])
    with h5py.File(tmp_path / "sphere.h5", "w") as group:
        group["tet_names"] = ["free_space", "dielectric"]
        group.attrs["constitutive_axes_xyz"] = json.dumps(
            [[dict(er=1, se=0, mr=1, sm=0)] * 3, [dielectric] * 3]
        )
        target = sphere.sphere_target(group)
    cuts = sphere.mie_cuts(target)
    for index in (0, -1):
        frequency = sphere.FREQ[index]
        relative = 4 - 0.1j / (2 * np.pi * frequency * epsilon_0)
        if debye:
            relative += 2 / (1 + 2j * np.pi * frequency * 4e-11)
        expected = dielectric_sphere_bistatic_rcs(
            frequency, sphere.RADIUS, relative, np.deg2rad(sphere.ANGLE)
        )
        np.testing.assert_allclose(cuts[index, 0], expected, rtol=1e-13, atol=0)


@pytest.mark.unit
@pytest.mark.parametrize("er, sigma", [(None, 0.1), (4, -0.1), (4, np.nan)])
def test_sphere_rejects_invalid_conductivity(er, sigma):
    with pytest.raises(ValueError, match="conductivity"):
        build_scene(dielectric=er, conductivity=sigma)


@pytest.mark.unit
def test_sphere_rejects_nonphysical_debye_pole():
    with pytest.raises(ValueError, match="Debye"):
        build_scene(dielectric=2, debye=(2, 0))


@pytest.mark.unit
@pytest.mark.parametrize("change", [{"yee_trace": "whitney"}, {"exchange_filter_s2": 1e-24}])
def test_cavity_rejects_mismatched_subgrid_settings(tmp_path, monkeypatch, change):
    monkeypatch.setattr(cavity, "CASES", {"vacuum": ("case.json",)})
    report = dict(
        cavity.SUBGRID,
        method="dgtd_subgrid",
        host_courant=0.5,
        dielectric_inclusion=False,
        pec_inclusion=False,
        host_spacing_m=0.003,
        host_cells=[20] * 3,
        source_frequency_hz=8e9,
        source_stop_s=4e-10,
        precision="double",
        **change,
    )
    (tmp_path / "case.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="benchmark configuration"):
        cavity.collect(tmp_path)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("loaded", [False, True], ids=["vacuum", "dielectric"])
@pytest.mark.parametrize("courant", [0.5, 1.0])
def test_dgtd_subgrid_preserves_source_free_modified_energy(tmp_path, loaded, courant):
    run(tmp_path, order=2, steps=500, interval=10, loaded=loaded, host_courant=courant)
    path = tmp_path / "dgtd_subgrid_p2.json"
    report = json.loads(path.read_text())
    if courant == 0.5:
        assert report["exchange_filter_s2"] == 0
        case = "loaded" if loaded else "vacuum"
        cavity.check_case(case, report, path)
    else:
        assert report["exchange_filter_s2"] > 0
        with h5py.File(path.with_suffix(".h5")) as h:
            assert h["dgtd"].attrs["exchange_filter_s2"] == report["exchange_filter_s2"]
    data = np.genfromtxt(path.with_suffix(".csv"), delimiter=",", names=True)
    assert data["dg_field_energy_J"].max() > 0
    invariant = data["modified_energy_J"][
        data["time_s"] > report["source_stop_s"] + 2 * report["host_dt_s"]
    ]
    assert len(invariant) > 10 and invariant[0] > 0
    np.testing.assert_allclose(invariant / invariant[0], 1, atol=5e-12, rtol=0)


@pytest.mark.integration
def test_yee_reference_has_no_dg_energy(tmp_path):
    report = run(tmp_path, order=None, steps=300, interval=10)
    cavity.check_case("yee", report, tmp_path / "yee.json")
    data = np.genfromtxt(tmp_path / "yee.csv", delimiter=",", names=True)
    np.testing.assert_array_equal(data["dg_field_energy_J"], 0)
    energy = data["exclusive_leapfrog_energy_J"][
        data["time_s"] > report["source_stop_s"] + 2 * report["host_dt_s"]
    ]
    np.testing.assert_allclose(energy / energy[0], 1, atol=5e-12, rtol=0)
