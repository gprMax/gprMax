"""Prevent mixing solver configurations when regenerating the public comparisons."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest

pytest.importorskip("pandas", reason="validation plot scripts require pandas")

from testing.dgtd.subgrid_pec_sphere import plot as sphere
from testing.dgtd.subgrid_stability import plot as cavity


@pytest.mark.unit
@pytest.mark.parametrize(
    "method,settings",
    [("direct", dict(interface_flux="alternating", interface_time="held")),
     ("huygens", dict(huygens_filter=False, local_absorber="upml", is_os_sep=2))],
)
def test_sphere_rejects_other_interface_settings(tmp_path, monkeypatch, method, settings):
    monkeypatch.setattr(sphere, "METHODS", {method: method})
    with h5py.File(tmp_path / f"{method}_p2.h5", "w") as h:
        h.create_group("dgtd").attrs.update(coupling=method, order=2, time_integrator="rk4", **settings)
    with pytest.raises(ValueError, match="benchmark configuration"):
        sphere.extract(tmp_path, 2)


@pytest.mark.unit
def test_cavity_rejects_absorber_off_control(tmp_path, monkeypatch):
    monkeypatch.setattr(cavity, "CASES", {"huygens": ("case.json", "huygens", False)})
    report = dict(method="huygens", order=2, host_courant=1.0, dielectric_inclusion=False,
                  huygens_filter=True, absorber="diagnostic_off", local_absorber="none",
                  is_os_sep=2, outcome="growth threshold exceeded")
    (tmp_path / "case.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="benchmark configuration"):
        cavity.collect(tmp_path)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_absorber_control_retains_mesh_and_clocks(tmp_path):
    from testing.dgtd.subgrid_stability.run_dgtd import run

    # Continue past the 0.4 ns pulse so the scattered field reaches the graded layer.
    settings = dict(output=tmp_path, method="huygens", order=2, steps=96, interval=8)
    enabled = run(**settings)
    control = run(**settings, diagnostic_no_absorber=True)
    for key in ("mesh_hash", "host_dt_s", "dg_steps_per_host", "is_os_sep", "huygens_filter"):
        assert enabled[key] == control[key]
    assert enabled["outcome"] == control["outcome"] == "completed"
    for stem, policy, layer in (("huygens_p2", "auto", "graded_loss"),
                                ("huygens_p2_no_absorber", "diagnostic_off", "none")):
        with h5py.File(tmp_path / (stem + ".h5")) as h:
            assert (h["dgtd"].attrs["absorber"], h["dgtd"].attrs["local_absorber"]) == (policy, layer)

    def dg_energy(stem):
        return np.genfromtxt(tmp_path / (stem + ".csv"), delimiter=",", names=True)["dg_field_energy_J"]

    damped, undamped = dg_energy("huygens_p2"), dg_energy("huygens_p2_no_absorber")
    assert np.isfinite(damped).all() and np.isfinite(undamped).all()
    assert np.linalg.norm(undamped - damped) > 1e-4 * np.linalg.norm(undamped)
