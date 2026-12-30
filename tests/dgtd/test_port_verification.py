"""Modal refinement, open-guide confinement and false-box-mode checks."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest
from scipy.constants import c
from scipy.optimize import brentq

import gprMax as g
from gprMax.dgtd.mode_output import export_port_fields
from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide


def test_vector_full_verification(tmp_path):
    # Lossless propagating modes must lose power validity if verification fails.
    op, objects, *_ = _second_mode_guide(False, conductivity=0)
    band = g.EigenmodeBand(id="test", fmin=14.5e9, fmax=14.5e9, points=1)

    def prepare(**options):
        port = g.EigenmodePort(**objects[0].kwargs, verification="full", **options)
        export_port_fields(
            [port, band, g.EigenmodeFieldOutput("full")], op, 1e-12, tmp_path / "model"
        )

    prepare()
    with h5py.File(tmp_path / "full.modes.h5") as file:
        port = file["ports/1"]
        assert port.attrs["Verification"] == port.attrs["verification"] == "full"
        assert port["verification/passed"][:].all()
        assert port["power_wave_valid"][:].all()
        assert port["verification/mesh_beta_drift"][0, 1] > 1e-6
        assert port["verification/mesh_overlap"][0, 0] > 0.9999
    prepare(tracking_config={"beta_drift_tolerance": 1e-9})
    with h5py.File(tmp_path / "full.modes.h5") as file:
        assert not file["ports/1/verification/passed"][:].any()
        assert not file["ports/1/power_wave_valid"][:].any()
    # Required native anchors do not count against the adaptive/verification budget.
    prepare(tracking_config={"max_solves": 1})
    with h5py.File(tmp_path / "full.modes.h5") as file:
        info = file["ports/1/mode_tracking"]
        assert info.attrs["NativeSolveCount"] == info.attrs["VerificationSolveCount"] == 1


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("plane,guided", ((True, True), (True, False), (False, True)))
def test_open_aperture(tmp_path, plane, guided):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    if plane:
        scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(iterations=4))
    z = np.inf if plane else 0.36
    domain = g.DGTDDomain((0, 0, 0), (0.08, 0.36, z))
    scene.add(domain)
    domain.add(
        g.DGTDMesh(
            max_frequency=3e9,
            geometry_order=1,
            preset="extremely_coarse",
            max_size=0.006 if plane else 0.03,
        )
    )
    domain.add(g.DGTDSolver(field_order=2))
    if guided:
        domain.add(g.Material(id="rod", er=9, se=0, mr=1, sm=0))
        domain.add(
            g.Box(
                p1=(0, 0.165, 0 if plane else 0.165),
                p2=(0.08, 0.195, z if plane else 0.195),
                material_id="rod",
            )
        )
    domain.add(g.EigenmodeBand(id="band", fmin=3e9, fmax=3e9, points=1))
    domain.add(
        g.EigenmodePort(
            port=1,
            p1=(0.04, 0.09, np.inf if plane else 0.09),
            p2=(0.04, 0.27, np.inf if plane else 0.27),
            direction="+",
            modes=(1,),
            open_aperture=True,
        )
    )
    domain.add(g.EigenmodeFieldOutput(filename="openmode"))
    g.run(scenes=[scene], outputfile=tmp_path / "open", hide_progress_bars=True, log_level=40)
    with h5py.File(tmp_path / "openmode.modes.h5") as file:
        port = file["ports/1"]
        checks = port["verification"]
        # Widening distinguishes a bound mode from an artificial box mode.
        assert bool(checks["padding_25_passed"][0, 0]) == guided
        assert bool(checks["padding_50_passed"][0, 0]) == guided
        if plane:
            assert bool(checks["passed"][0, 0]) == guided
        if guided and plane:
            # Even electric field in a symmetric slab of half-width a.
            # The field and its normal derivative are continuous at y=±a.
            k = 2 * np.pi * 3e9 / c
            a = 0.015
            v = a * k * np.sqrt(9 - 1)
            u = brentq(lambda x: x * np.tan(x) - np.sqrt(v**2 - x**2), 0, np.pi / 2)
            beta = np.sqrt(9 * k**2 - (u / a) ** 2)
            np.testing.assert_allclose(port["beta_rad_per_m"][0, 0], beta, rtol=5e-5)
    with h5py.File(tmp_path / "open.h5") as file:
        port = file["eigenmode_ports/port1"]
        assert port.attrs["OpenAperture"] and port.attrs["ResponseType"] == "passive"
        with h5py.File(tmp_path / "openmode.modes.h5") as fields:
            np.testing.assert_array_equal(fields["ports/1/power_wave_valid"][:], port["power_wave_valid"][:].T)
        if not guided:
            assert not port["power_wave_valid"][:].any()
