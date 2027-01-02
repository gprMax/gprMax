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


def test_repeated_root_split_is_not_hidden_by_constant_group_mean():
    from types import SimpleNamespace

    from gprMax.dgtd.port_verification import VerificationMesh
    from gprMax.eigenmode_config import EigenmodeTrackingConfig

    def modes(beta):
        e = np.eye(3, dtype=complex)[:2, None, None, :]
        h = np.cross([0.0, 0.0, 1.0], e) / 377
        return SimpleNamespace(
            frequency=3e9, beta=np.asarray(beta, complex), physical_fields=lambda: (e, h),
            groups=[(0, 1)], residual=np.zeros(2),
        )

    mesh = SimpleNamespace(mass=np.ones((1, 1, 1)), solve=lambda *args, **kw: modes([99, 101]))
    check = VerificationMesh("mesh", mesh).compare(modes([100, 100]), EigenmodeTrackingConfig())
    np.testing.assert_allclose(check["overlap"], 1)
    np.testing.assert_allclose(check["beta_drift"], 0.01)
    assert not check["passed"].any()


@pytest.mark.parametrize(
    "reference,roots,passed",
    [
        (100, [100, 100], True),
        (1, [1, 1.01], True),  # resolved in beta/k0 but close in (beta/k0)**2
        (100, [100 - 0.03j, 100 + 0.03j], False),  # under the drift limit, split beyond the cluster gap
        (100, [100 - 2j, 100 + 2j], False),
        (100, [100], False),
        (100, [100, 100, 100], False),
    ],
)
def test_trial_multiplicity_and_complex_roots(reference, roots, passed):
    from types import SimpleNamespace

    from gprMax.dgtd.port_verification import VerificationMesh
    from gprMax.eigenmode_config import EigenmodeTrackingConfig

    def frame(beta, rotation):
        e = rotation @ np.eye(3, dtype=complex)[:len(beta)]
        fields = e[:, None, None, :]
        return SimpleNamespace(
            frequency=3e9, beta=np.asarray(beta, complex),
            physical_fields=lambda: (fields, fields / 377), groups=[(0, 1)],
            residual=np.zeros(len(beta)),
        )

    basis = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    base = frame([reference, reference], basis)
    trial = frame(roots, np.eye(len(roots)))
    mesh = SimpleNamespace(mass=np.ones((1, 1, 1)), solve=lambda *args, **kw: trial)
    result = VerificationMesh("mesh", mesh).compare(base, EigenmodeTrackingConfig())
    np.testing.assert_array_equal(result["passed"], [passed, passed])


def test_aligned_propagation_detects_interchanged_split_channels():
    from gprMax.dgtd.port_verification import _compare_block
    from gprMax.eigenmode_tracking import matched_beta_drift

    roots = np.array([101 - 0.02j, 99 - 0.03j])
    assert matched_beta_drift(roots, roots[::-1], 50) == 0
    assert matched_beta_drift(np.array([100, 100]), np.array([99, 101]), 50) == pytest.approx(0.01)
    # Swapping both the columns and their roots is a pure relabelling.
    a = np.eye(2)
    overlap, drift = _compare_block(a, a[:, ::-1], roots, roots[::-1], 50)
    assert overlap == pytest.approx(1.0) and drift < 1e-12
    # The same roots on the wrong field profiles change physical propagation.
    overlap, drift = _compare_block(a, a[:, ::-1], roots, roots, 50)
    assert overlap == pytest.approx(1.0) and drift > 0.01
