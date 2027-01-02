"""Analytic lossy rim checks and virtual planar guide launch/termination."""

import importlib.util

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.line_modes import LineApertureFEM
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.mode2d import mode2d_geometry

needs_gmsh = pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_complex_robin_dispersion(family):
    # Even plate mode satisfies the separated transverse Robin problem.
    width, f = 0.2, 1e9
    x = np.linspace(0, width, 19)
    mode = mode2d_geometry("2D " + family + "z")
    wall = SurfaceImpedanceModel(
        "load", A=[[-4e9]], B=[1], C=[4e10], D=40, fit_fmin_hz=0.5e9, fit_fmax_hz=2e9
    )
    fem = LineApertureFEM(
        np.column_stack((x[:-1], x[1:])), (epsilon_0, mu_0), mode, 3, walls=(wall, wall)
    )
    frame = fem.solve(f, 2)
    omega = 2 * np.pi * f
    z = wall.impedance(f)
    k = np.sqrt(omega**2 * mu_0 * epsilon_0 - frame.beta[0] ** 2)
    exact = 1j * omega * (mu_0 / z if family == "TM" else epsilon_0 * z)
    np.testing.assert_allclose(k * np.tan(k * width / 2), exact, rtol=2e-8)
    assert frame.symmetry == "Cs" and np.all(frame.beta.imag < 0)
    assert not frame.power_valid.any()
    with pytest.raises(ValueError, match="outside"):
        fem.solve(0.4e9, 1)


def _scene(order=2, wall=None, *, profile=None, default_receiver=False):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.TimeWindow(time=6e-9))
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.22, 0.1, np.inf))
    scene.add(domain)
    domain.add(g.DGTDMesh(max_frequency=1.8e9, geometry_order=order, preset="normal"))
    domain.add(g.DGTDSolver(field_order=2))
    domain.add(g.EigenmodeBand(id="band", fmin=1e9, fmax=1e9, points=1))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="tone"))
    if wall:
        domain.add(g.SurfaceImpedance(id="lining", resistance=wall))
        domain.add(g.Plate(p1=(0, 0, 0), p2=(0.22, 0, np.inf), material_id="lining"))
    dimensions = {"length_cells": 16, "pml_cells": 9, "source_clearance_cells": 3}
    if profile:
        domain.add(g.PMLFormulation("UPML", id=profile))
    for n, x, side in [(1, 0.01, "+"), (2, 0.21, "-")]:
        matched = dimensions.copy()
        if n == 1 and profile:
            matched["pml_profile"] = profile
        if n == 2 and default_receiver:
            matched = True
        domain.add(
            g.EigenmodePort(
                port=n,
                p1=(x, 0, np.inf),
                p2=(x, 0.1, np.inf),
                direction=side,
                modes=1,
                verification="full",
                matched=matched,
            )
        )
    domain.add(g.EigenmodeExcitation(port=1, mode=1, waveform="tone"))
    # A disconnected physical rear strip overlaps the auxiliary coordinates.
    domain.add(g.Rx(p1=(0.005, 0.04, np.inf), outputs=["Hz"]))
    domain.add(g.Rx(p1=(0.11, 0.04, np.inf), outputs=["Hz"]))
    return scene


@needs_gmsh
@pytest.mark.parametrize("order, wall, profile", [(1, None, None), (2, 10.0, "feed"), (3, None, "feed")])
def test_virtual_through_line(tmp_path, order, wall, profile):
    g.run(
        scenes=[_scene(order, wall, profile=profile, default_receiver=bool(profile))],
        outputfile=tmp_path / "line",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(tmp_path / "line.h5") as h:
        a, b = (h[f"eigenmode_ports/port{i}"] for i in [1, 2])
        np.testing.assert_array_equal(h["dgtd"].attrs["pml_thickness_m"], np.zeros(6))
        if profile:
            assert h["dgtd/pml"].attrs["port1_profile"] == "feed"
            assert "port2_profile" not in h["dgtd/pml"].attrs
        for number, port in enumerate((a, b), start=1):
            length, depth, gap = (30, 12, 6) if profile and number == 2 else (16, 9, 3)
            spacing = port.attrs["AxialSpacing_m"]
            assert port.attrs["Termination"] == "Matched"
            assert port.attrs["LengthCells"] == length
            assert port.attrs["PMLCells"] == depth
            assert port.attrs["SourceClearanceCells"] == gap
            assert port.attrs["PMLThickness_m"] == pytest.approx(depth * spacing)
            assert port.attrs["LaunchOffset_m"] == pytest.approx((length - depth - gap) * spacing)
            assert port["verification/mesh_passed"][:].all()
        assert np.linalg.norm(h["rxs/rx2/Hz"][:]) > 0
        np.testing.assert_array_equal(h["rxs/rx1/Hz"][:], 0)
        seam = h["dgtd/matched_guides/port1/reference_edges"][:]
        physical = h["dgtd"].attrs["physical_triangles"]
        assert (seam[:, 2] < physical).all() and (seam[:, 3] >= physical).all()
        assert abs(a["outgoing"][0, 0] / a["incident"][0, 0]) < 0.005
        beta = a["modal_basis/native_beta_rad_per_m"][0, 0]
        assert beta.imag < 0 if wall else beta.imag == 0
        expected = np.exp(-1j * beta * 0.2)
        np.testing.assert_allclose(b["outgoing"][0, 0] / a["incident"][0, 0], expected, atol=0.005)
