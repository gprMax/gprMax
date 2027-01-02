"""Modal impedance and CAD regression tests for the two-conductor DG feed."""

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.vector_modes import ApertureFEM


def test_tem_impedance_and_polarity():
    radius = np.linspace(0.002, 0.0046, 6)
    angles = 2 * np.pi * np.arange(48) / 48
    xy = (radius[:, None, None] * np.stack((np.cos(angles), np.sin(angles)), -1)).reshape(-1, 2)
    faces = []
    for i in range(len(radius) - 1):
        for j in range(len(angles)):
            a = i * 48 + j
            b = i * 48 + (j + 1) % 48
            faces.extend(((a, a + 48, b + 48), (a, b + 48, b)))
    faces = np.asarray(faces)
    eta = np.sqrt(mu_0 / epsilon_0)
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, eta], (len(faces), 1))
    quadrature = np.eye(3) / 2 + 1 / 6
    aperture = ApertureFEM(xy, faces, medium, quadrature)
    previous = None
    for frequency in (3e9, 6e9):
        frame = aperture.track(aperture.solve(frequency, 2), previous)
        voltages = aperture.terminal_voltages(frame)
        np.testing.assert_allclose(frame.beta[0], 2 * np.pi * frequency / c, rtol=1e-9)
        assert np.isfinite(voltages[0]) and np.isnan(voltages[1])
        field = frame.electric[0] / voltages[0]
        radial = quadrature @ xy[faces]
        assert np.all(np.einsum("fqd,fqd->fq", field.real, radial) > 0)
        norm = np.einsum(
            "f,fqd,fqd->", aperture.area * aperture.length**2 / 3, field.conj(), field
        )
        np.testing.assert_allclose(eta / norm, eta * np.log(2.3) / (2 * np.pi), rtol=0.008)
        if previous is not None:
            error, trial = aperture.ritz(previous, frame, [0], 4.5e9)
            direct = aperture.track(aperture.solve(4.5e9, 2), previous)
            voltage = aperture.terminal_voltages(direct)[0]
            assert error < 1e-8
            for profile, reference in zip(trial[0], direct.fields()):
                expected = reference[0] * voltage.conjugate() / abs(voltage)
                assert np.linalg.norm(profile-expected) < 1e-8 * np.linalg.norm(expected)
        previous = frame


@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
def test_native_solids_use_p2_by_default(owner):
    domain = owner(p1=(-0.01,) * 3, p2=(0.01,) * 3)
    domain.add(g.Sphere(p1=(0, 0, 0), r=0.002, material_id="pec"))
    domain.add(g.DGTDMesh(max_frequency=3e9))
    domain.add(
        g.EigenmodePort(
            port=1,
            p1=(-0.004, -0.004, 0),
            p2=(0.004, 0.004, 0),
            direction="+",
            modes=(1,),
            matched=False,
            launch_offset=0.002,
        )
    )
    spec = domain.make_spec()
    assert spec.order == 2 and spec.solid_cad["solids"][0][0] == "Sphere"
    assert spec.time_integrator == ("lts-ab3" if owner is g.DGTDDomain else "lts-verlet")
    assert [a[2] for a, b in spec.solid_cad["planes"]] == [0.0, -0.002]


def test_faceted_coaxial_rim_keeps_pec_and_impedance_edges():
    # Only the rim edge lies in the aperture plane. The next ring rotates
    # around the cylinder, giving its conductor facets a nonzero axial normal.
    from types import SimpleNamespace

    from gprMax.dgtd.vector_port import _rim_laws

    triangle = np.eye(3, 2)
    lower = np.column_stack((triangle, np.zeros(3)))
    upper = np.array([[0.8, 0.1, 1], [0.1, 0.8, 1], [0.1, 0.1, 1]])
    vertices = np.vstack((lower, upper, [[0, 0, 2]]))
    tets = np.array([[6, 0, 1, 3], [6, 1, 2, 4], [6, 2, 0, 5], [6, 0, 1, 2]])
    plus = np.zeros((4, 4, 1), int)
    plus[:, 0] = -1
    wall = np.zeros((4, 4, 3), int)
    wall[0, 0, 0] = 1
    # The PEC cap shares all rim edges and must be excluded.
    op = SimpleNamespace(
        vertices=vertices, tets=tets, plus=plus, wall=wall, dynamic_laws={}, wall_coeff=[0.0, 2.5]
    )
    assert _rim_laws(op, np.array([[0, 1, 2]]), np.arange(3), 2) == {(0, 1): 2.5}


def native_mesh(tmp_path, cad, **options):
    import importlib.util
    import json
    import subprocess
    import sys
    from pathlib import Path

    if importlib.util.find_spec("gmsh") is None:
        pytest.skip("Gmsh unavailable")
    archive = tmp_path / "out.npz"
    reader = Path(g.__file__).parent / "dgtd/gmsh_reader.py"
    subprocess.run(
        [
            sys.executable,
            "-P",
            str(reader),
            str(tmp_path / "in.geo"),
            str(archive),
            json.dumps(dict(solid_cad=cad, **options)),
        ],
        check=True,
    )
    with np.load(archive) as result:
        return dict(result)


def test_embedded_pec_sheet_and_volume_precedence(tmp_path):
    cad = dict(
        bounds=((0, 0, 0), (0.01, 0.01, 0.01)),
        outer="yee",
        planes=[],
        solids=[
            ("Box", dict(p1=(0.001,) * 3, p2=(0.008,) * 3, material_id="substrate")),
            (
                "Cylinder",
                dict(p1=(0.005, 0.005, 0), p2=(0.005, 0.005, 0.01), r=0.001, material_id="pec"),
            ),
            ("Plate", dict(p1=(0.007, 0.003, 0.004), p2=(0.009, 0.008, 0.004), material_id="pec")),
        ],
    )
    mesh = native_mesh(tmp_path, cad)
    assert set(mesh["tet_names"]) == {"free_space", "substrate"}
    assert set(mesh["tri_names"]) == {"yee", "pec"}
    tri = mesh["vertices"][mesh["tri"][mesh["tri_group"] == list(mesh["tri_names"]).index("pec")]]
    assert np.any(np.all(np.isclose(tri[:, :, 2], 0.004), axis=1))


def test_helix_and_cylindrical_sector_mesh(tmp_path):
    region = g.DGTDDomain(p1=(-0.011,) * 3, p2=(0.011,) * 3)
    region.add(g.DGTDMesh(max_frequency=12e9))
    region.add(
        g.Helix(
            p1=(0, 0, -0.002),
            p2=(0, 0, 0.01),
            coil_radius=0.004,
            turns=0.75,
            pitch=0.006,
            wire_radius=0.0008,
            handedness="r",
            material_id="coil",
        )
    )
    region.add(
        g.CylindricalSector(
            normal="y",
            start=30,
            end=90,
            r=0.0025,
            extent1=0.007,
            extent2=0.009,
            ctr1=-0.006,
            ctr2=-0.003,
            material_id="sector",
        )
    )
    spec = region.make_spec()
    media = {
        name: dict(properties=[i, 1, 0, 0], bulk_target_m=0.0015)
        for i, name in enumerate(("free_space", "coil", "sector"), 1)
    }
    sizing = dict(
        media=media,
        materials={},
        boundaries={},
        length_scale=1,
        interface_factor=0.8,
        max_frequency_hz=12e9,
        elements_per_wavelength=4,
        curvature_points=16,
        growth_rate=1.3,
    )
    mesh = native_mesh(tmp_path, spec.solid_cad, sizing=sizing)

    def volume_and_center(material):
        group = list(mesh["tet_names"]).index(material)
        cells = mesh["vertices"][mesh["tet"][mesh["tet_group"] == group]]
        volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6
        return volumes.sum(), np.average(cells.mean(axis=1), weights=volumes, axis=0)

    volume, center = volume_and_center("coil")
    length = 0.75 * np.hypot(2 * np.pi * 0.004, 0.006)
    expected = np.pi * 0.0008**2 * length + (4 / 3) * np.pi * 0.0008**3
    assert volume == pytest.approx(expected, rel=0.04)
    assert center[0] < 0 and center[1] < 0
    volume, center = volume_and_center("sector")
    assert volume == pytest.approx(np.pi / 4 * 0.0025**2 * 0.002, rel=0.03)
    assert center[1] == pytest.approx(0.008, abs=0.00001)
