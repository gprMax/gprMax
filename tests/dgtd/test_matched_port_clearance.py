"""Matched guides with device geometry starting exactly at the port aperture."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from examples.dgtd.step_assembly.dgtd_step import ASSEMBLY

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh"),
]


@pytest.mark.parametrize(
    "cut, rear_resistance",
    [(0.0, None), (0.008, None), (0.008, 10.0)],
    ids=["outer-face", "air-behind", "resistive-rear-wall"],
)
def test_matched_vector_mode_uses_dielectric_at_start_of_taper(tmp_path, cut, rear_resistance):
    """At 5 GHz the TE10 mode propagates in the dielectric but is cut off in air."""
    width, height, frequency = 0.02286, 0.01016, 5e9
    end = cut + 0.012
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=2))
    region = g.DGTDDomain((width, height, end))
    scene.add(region)
    region.add(g.DGTDMesh(max_frequency=frequency, geometry_order=1, max_size=0.004))
    region.add(g.Material(id="device", er=4, mr=1, se=0, sm=0))
    # The base fills the aperture. Every plane beyond it includes some air.
    region.add(
        g.Triangle(
            p1=(0, 0, cut),
            p2=(width, 0, cut),
            p3=(width, 0, end),
            thickness=height,
            material_id="device",
        )
    )
    if rear_resistance is not None:
        # The 10 ohm wall ends at the cut. The device and its extension have PEC rims.
        region.add(g.SurfaceImpedance(id="rear", resistance=rear_resistance))
        region.add(g.Plate(p1=(0, 0, 0), p2=(width, 0, cut), material_id="rear"))
    region.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    region.add(
        g.EigenmodePort(
            port=1, direction="+", modes=1, p1=(0, 0, cut), p2=(width, height, cut), matched=True
        )
    )
    region.add(g.EigenmodeFieldOutput(filename="cut", ports=(1,)))
    g.run(scenes=[scene], outputfile=tmp_path / "guide", geometry_only=True, log_level=40)

    expected = np.sqrt(4 * (2 * np.pi * frequency / c) ** 2 - (np.pi / width) ** 2)
    with h5py.File(tmp_path / "cut.modes.h5") as output:
        port = output["ports/1"]
        assert port["power_wave_valid"][0, 0]
        np.testing.assert_allclose(port["beta_rad_per_m"][0, 0], expected, rtol=2e-4)


@pytest.mark.skipif(
    not (find_spec("OCP") or find_spec("OCC")), reason="requires the STEP extra"
)
@pytest.mark.parametrize("rear_depth", [0.0, 0.0005], ids=["outer-face", "air-behind"])
def test_matched_coax_at_step_contact_plane(tmp_path, rear_depth):
    """The STEP connector ends at port1, on a domain face or flush against air."""
    cut, frequency, er = 0.002543, 5e9, 2.1
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=2))
    region = g.DGTDDomain((0.004, 0.004, cut + rear_depth))
    scene.add(region)
    region.add(g.DGTDMesh(preset="coarse", geometry_order=1, max_size=0.0007))
    region.add(g.Material(id="dielectric", er=er, mr=1, se=0, sm=0))
    # Keep only the coax. Rotate the imported device toward -z so that the
    # solver must take both conductor rims and the filling from the lower side.
    region.add(
        g.STEPGeometry(
            ASSEMBLY / "PROBE_FED.stp",
            materials={
                "PATCH": None,
                "SUB": None,
                "GROUND": None,
                "INNER": "pec",
                "OUTER": "pec",
                "DIE": "dielectric",
                "port1": None,
            },
            rotate_deg=(180, 0, 0),
            origin=(0.002, 0.004, 0),
        )
    )
    region.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    region.add(
        g.EigenmodePort(
            port=1,
            direction="-",
            modes=1,
            p1=(0.00055, 0.00055, cut),
            p2=(0.00345, 0.00345, cut),
            matched=True,
        )
    )
    region.add(g.EigenmodeFieldOutput(filename="cut", ports=(1,)))
    g.run(scenes=[scene], outputfile=tmp_path / "coax", geometry_only=True, log_level=40)

    report = json.loads((tmp_path / "coax.dgtd.step.json").read_text())
    marker = report["markers"]["port1"]
    np.testing.assert_allclose(marker["position_m"], [0.002, 0.002, cut], atol=1e-12)
    with h5py.File(tmp_path / "cut.modes.h5") as output:
        port = output["ports/1"]
        assert port.attrs["plane_m"] == pytest.approx(marker["position_m"][2])
        assert port["power_wave_valid"][0, 0]
        # A homogeneous two-conductor guide has a TEM mode with no cutoff.
        expected = np.sqrt(er) * 2 * np.pi * frequency / c
        np.testing.assert_allclose(port["beta_rad_per_m"][0, 0], expected, rtol=1e-8)


@pytest.mark.slow
def test_matched_line_sees_device_and_isolates_physical_rear(tmp_path):
    """Check both reference modes and transmitted power through a lossless taper."""
    width, cut, end, frequency = 0.048, 0.024, 0.144, 1e9
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(time=5e-9))
    scene.add(g.DomainMode("TE"))
    region = g.DGTDDomain((end, width, np.inf))
    scene.add(region)
    region.add(g.DGTDMesh(max_frequency=1.8e9, geometry_order=1))
    region.add(g.Material(id="device", er=4, mr=1, se=0, sm=0))
    region.add(
        g.Triangle(
            p1=(cut, 0, 0),
            p2=(cut, width, 0),
            p3=(cut + 0.068, 0, 0),
            thickness=np.inf,
            material_id="device",
        )
    )
    # This rear wall must not affect the guide's PEC mode or absorb transmitted power.
    region.add(g.SurfaceImpedance(id="rear", resistance=10))
    region.add(g.Plate(p1=(0, 0, 0), p2=(cut, 0, np.inf), material_id="rear"))
    region.add(g.Rx(p1=(cut / 2, width * 0.4, np.inf), outputs=["Hz"]))
    region.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=frequency, id="tone"))
    for number, x, direction in ((1, cut, "+"), (2, end, "-")):
        region.add(
            g.EigenmodePort(
                port=number,
                direction=direction,
                modes=1,
                matched=True,
                p1=(x, 0, np.inf),
                p2=(x, width, np.inf),
            )
        )
    region.add(g.EigenmodeExcitation(port=1, mode=1, waveform="tone"))
    g.run(scenes=[scene], outputfile=tmp_path / "line", log_level=40, hide_progress_bars=True)

    with h5py.File(tmp_path / "line.h5") as output:
        feed, exit_port = (output[f"eigenmode_ports/port{i}"] for i in (1, 2))
        # Only the TEM mode propagates in either guide at this frequency.
        beta = [p["modal_basis/native_beta_rad_per_m"][0, 0] for p in (feed, exit_port)]
        np.testing.assert_allclose(np.array(beta) * c / (2 * np.pi * frequency), [2, 1], rtol=1e-8)
        assert feed.attrs["LaunchOffset_m"] > cut
        np.testing.assert_array_equal(output["rxs/rx1/Hz"][:], 0)
        assert feed["power_wave_valid_S"][0, 0] and exit_port["power_wave_valid_S"][0, 0]
        reflection = abs(feed["S11"][0])
        transmission = abs(exit_port["S21"][0])
        assert reflection > 0.05 and transmission > 0.9
        assert reflection**2 + transmission**2 == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("direction", ["+", "-"])
def test_magnetic_half_wr90_has_full_width_te10(tmp_path, matched, direction):
    """The TE10 centre plane is magnetic on the physical and extruded sides."""
    a, b, length = 0.02286, 0.01016, 0.012
    z = (0 if direction == "+" else length) if matched else length / 2
    domain = g.DGTDDomain((a / 2, b, length))
    domain.add(g.DGTDMesh(max_frequency=10e9, geometry_order=1, max_size=0.004))
    domain.add(g.SymmetryBoundary(face="xmax", type="pmc"))
    domain.add(g.EigenmodeBand(id="band", fmin=9e9, fmax=10e9, points=3))
    domain.add(g.EigenmodePort(
        port=1, modes=1, direction=direction, p1=(0, 0, z), p2=(a / 2, b, z),
        matched=matched, verification="full",
    ))
    domain.add(g.EigenmodeFieldOutput(filename="cut", ports=(1,)))
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=2))
    scene.add(domain)
    g.run(scenes=[scene], outputfile=tmp_path / "guide", geometry_only=True, log_level=40)
    with h5py.File(tmp_path / "cut.modes.h5") as output:
        port = output["ports/1"]
        expected = np.sqrt((2 * np.pi * port["frequencies"][:] / c) ** 2 - (np.pi / a) ** 2)
        np.testing.assert_allclose(port["beta_rad_per_m"][:, 0], expected, rtol=2e-4)
        assert port["power_wave_valid"][:].all()
