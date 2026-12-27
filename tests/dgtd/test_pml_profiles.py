"""Native UPML grading, modal backing and fitted interior slab regression."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

import gprMax as g
from gprMax.dgtd.native_pml import CUBIC_DAMPING, NativePML
from gprMax.dgtd.pml_profiles import Profiles, slabs
from tests.dgtd.test_dgtd_native_pml import _guide

needs_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def profile(name=None, order="quartic", **options):
    params = dict(
        profile_id=name,
        alphascalingprofile="constant",
        alphascalingdirection="forward",
        alphamin=0,
        alphamax=0,
        kappascalingprofile="constant",
        kappascalingdirection="forward",
        kappamin=1,
        kappamax=1,
        sigmascalingprofile=order,
        sigmascalingdirection="forward",
        sigmamin=0,
        sigmamax=None,
    )
    params.update(options)
    return g.PMLCFS(**params)


@pytest.mark.parametrize("order", ["linear", "quadratic", "cubic", "quartic", "octic"])
@pytest.mark.parametrize("reverse", [False, True])
def test_profile_optical_depth_and_peak(order, reverse):
    op = _guide()
    obj = profile(order=order, sigmascalingdirection="reverse" if reverse else "forward")
    p = Profiles([obj]).default
    layer = NativePML(op, (0, 0, 0, 0, 0, 0.25), profile=p)
    _, blocks = layer._operators()
    jac = abs(np.linalg.det(op.xyz[:, 1:] - op.xyz[:, :1]))
    integral = jac[layer.elements] @ (op.ref.mass @ blocks).sum(axis=(1, 2))
    area = np.prod(np.ptp(op.vertices[:, :2], axis=0))
    np.testing.assert_allclose(integral / area, CUBIC_DAMPING / 4, rtol=1e-12)
    assert 1 / layer.dt_limit == pytest.approx(CUBIC_DAMPING * (p.order + 1))


def test_interior_slab_inherits_domain_or_selects_named_profile():
    op = _guide()
    lower, upper = (0, 0, 0.25), (1 / 24, 1 / 24, 0.5)
    objects = [
        g.PMLFormulation("UPML", id="slower"),
        profile("slower", order="linear", sigmamax=epsilon_0 * 8),
        g.PMLSlab(p1=lower, p2=upper, maximum_face="z0", build_pec=False, profile_id="slower"),
    ]
    profiles = Profiles(objects)
    layer = NativePML(
        op, (0, 0, 0, 0, 0, 0.25), profile=profiles.default, slabs=slabs(objects, profiles)
    )
    active = layer.slabs[0].cells
    np.testing.assert_array_equal(active, np.arange(36, 72))
    rates = layer._rates(op.xyz, np.arange(op.k))
    np.testing.assert_allclose(rates[active, :, 2], 8 * (0.5 - op.xyz[active, :, 2]) / 0.25)
    assert layer.peak[active].max() == pytest.approx(8)
    assert layer.peak.max() == pytest.approx(4 * CUBIC_DAMPING)
    assert not rates[72:108].any()
    assert not rates[:, :, :2].any()
    _, blocks = layer._operators()
    assert len(blocks) == 72


@pytest.mark.parametrize(
    "objects,match",
    [
        ([profile(alphamax=1)], "alpha"),
        ([profile(kappamax=1.2)], "kappa"),
        ([profile(sigmamax=-1)], "sigmamax"),
        ([profile(sigmamin=np.nan)], "sigmamin"),
        ([profile(order="unknown")], "scaling profile"),
        ([profile(), profile()], "one sigma"),
        ([g.PMLFormulation("HORIPML")], "UPML"),
        (
            [
                g.VirtualWaveguide(
                    port=1,
                    length_cells=14,
                    pml_cells=7,
                    source_clearance_cells=3,
                    pml_profile="missing",
                )
            ],
            "Unknown DGTD PML",
        ),
    ],
)
def test_invalid_profile_rejected(objects, match):
    with pytest.raises(ValueError, match=match):
        Profiles(objects)


@pytest.mark.parametrize("edge,match", [(0.71, "conforming"), (0.8, "outside")])
def test_slab_must_fit_physical_domain(edge, match):
    op = _guide()
    obj = g.PMLSlab(
        p1=(0, 0, 0.25), p2=(1 / 24, 1 / 24, edge), maximum_face="zmax", build_pec=False
    )
    with pytest.raises(ValueError, match=match):
        NativePML(op, (0, 0, 0, 0, 0, 0.25), slabs=slabs([obj], Profiles([])))


def test_named_virtual_port_profile_sets_three_dimensional_clock():
    from gprMax.dgtd.vector_port import backing_profile
    from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide

    op, objects, *_ = _second_mode_guide(True)
    objects[1] = g.VirtualWaveguide(
        port=1, length_cells=14, pml_cells=7, source_clearance_cells=3, pml_profile="guide"
    )
    objects.append(profile("guide", sigmamax=1.0))
    op.pml_profiles = Profiles(objects)
    peak, fast = backing_profile(op, objects)
    assert peak.max() == pytest.approx(1.0 / epsilon_0)
    assert fast[peak > 0].all()
    assert not peak[: op.physical_count].any()


@needs_gmsh
def test_named_virtual_port_profile_two_dimensional(monkeypatch):
    from tests.dgtd.test_ports2d import _operator

    op = _operator(
        monkeypatch,
        "TM",
        [
            g.EigenmodePort(port=1, direction="+", modes=1, p1=(0, 0, np.inf), p2=(0, 0.4, np.inf)),
            g.VirtualWaveguide(
                port=1, length_cells=14, pml_cells=7, source_clearance_cells=3, pml_profile="guide"
            ),
            profile("guide", sigmamax=1.0),
        ],
    )
    assert op.pml_nodes[op.physical_count :].any()
    assert not op.pml_nodes[: op.physical_count].any()
    assert op.pml_profiles.port(1).maximum == 1.0


def _scene(mode, *, drive_x=0.022):
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(iterations=20))
    if mode:
        scene.add(g.DomainMode(mode=mode))
    end = np.inf if mode else 0.06
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.06, end))
    scene.add(domain)
    domain.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3"))
    domain.add(g.DGTDMesh("coarse", min_size=0.006, max_size=0.013, max_frequency=1e9))
    domain.add(g.PMLFormulation("UPML"))
    domain.add(g.PMLThickness(thickness_m=(0.006, 0, 0, 0, 0, 0)))
    domain.add(profile(order="quadratic"))
    domain.add(profile("inside", order="quintic"))
    domain.add(
        g.PMLSlab(
            p1=(0.03, 0.015, 0 if mode else 0.015),
            p2=(0.045, 0.045, np.inf if mode else 0.045),
            maximum_face="xmax",
            profile_id="inside",
            id="load",
        )
    )
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=0.8e9, id="drive"))
    domain.add(
        g.HertzianDipole(
            p1=(drive_x, 0.03, np.inf if mode else 0.03), polarisation="z", waveform_id="drive"
        )
    )
    domain.add(g.Rx(p1=(0.024, 0.03, np.inf if mode else 0.03), outputs=["Ez"]))
    return scene


def _run(path, mode, gpu=None):
    g.run(
        scenes=[_scene(mode)],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        gpu=gpu,
    )
    with h5py.File(path.with_suffix(".h5"), "r") as h5:
        pml = h5["dgtd/pml"]
        assert pml.attrs["sigmascalingprofile"] == "quadratic"
        assert pml["profiles/inside"].attrs["sigmascalingprofile"] == "quintic"
        assert len(pml["slabs/load/elements"]) > 1
        signal = h5["rxs/rx1/Ez"][:]
        assert np.isfinite(signal).all() and np.any(signal)
        return signal


@needs_gmsh
@pytest.mark.parametrize("mode", [None, "TM"])
def test_embedded_slab(tmp_path, mode):
    _run(tmp_path / "slab", mode)


@needs_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize("mode", [None, "TM"])
def test_slab_cuda_matches_cpu(tmp_path, mode, gpu_device):
    cpu = _run(tmp_path / "cpu", mode)
    gpu = _run(tmp_path / "cuda", mode, gpu=[gpu_device])
    np.testing.assert_allclose(gpu, cpu, atol=np.max(abs(cpu)) * 1e-10)


@needs_gmsh
def test_named_guide_profile_through_line(tmp_path):
    from tests.dgtd.test_virtual_line import _scene as line

    scene = line(order=1)
    domain = scene.dgtd_domain
    for obj in domain.children:
        if isinstance(obj, g.VirtualWaveguide) and obj.kwargs["port"] == 1:
            obj.kwargs["pml_profile"] = "first"
    domain.add(g.PMLFormulation("UPML", id="first"))
    domain.add(profile("first", order="quartic"))
    g.run(scenes=[scene], outputfile=tmp_path / "line", hide_progress_bars=True, log_level=40)
    with h5py.File(tmp_path / "line.h5") as h5:
        first, second = (h5[f"eigenmode_ports/port{j}"] for j in (1, 2))
        assert first["pml"].attrs["sigmascalingprofile"] == "quartic"
        assert second["pml"].attrs["sigmascalingprofile"] == "cubic"
        assert abs(first["outgoing"][0, 0] / first["incident"][0, 0]) < 0.04
        assert abs(second["outgoing"][0, 0] / first["incident"][0, 0]) == pytest.approx(1, abs=0.03)


@needs_gmsh
@pytest.mark.parametrize("mode", [None, "TM"])
def test_dipole_inside_slab_rejected(tmp_path, mode):
    with pytest.raises(ValueError, match="PML"):
        g.run(
            scenes=[_scene(mode, drive_x=0.037)],
            outputfile=tmp_path / "inside",
            hide_progress_bars=True,
            log_level=40,
        )


def test_reverse_taper_uses_absorber_side_limit_at_entry():
    p = Profiles(
        [profile(order="linear", sigmascalingdirection="reverse", sigmamax=epsilon_0)]
    ).default
    # Two P1 triangles share a node on the layer entrance.
    depth = np.asarray([[-1, 0, 0], [0, 0, 1]], dtype=float)
    np.testing.assert_allclose(p.rates(depth, 1, nodal=True), [[0, 0, 0], [1, 1, 0]])
