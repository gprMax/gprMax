"""Affine compact driver and source/absorber couplings on hp meshes."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _run(path, method, source, gpu=None, metal=None, *, compact=False):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=24))
    region = g.DGTDDomain((0,) * 3, (0.02,) * 3)
    scene.add(region)
    region.add(g.DGTDMesh("coarser", max_frequency=3e9, max_size=0.005, geometry_order=1))
    # The PML, gaps and both traces of the TF/SF sheet are promoted to P2.
    region.add(
        OrderSolver(
            field_order=2,
            time_integrator=method,
            hp_refinement=_DegreePolicy(orders=lambda xyz: np.ones(len(xyz), int)),
        )
    )
    region.add(g.Waveform(wave_type="sine", amp=1, freq=3e9, id="pulse"))
    outputs = ["dgtd/final_fields", "rxs/rx1/Ez"]
    if source == "incident":
        region.add(
            g.DiscretePlaneWaveAxial(
                p1=(0.005,) * 3, p2=(0.015,) * 3, axis="x", psi=90, waveform_id="pulse"
            )
        )
    else:
        # Keep a three-way PML corner and plenty of unprotected volume.
        region.add(g.PMLThickness(thickness_m=(0.002, 0.002, 0.002, 0, 0, 0)))
        support = dict(p1=(0.01,) * 3)
        if source == "network":
            # The three orthogonal loads share one physical gap.
            region.add(g.Box(p1=(0.0085,) * 3, p2=(0.0115,) * 3, material_id="free_space", tag="gap"))
            support = dict(gap="gap")
        region.add(g.VoltageSource(**support, polarisation="z", resistance=200, waveform_id="pulse", id="feed"))
        outputs += ["ports/feed/Vtotal", "ports/feed/Itotal"]
        if source == "network":
            region.add(g.VoltageSource(None, "y", 0, "pulse", id="hard", gap="gap"))
            region.add(
                g.RationalNetwork(
                    "circuit", conductance=0.004, capacitance=1e-14, poles=(-2e10,), residues=(2e7,)
                )
            )
            region.add(g.NetworkTerminal(None, "x", "circuit", "load", gap="gap"))
            region.add(g.NetworkExcitation("load", "pulse"))
            region.add(g.NetworkPort("load", spectrum_limit="nyquist"))
            outputs += ["ports/hard/Itotal", "ports/load/Vtotal", "ports/load/Inetwork"]
    region.add(g.Rx(p1=(0.011, 0.01, 0.01), outputs=["Ez"]))
    g.run(
        scenes=[scene], outputfile=path, gpu=gpu, metal=metal, hide_progress_bars=True,
        gpu_precision="single" if metal else "double", log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        dg, hp = h["dgtd"], h["dgtd/hp"]
        np.testing.assert_array_equal(np.unique(hp["orders"][:]), [1, 2])
        np.testing.assert_array_equal(hp["orders"][:] == 2, hp["protected"][:])
        if method == "lts-ab3":
            assert dg["element_time_stride"][:].max() > 1
        if gpu or metal or compact:
            assert hp.attrs["storage"] == "compact"
            assert hp.attrs["volume_bytes"] < hp.attrs["full_volume_bytes"]
            assert hp.attrs["volume_bytes"] == (4 if metal else 8) * hp.attrs["active_dofs"] * (
                3 if method == "rk4" else 6
            )
            if method == "lts-ab3":
                assert hp.attrs["tier_bytes"] > 0
                assert hp.attrs["register_bytes"] > 0
        return {name: h[name][:] for name in outputs}


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
@pytest.mark.parametrize("source", ["lumped", "network", "incident"])
def test_openmp_compact_loads(tmp_path, monkeypatch, method, source):
    from gprMax.dgtd import hp

    reference = _run(tmp_path / "expanded", method, source)
    configure = hp.configure

    def same_orders(*args, **kwargs):
        # Exercise the production compact path with exactly the same P1/P2
        # map and time tiers as the common-space control.
        space = configure(*args, **kwargs)
        space.strategy = "joint"
        return space

    monkeypatch.setattr(hp, "configure", same_orders)
    packed = _run(tmp_path / "packed", method, source, compact=True)
    for name, expected in reference.items():
        norm = np.linalg.norm(expected)
        assert norm > 0 and np.isfinite(norm), name
        assert np.linalg.norm(expected - packed[name]) < 1e-10 * norm, name


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
@pytest.mark.parametrize("source", ["lumped", "network", "incident"])
@pytest.mark.parametrize("backend", ["cuda", "metal"])
def test_compact_loads(tmp_path, request, method, source, backend):
    if backend == "metal":
        request.getfixturevalue("metal_dgtd_device")
        options = dict(metal=True)
    else:
        options = dict(gpu=[request.getfixturevalue("gpu_device")])
    reference = _run(tmp_path / "cpu", method, source)
    device = _run(tmp_path / "gpu", method, source, **options)
    for name, expected in reference.items():
        norm = np.linalg.norm(expected)
        assert norm > 0 and np.isfinite(norm), name
        error = np.linalg.norm(expected - device[name]) / norm
        assert error < (3e-5 if backend == "metal" else 1e-10), (name, error)
