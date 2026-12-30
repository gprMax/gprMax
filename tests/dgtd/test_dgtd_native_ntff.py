"""Spatial coverage, phase and normalization on native DG Huygens boxes."""

from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF, _port_power, _surface_rule
from gprMax.dgtd.reference import ReferenceTet


def cube():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    tets = []
    for axes in permutations(range(3)):
        tets.append(
            vertices[[0, axes[0] + 1]].tolist()
            + [(vertices[axes[0] + 1] + vertices[axes[1] + 1]).tolist(), [1.0, 1.0, 1.0]]
        )
    xyz = np.array(tets)
    ref = ReferenceTet(4)
    return SimpleNamespace(
        xyz=xyz,
        physical_count=len(xyz),
        scatterer_vertices=np.empty((0, 3)),
        ref=ref,
        n=ref.count,
        inverse=np.linalg.inv((xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1)),
        medium=np.tile([1.0, 1.0, 0.0, 0.0, 1.0], (6, 1)),
    )


@pytest.mark.parametrize(
    "lo,hi", [((0, 0, 0), (1, 1, 1)), ((0.11, 0.23, 0.07), (0.85, 0.96, 0.79))]
)
def test_clipped_box_integrates_nodal_polynomials(lo, hi):
    op = cube()
    surface = g.NTFFSurface(p1=lo, p2=hi, id="box")
    x, normals, area, owners, basis = _surface_rule(op, surface)
    nodes = op.ref.nodes @ op.xyz
    interpolated = np.einsum("qn,qn->q", basis, nodes[owners, :, 0] ** 2 * nodes[owners, :, 2] ** 2)
    np.testing.assert_allclose(interpolated, x[:, 0] ** 2 * x[:, 2] ** 2, atol=1e-13)
    # Gauss' theorem for F=x gives the enclosed volume on each axis.
    np.testing.assert_allclose(
        (area[:, None] * normals * x).sum(axis=0), np.prod(np.subtract(hi, lo))
    )


def test_plane_wave_on_closed_surface_cancels(tmp_path):
    op = cube()
    f = 0.08
    nodes = op.ref.nodes @ op.xyz
    objects = [
        g.NTFFSurface(p1=(0.05, 0.03, 0.07), p2=(0.94, 0.89, 0.96), id="box"),
        g.NTFFFrequencyTransform(
            surface_id="box", id="freq", frequencies=(f,), save_surface_dft=False
        ),
        g.NTFFFarField(
            theta=(30.0, 90.0, 135.0), phi=(10.0, 90.0, 275.0), transform_id="freq", id="pattern"
        ),
    ]
    steps, dt = 24, 1 / (24 * f)
    transform = NativeNTFF(op, objects, dt, steps)
    fields = np.zeros((*nodes.shape[:2], 6))
    for i in range(steps):
        traveling = np.cos(2 * np.pi * f * (i * dt - nodes[:, :, 2]))
        fields[:, :, 0] = fields[:, :, 4] = traveling
        transform.record(fields, i * dt)
    with h5py.File(tmp_path / "plane.h5", "w") as output:
        transform.write(output)
        far = output["ntff/box/frequency/freq/far_field/pattern/fields"]
        for component in ("Etheta", "Ephi"):
            np.testing.assert_allclose(far[component][:], 0, atol=3e-6)


@pytest.mark.gpu
def test_cuda_surface_dft_partial_frequency_batch(gpu_device):
    """Check complex currents on both sides of a 64-frequency launch boundary."""
    from pycuda import driver, gpuarray

    op = cube()
    objects = [
        g.NTFFSurface(p1=(0.05,) * 3, p2=(0.95,) * 3, id="box"),
        g.NTFFFrequencyTransform("box", "f", np.linspace(0.1, 42.0, 67)),
    ]
    dt, steps = 0.01, 9
    cpu = NativeNTFF(op, objects, dt, steps)
    gpu = NativeNTFF(op, objects, dt, steps)
    context = driver.Device(gpu_device).make_context()
    try:
        rng = np.random.default_rng(9)
        device = gpuarray.empty(op.physical_count * op.n * 6, np.float64)
        for i in range(1, steps + 1):
            sample = rng.normal(size=device.size)
            device.set(sample)
            cpu.record(sample, i * dt)
            gpu.record(device, i * dt)
        ref = cpu.monitors["f"].currents()
        actual = gpu.monitors["f"].currents()
        for key in ("electric_current", "magnetic_current"):
            np.testing.assert_allclose(getattr(actual, key), getattr(ref, key), atol=1e-14)
    finally:
        context.pop()
        context.detach()


@pytest.mark.gpu
def test_metal_surface_dft_partial_frequency_batch(metal_dgtd_device, monkeypatch):
    """Accumulate more than one tile of complex weights without a field readback."""
    from gprMax.dgtd.metal import Metal

    op = cube()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    objects = [
        g.NTFFSurface(p1=(0.05,) * 3, p2=(0.95,) * 3, id="box"),
        g.NTFFFrequencyTransform("box", "f", np.linspace(0.1, 42.0, 67)),
    ]
    dt, steps = 0.01, 9
    cpu, gpu = (NativeNTFF(op, objects, dt, steps) for _ in range(2))
    rng = np.random.default_rng(9)
    for i in range(steps):
        sample = rng.normal(size=op.k * op.n * 6).astype(np.float32)
        fields = backend.zeros(sample.size)
        fields.get()[:] = sample
        monkeypatch.setattr(fields, "get", lambda: pytest.fail("Unexpected DG field readback"))
        cpu.record(sample, i * dt)
        gpu.record(fields, i * dt)
    reference, actual = cpu.monitors["f"].currents(), gpu.monitors["f"].currents()
    for key in ("electric_current", "magnetic_current"):
        np.testing.assert_allclose(getattr(actual, key), getattr(reference, key), atol=3e-8)


def test_modal_antenna_power_counts_external_drives(tmp_path):
    frequencies = np.array([1.0, 2.0])
    with h5py.File(tmp_path / "ports.h5", "w") as output:
        for name, driven in (("port1", True), ("port2", False)):
            group = output.create_group("eigenmode_ports/" + name)
            group.attrs["IsSource"] = driven
            group["frequency"] = frequencies
            group.attrs["ModeIndices"] = [1]
            if driven:
                group.attrs["ExcitationModes"] = [1]
            for key in ("power_wave_valid", "coefficient_valid", "power_basis_valid"):
                group[key] = [[True, True]]
            group["power_matrix_valid"] = [True, True]
            group["power_matrix"] = group["electric_cross_power_matrix"] = np.ones((2, 1, 1))
            group["incident_valid"] = np.array([[False, True]])
            group["incident"] = [[2.0, 2.0]] if driven else [[0.25, 0.25]]
            group["outgoing"] = [[1.0, 1.0]] if driven else [[0.5, 0.5]]
        ports = g.NTFFAntennaPorts(transform_id="band", port_ids=("port1", "port2"))
        inc, acc, valid = _port_power(output, ports, frequencies)
        np.testing.assert_array_equal(valid, [False, True])
        np.testing.assert_allclose(inc, 4.0)
        np.testing.assert_allclose(acc, 2.8125)


def scattering_objects(frequency, override=None, ksir=False):
    surface = g.NTFFSurface(p1=(0.05,) * 3, p2=(0.95,) * 3, id="box")
    transform_type = g.KSIRFrequencyTransform if ksir else g.NTFFFrequencyTransform
    far_type = g.KSIRFarField if ksir else g.NTFFFarField
    transform = transform_type(
        "box", "f", [frequency], plane_wave_index=0, rcs_incident_floor_db=override
    )
    request = far_type(theta=(0, 90), phi=(0, 0), transform_id="f", outputs=("rcs",), id="ff")
    wave = SimpleNamespace(
        lo=np.full(3, 0.2),
        hi=np.full(3, 0.8),
        origin=np.full(3, 0.5),
        speed=1,
        direction=np.array([0.0, 1.0, 0.0]),
        electric=np.array([1.0, 0.0, 0.0]),
        amplitude=lambda t: np.cos(2 * np.pi * t) + 0.005 * np.cos(4 * np.pi * t),
    )
    return [surface, transform, request], wave


@pytest.mark.parametrize(
    "frequency,floor,override,valid",
    [
        (1, -40, None, True),
        (2, -40, None, False),
        (2, -60, None, True),
        (2, -40, -60, True),
        (2, -60, 0, False),
    ],
)
@pytest.mark.parametrize("ksir", [False, True])
def test_single_bin_rcs_uses_full_band_reference(tmp_path, frequency, floor, override, valid, ksir):
    op = cube()
    objects, wave = scattering_objects(frequency, override, ksir)
    trans = NativeNTFF(op, objects, 1 / 32, 64, [wave], incident_floor_db=floor)
    rng = np.random.default_rng(12)
    sample = rng.normal(size=(op.physical_count, op.n, 6))
    for i in range(64):
        trans.record(sample * wave.amplitude(i / 32), i / 32)
    with h5py.File(tmp_path / "spectrum.h5", "w") as out:
        trans.write(out)
        group = out["ntff/box/frequency/f"]
        assert group["rcs_valid"][0] == valid
        assert group.attrs["rcs_incident_floor_db"] == (floor if override is None else override)
        far = group["far_field/ff"]
        assert np.isfinite(far["fields/rcs"][:]).all() == valid
        np.testing.assert_allclose(far["rcs_co"][:] + far["rcs_cross"][:], far["fields/rcs"][:])


def test_reject_ambiguous_rcs_pml_and_nonfinite_fields():
    op = cube()
    objects, wave = scattering_objects(1)
    for waves, driven in (([wave, wave], False), ([wave], True)):
        with pytest.raises(ValueError, match="exactly one"):
            NativeNTFF(op, objects, 0.1, 5, waves, other_sources=driven)
    with pytest.raises(ValueError, match="PML"):
        NativeNTFF(op, objects, 0.1, 5, [wave], pml_nodes=[0])
    trans = NativeNTFF(op, objects, 0.1, 5, [wave])
    trans.record(np.full((op.physical_count, op.n, 6), np.nan), 0)
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        trans.monitors["f"].currents()


def test_closed_enclosure_checks_physical_walls(tmp_path):
    from gprMax.dgtd.operator import DGOperator
    from gprMax.impedance_surfaces import SurfaceImpedanceModel
    from gprMax.materials import Material
    from tests.dgtd.test_dgtd_coax import native_mesh

    solids = [("Sphere", dict(p1=(x, 0.5, 0.5), r=0.055, material_id="pec")) for x in (0.3, 0.7)]
    for z, wall in ((0.2, "pec"), (0.8, "pmc"), (0.9, "copper")):
        solids.append(("Plate", dict(p1=(0.45, 0.45, z), p2=(0.55, 0.55, z), material_id=wall)))
    mesh = native_mesh(
        tmp_path,
        dict(
            bounds=((0, 0, 0), (1, 1, 1)),
            outer="pec",
            solids=solids,
            impedance_walls=["copper"],
            planes=[],
        ),
    )
    spec = SimpleNamespace(order=2, materials={}, boundaries={}, courant=0.8)
    op = DGOperator(
        mesh,
        spec,
        [Material(0, "free_space")],
        {"copper": SurfaceImpedanceModel("copper", D=2)},
        1,
        1,
    )

    def enclosure(lo, hi):
        surface = g.NTFFSurface(p1=lo, p2=hi, id="box")
        return NativeNTFF(op, [surface, g.NTFFFrequencyTransform("box", "f", [1])], 0.1, 10)

    assert enclosure((0.04,) * 3, (0.96,) * 3).active
    for lo, hi in [
        ((0.04, 0.04, 0.04), (0.6, 0.96, 0.96)),  # second sphere outside
        ((0.04, 0.04, 0.25), (0.96, 0.96, 0.96)),  # PEC sheet outside
        ((0.04,) * 3, (0.96, 0.96, 0.85)),  # impedance sheet outside
        ((0.04,) * 3, (0.96, 0.96, 0.8)),
    ]:  # PMC sheet on box
        with pytest.raises(ValueError, match="strictly enclose"):
            enclosure(lo, hi)


@pytest.mark.parametrize("time_domain", [True, False])
@pytest.mark.parametrize("drive", [g.HertzianDipole, g.MagneticDipole])
def test_closed_surface_encloses_active_dipoles(time_domain, drive):
    op = cube()
    request = (
        g.NTFFTimeFarField(90, 0, "box") if time_domain
        else g.NTFFFrequencyTransform("box", "freq", [0.1])
    )

    def observer(x, *, omit=(), scale=1):
        source = drive((x, 0.5, 0.5), "z", "pulse")
        source._dgtd_scale = scale
        surface = g.NTFFSurface((0.2,) * 3, (0.8,) * 3, "box", omit_faces=omit)
        return NativeNTFF(op, [surface, request, source], 0.025, 400)

    for x in (0.1, 0.2, 0.8, 0.9):
        with pytest.raises(ValueError, match="must strictly enclose"):
            observer(x)
    assert observer(0.5).active
    assert observer(0.1, scale=0).active
    if time_domain:
        with pytest.raises(ValueError, match="time-domain NTFF requires a closed surface"):
            observer(0.1, omit=("x0",))
    else:
        assert observer(0.1, omit=("x0",)).active


def test_disabled_plane_does_not_change_the_source_index():
    objects, wave = scattering_objects(1)
    disabled = SimpleNamespace(**vars(wave), active=False)
    observer = NativeNTFF(cube(), objects, 0.1, 5, [wave, disabled])
    assert observer.single_source
    assert observer.monitors["f"].incident is wave
    with pytest.raises(ValueError, match="plane_wave_index"):
        NativeNTFF(cube(), objects, 0.1, 5, [disabled, wave])


def test_closed_surface_checks_only_driven_network_terminals():
    terminal = g.NetworkTerminal((0.1, 0.5, 0.5), "z", "load", "feed")
    excitation = g.NetworkExcitation("feed", "pulse")
    children = [
        g.NTFFSurface((0.2,) * 3, (0.8,) * 3, "box"),
        g.NTFFFrequencyTransform("box", "freq", [0.1]),
        terminal,
    ]
    assert NativeNTFF(cube(), children, 0.025, 400).active
    with pytest.raises(ValueError, match="strictly enclose NetworkTerminal"):
        NativeNTFF(cube(), [excitation, *children], 0.025, 400)
    excitation._dgtd_scale = 0
    assert NativeNTFF(cube(), [excitation, *children], 0.025, 400).active
