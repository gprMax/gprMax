"""Planar propagation from collocated DG traces with and without a PEC end."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.bulk import BulkMedia
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.materials import Material
from tests.dgtd.test_dgtd_native_ntff import cube


def slab(axis="z", er=2.25):
    idx = "xyz".index(axis)
    op = cube(layer=idx)
    group = (op.xyz[:, :, idx].mean(axis=1) < 0.5).astype(int)
    materials = [Material(0, "air"), Material(1, "ground")]
    materials[1].er = er
    op.bulk = BulkMedia(
        dict(tet_names=["air", "ground"], tet_group=group),
        SimpleNamespace(solid_cad=None, materials={}),
        materials,
        epsilon_0,
        mu_0,
    )
    op.medium = op.bulk.medium
    return op


def declarations(axis="z", *, theta=(20, 160), phi=20, pec=False, time=True):
    ids = ["air", "ground"]
    interfaces = [0.5]
    lo = [0.1] * 3
    omitted = []
    outputs = ["Ex", "Etheta", "Hy", "Hphi", "directivity"]
    if pec:
        ids.append("pec")
        interfaces.append(0.0)
        lo["xyz".index(axis)] = 0.0
        omitted = [axis + "0"]
    else:
        outputs.extend(["exterior_power", "exterior_maximum"])
    children = [
        g.NTFFSurface(lo, [0.9] * 3, "box", omit_faces=omitted),
        g.NTFFLayeredBackground("stack", axis, ids, interfaces),
        g.NTFFLayeredFrequencyTransform("box", "f", "stack", [1e8]),
        g.NTFFFarField(theta, phi, "f", outputs=outputs),
    ]
    if time:
        children.extend(
            [
                g.NTFFLayeredTimeTransform("box", "t", "stack"),
                g.NTFFLayeredTimeFarField(theta, phi, "t", outputs=outputs[:4]),
            ]
        )
    return children


def _compare_time(path, convert=lambda state: state, *, pec=False):
    op = slab()
    theta = [20] if pec else [20, 160]
    dt = 5e-11
    steps = 4001 if pec else 601
    observer = NativeNTFF(op, declarations(theta=theta, pec=pec), dt, steps)
    field = np.random.default_rng(31).normal(size=(op.physical_count, op.n, 6))
    for i in range(steps):
        time = i * dt
        observer.record(convert(field * np.exp(-(((time - 0.5 * dt * steps) / 1.5e-9) ** 2))), time)
    with h5py.File(path, "w") as h5:
        observer.write(h5)
        root = h5["ntff/box"]
        pattern = root["frequency/f/far_field/ff1"]
        assert pattern["maximum_directivity"][0] >= np.max(pattern["fields/directivity"][0])
        assert "observation_medium" in pattern.attrs
        transient = root["time_far_field/ff1"]
        assert np.all(transient["impulse_counts"][:] >= 0)
        assert transient.attrs["transform_id"] == "t"
        np.testing.assert_allclose(
            transient["observation_impedance"][:], pattern["observation_impedance"][0]
        )
        if not pec:
            regions = pattern["exterior_regions"]
            power = sum(
                regions[side + "_axis/radiated_power"][:] for side in ("positive", "negative")
            )
            np.testing.assert_allclose(power, pattern["radiated_power"][:])
        t = transient["times"][:]
        reference = {}
        for component in ("Ex", "Etheta", "Hy", "Hphi"):
            record = transient[f"fields/{component}"][:]
            ref = pattern[f"fields/{component}"][0]
            assert np.all(abs(ref) > 1e-14)
            value = dt * (record @ np.exp(-2j * np.pi * 1e8 * t))
            np.testing.assert_allclose(value, ref, rtol=1e-3)
            reference[component] = ref
    saved = g.evaluate_saved_surface_dft(path, "f", theta, 20)
    for component in ("Ex", "Hy"):
        np.testing.assert_allclose(
            saved.range_normalized_fields[component][0], reference[component]
        )


def test_zero_layered_power_has_no_peak_angle(tmp_path):
    op = slab()
    observer = NativeNTFF(op, declarations(time=False), 1e-10, 2)
    observer.record(np.zeros((op.physical_count, op.n, 6)), 0)
    with h5py.File(tmp_path / "dark.h5", "w") as h5:
        observer.write(h5)
        pattern = h5["ntff/box/frequency/f/far_field/ff1"]
        for side in ("positive_axis", "negative_axis"):
            region = pattern["exterior_regions"][side]
            for name in ("maximum_directivity", "maximum_theta", "maximum_phi"):
                assert np.isnan(region[name][0])


@pytest.mark.parametrize("pec", [True, False])
def test_layered_time_spectrum_and_replay(tmp_path, pec):
    _compare_time(tmp_path / "layered.h5", pec=pec)


@pytest.mark.parametrize("axis,phi", [("x", [0, 180]), ("y", [90, 270])])
def test_rotated_uniform_stack_reduces_to_homogeneous(axis, phi, tmp_path):
    op = slab(axis, er=1.0)
    children = declarations(axis, theta=90, phi=phi, time=False)
    children += [
        g.NTFFFrequencyTransform("box", "hom", [1e8]),
        g.NTFFFarField(90, phi, "hom", outputs=["Etheta", "Hphi", "directivity"]),
    ]
    observer = NativeNTFF(op, children, 1e-10, 2)
    observer.record(np.random.default_rng(8).normal(size=(op.physical_count, op.n, 6)), 0)
    with h5py.File(tmp_path / "rotated.h5", "w") as h5:
        observer.write(h5)
        root = h5["ntff/box/frequency"]
        for key in ("Etheta", "Hphi", "directivity"):
            np.testing.assert_allclose(
                root[f"f/far_field/ff1/fields/{key}"][:],
                root[f"hom/far_field/ff1/fields/{key}"][:],
                rtol=1e-8,
            )


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (dict(theta=90), "grazing"),
        (dict(pec=True, theta=170), "PEC termination"),
        (dict(axis="x"), "match the layered background"),
    ],
)
def test_invalid_layered_configuration(kwargs, expected):
    with pytest.raises(ValueError, match=expected):
        NativeNTFF(slab(), declarations(**kwargs), 1e-10, 2)


@pytest.mark.gpu
def test_layered_time_cuda(tmp_path, gpu_device):
    import pycuda.driver as cuda
    from pycuda.gpuarray import to_gpu

    cuda.init()
    context = cuda.Device(gpu_device).make_context()
    try:
        _compare_time(tmp_path / "cuda.h5", to_gpu)
    finally:
        context.pop()
        context.detach()


@pytest.mark.parametrize(
    "name,value", [("max_impulses", 1), ("max_impulses", 5.5), ("impulse_tolerance", 0)]
)
def test_invalid_impulse_controls(name, value):
    objects = declarations()
    setattr(objects[-2], name, value)
    with pytest.raises(ValueError, match=name):
        NativeNTFF(slab(), objects, 1e-10, 200)


def test_unknown_material_and_lossy_exterior_rejected():
    op = slab()
    objects = declarations(time=False)
    objects[1] = g.NTFFLayeredBackground("stack", "z", ["air", "unknown"], [0.5])
    with pytest.raises(ValueError, match="Unknown DGTD layered material"):
        NativeNTFF(op, objects, 1e-10, 2)
    op.bulk.materials_by_id["ground"].se = 0.05
    with pytest.raises(ValueError, match="lossless"):
        NativeNTFF(op, declarations(time=False), 1e-10, 2)


def test_exterior_efficiencies_use_full_port_power(tmp_path):
    op = slab()
    objects = declarations(time=False)
    objects[-1].outputs.extend(["exterior_efficiency", "radiation_efficiency"])
    objects.append(g.NTFFAntennaPorts(transform_id="f", port_ids=("port1",)))
    observer = NativeNTFF(op, objects, 1e-10, 2)
    observer.record(np.random.default_rng(8).normal(size=(op.physical_count, op.n, 6)), 0)
    with h5py.File(tmp_path / "ports.h5", "w") as h5:
        port = h5.create_group("eigenmode_ports/port1")
        port.attrs["IsSource"] = True
        port["frequency"] = [1e8]
        port["incident"] = [[2.0]]
        port["outgoing"] = [[1.0]]
        port.attrs.update(ModeIndices=[1], ExcitationModes=[1])
        for key in ("power_wave_valid", "coefficient_valid", "incident_valid", "power_basis_valid"):
            port[key] = [[True]]
        port["power_matrix_valid"] = [True]
        port["power_matrix"] = port["electric_cross_power_matrix"] = [[[1.0]]]
        observer.write(h5)
        pattern = h5["ntff/box/frequency/f/far_field/ff1"]
        total = 0
        for name in ("positive_axis", "negative_axis"):
            region = pattern["exterior_regions"][name]
            power = region["radiated_power"][:]
            np.testing.assert_allclose(region["accepted_coupling_efficiency"][:], power / 3)
            np.testing.assert_allclose(region["realized_coupling_efficiency"][:], power / 4)
            total += power / 3
        np.testing.assert_allclose(pattern["fields/radiation_efficiency"][:], total)


@pytest.mark.gpu
def test_metal_direct_time_projection(tmp_path, metal_dgtd_device):
    from gprMax.dgtd.metal import Metal

    op = slab()
    op.k, op.nf = op.physical_count, op.ref.faces.shape[1]
    backend = Metal.standalone(op, metal_dgtd_device)
    _compare_time(tmp_path / "metal.h5", backend.buffer)
