"""Verify phase, amplitude and geometry in native saved radiation integrals."""

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.native_ntff import NativeNTFF
from gprMax.dgtd.waves2d import Waves2D
from tests.dgtd.test_dgtd_native_ntff import cube
from tests.dgtd.test_ports2d import _operator, needs_gmsh

FIELDS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _write_3d(path, omit, region=""):
    op = cube()
    objects = [
        g.NTFFSurface(
            p1=(0.1, 0.1, 0.1),
            p2=(0.9, 0.9, 0.9),
            id="box",
            origin=(0.22, 0.37, 0.45),
            omit_faces=omit,
        ),
        g.NTFFFrequencyTransform("box", "freq", (0.1, 0.3)),
        g.NTFFFarField(
            theta=[30, 30, 75, 75],
            phi=[15, 35, 15, 35],
            transform_id="freq",
            id="cut",
            outputs=FIELDS,
        ),
    ]
    transform = NativeNTFF(op, objects, 0.1, 8)
    rng = np.random.default_rng(11)
    for i in range(8):
        transform.record(rng.normal(size=(op.physical_count, op.n, 6)), 0.1 * i)
    with h5py.File(path, "w") as h5:
        transform.write(h5.create_group(region) if region else h5)


@pytest.mark.parametrize("omit,region", [((), ""), (("z0",), "dgtd"), ((), "/dgtd/right")])
def test_saved_box(tmp_path, omit, region):
    path = tmp_path / "field.h5"
    _write_3d(path, omit, region)
    prefix = f"{region}/ntff/" if region else ""
    saved = g.evaluate_saved_surface_dft(path, prefix + "freq", [30, 75], [15, 35])
    assert saved.mathematically_closed == (not omit)
    np.testing.assert_allclose(saved.origin, [0.22, 0.37, 0.45])
    with h5py.File(path, "r") as h5:
        group = h5[prefix or "ntff/"]["box/frequency/freq/far_field/cut/fields"]
        for key, value in saved.range_normalized_fields.items():
            assert np.max(abs(value)) > 1e-6
            np.testing.assert_allclose(value, group[key][:], atol=1e-14)
    delta = np.array([0.1, 0.05, 0.02])
    shifted = g.evaluate_saved_surface_dft(
        path, prefix + "box/frequency/freq", [30, 75], [15, 35], origin=saved.origin + delta
    )
    phase = np.exp(-2j * np.pi * saved.frequencies[:, None] * (saved.directions @ delta))
    for key in FIELDS:
        np.testing.assert_allclose(
            shifted.range_normalized_fields[key],
            saved.range_normalized_fields[key] * phase,
            atol=1e-14,
        )


def test_legacy_and_invalid_surface(tmp_path):
    path = tmp_path / "field.h5"
    _write_3d(path, ())
    with h5py.File(path, "r+") as h5:
        group = h5["ntff/box/frequency/freq"]
        for attr in ("origin", "range_exponent", "green_radial_sign", "closure"):
            del group.attrs[attr]
    with pytest.raises(ValueError, match="origin"):
        g.evaluate_saved_surface_dft(path, "freq", [30], [15])
    result = g.evaluate_saved_surface_dft(path, "freq", [30], [15], origin=(0, 0, 0))
    assert result.closure == "unknown" and not result.mathematically_closed
    with h5py.File(path, "r+") as h5:
        group = h5["ntff/box/frequency/freq/surface_dft"]
        del group["electric_current"]
        group["electric_current"] = np.ones((1, 1, 3), complex)
    with pytest.raises(ValueError, match="electric_current"):
        g.evaluate_saved_surface_dft(path, "freq", [30], [15], origin=(0, 0, 0))
    with h5py.File(path, "r+") as h5:
        h5["ntff/box/frequency/freq"].attrs["green_radial_sign"] = "wrong"
    with pytest.raises(ValueError, match="convention"):
        g.evaluate_saved_surface_dft(path, "freq", [30], [15], origin=(0, 0, 0))


@needs_gmsh
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_saved_contour(tmp_path, monkeypatch, family):
    objects = [
        g.NTFFSurface(p1=(0.10, 0.06, np.inf), p2=(0.50, 0.34, np.inf), id="box"),
        g.NTFFFrequencyTransform("box", "freq", [1e9, 2e9]),
        g.NTFFFarField(theta=90, phi=[5, 37, 78], transform_id="freq", id="cut", outputs=FIELDS),
    ]
    op = _operator(monkeypatch, family, objects)
    waves = Waves2D(op, objects, {}, 5e-12, 2)
    rng = np.random.default_rng(11)
    for i in range(2):
        waves.sample(rng.normal(size=(op.k, op.n, 3)), i)
    path = tmp_path / "contour.h5"
    with h5py.File(path, "w") as h5:
        waves.write(h5, 2)
    saved = g.evaluate_saved_surface_dft(path, "freq", 90, [5, 37, 78])
    assert saved.mathematically_closed
    with h5py.File(path, "r") as h5:
        group = h5["ntff/box/frequency/freq/far_field/cut/fields"]
        assert np.max(abs(group["Ez" if family == "TM" else "Hz"][:])) > 0
        for key, value in saved.range_normalized_fields.items():
            np.testing.assert_allclose(value, group[key][:], atol=1e-24)
    with pytest.raises(ValueError, match="in-plane"):
        g.evaluate_saved_surface_dft(path, "freq", 81, 21)
