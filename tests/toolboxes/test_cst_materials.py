"""Exercise CST history, DGTD constitutive laws and the assembled time-domain operator."""

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax import config
from gprMax.dgtd.runtime import _local_materials
from gprMax.dispersion import (
    complex_relative_permeability,
    complex_relative_permittivity,
)
from gprMax.toolboxes.cst import build_scene, read_project
from gprMax.toolboxes.cst.materials import add_materials
from tests.toolboxes.test_cst import HISTORY, _project


def _file(tmp_path, properties):
    start = HISTORY.index("With Material")
    stop = HISTORY.index("End With", start)
    block = (
        'With Material\n.Reset\n.Name "board"\n.Type "Normal"\n'
        + properties
        + "\n.Create\n"
    )
    return _project(tmp_path, HISTORY[:start] + block + HISTORY[stop:])


def _model(tmp_path, properties):
    return read_project(_file(tmp_path, properties))


def test_published_multi_material_history(tmp_path):
    path = (
        Path(__file__).resolve().parents[2]
        / "testing/other_codes/cst/dgtd/materials.txt"
    )
    model = read_project(_project(tmp_path, path.read_text(encoding="utf-8")))
    assert len(model.solids) == 12
    assert len(model.materials) == 11
    assert model.materials["mixed"]["density"] == 1500
    assert model.materials["sheet"] == {"resistance": 25}
    assert [p["dispersion"]["model"] for p in model.materials["diagonal"]["axes"]] == [
        "debye",
        "lorentz",
        "drude",
    ]
    assert model.materials["table"]["electric_fit"]["samples"] == 3
    assert model.materials["substrate"]["electric_fit"]["samples"] == 81
    with pytest.warns(UserWarning, match="zero-thickness"):
        region = build_scene(
            model, order=2, max_size=0.006, pml=0.012, duration=10e-9, points=5
        ).dgtd_domain
    assert len(region.solids) == 12


def test_cst_folder_and_generated_axis_ids_cannot_collide(tmp_path):
    replacement = """
With Material
 .Name "board"
 .Folder "group"
 .Type "Anisotropic"
 .EpsilonX "2"
 .EpsilonY "3"
 .EpsilonZ "4"
End With
With Material
 .Name "group_board_x"
 .Type "Normal"
End With
Solid.ChangeMaterial "patch:substrate", "group/board"
"""
    model = read_project(_project(tmp_path, HISTORY + replacement))
    region = build_scene(model).dgtd_domain
    axes = next(d["material_ids"] for _, d in region.solids if "material_ids" in d)
    assert axes == ["group_board_x_", "group_board_y", "group_board_z"]


def test_table_selects_frequency_range_and_excludes_disabled_rows(tmp_path):
    props = """.UseGeneralDispersionEps "True"
.UseOnlyDataInSimFreqRangeNthModelEps "True"
.AddDispersionFittingValueEps "1","9","0.9","1"
.AddDispersionFittingValueEps "2" ,  "4","0","1"
.AddDispersionFittingValueEps "2.5","7","0.3","0"
.AddDispersionFittingValueEps "3","4","0","1"
"""
    board = _model(tmp_path, props).materials["board"]
    assert board["electric_fit"]["samples"] == 2
    assert board["er"] == 4 and board["se"] == 0 and "dispersion" not in board


@pytest.fixture
def media(monkeypatch, tmp_path):
    """Build the materials as DGTD does, without a mesh or time loop."""
    settings = SimpleNamespace(dispersive_averaging=False, materials={"maxpoles": 0})
    monkeypatch.setattr(config, "get_model_config", lambda: settings)
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=dict(e0=epsilon_0, m0=mu_0))
    )

    def build(props):
        region = build_scene(_model(tmp_path, props)).dgtd_domain
        grid = SimpleNamespace(materials=[], surface_impedance_models={})
        return _local_materials(grid, region)

    return build


def test_hf_sections_material_units_and_disabled_properties(media):
    (law,) = media("""
.FrqType "all"
.MaterialUnit "Frequency","MHz"
.Rho "1750"
.FrqType "static"
.Type "Nonlinear"
.Epsilon "600"
.FrqType "hf"
.Type "Normal"
.Epsilon "width/2"
.Mu "1.1"
.TanD "0.02"
.TanDFreq "f*1000"
.TanDGiven "True"
.TanDModel "ConstKappa"
.Sigma "inactive_sigma"
.TanDMGiven "False"
.TanDM "inactive_magnetic_loss"
.SigmaM "0.15"
.UseGeneralDispersionEps "False"
.AddDispersionFittingValueEps "1","4","4","1"
""")
    assert law.mass_density == 1750
    assert law.se == pytest.approx(2 * np.pi * 2.5e9 * epsilon_0 * 4 * 0.02)
    assert law.sm == 0.15
    assert law.mr == 1.1


def test_anisotropic_conductivity_and_magnetic_tangent(media):
    axes = media("""
.Type "Anisotropic"
.EpsilonX "1"
.EpsilonY "2"
.EpsilonZ "3"
.MueX "2"
.MuY "1.2"
.MuZ "1.5"
.KappaX "0.1"
.SigmaY "0.2"
.KappaZ "0.3"
.SetMaterialUnit "GHz","mm"
.TanDMGiven "True"
.TanDMFreq "2.5"
.TanDMX "0.02"
.TanDMY "0.04"
.TanDMZ "0"
.TanDMModel "ConstSigma"
.Rho "800"
""")
    assert [m.er for m in axes] == [1, 2, 3]
    assert [m.se for m in axes] == [0.1, 0.2, 0.3]
    assert [m.mass_density for m in axes] == [800] * 3
    np.testing.assert_allclose(
        [m.sm for m in axes], 2 * np.pi * 2.5e9 * mu_0 * np.array([0.04, 0.048, 0])
    )


@pytest.mark.parametrize(
    "model,coefficients,response",
    [
        ("Debye1st", ["6", "4e-11"], lambda s: 4 / (1 + 4e-11 * s)),
        (
            "Debye2nd",
            ["6", "3", "4e-11", "8e-12"],
            lambda s: 4 / (1 + 4e-11 * s) + 1 / (1 + 8e-12 * s),
        ),
        (
            "Lorentz",
            ["5", "2*pi*f*1e9", "4e9"],
            lambda s: 3 * (5e9 * np.pi) ** 2 / ((5e9 * np.pi) ** 2 + 4e9 * s + s * s),
        ),
        (
            "Drude",
            ["2*Pi*1e9", "9e8"],
            lambda s: (2 * np.pi * 1e9) ** 2 / (s * (s + 9e8)),
        ),
        ("General1st", ["2e10", "3e10"], lambda s: 3e10 / (s + 2e10)),
        (
            "General2nd",
            ["9e20", "4e9", "1.8e21", "0"],
            lambda s: 1.8e21 / (s * s + 4e9 * s + 9e20),
        ),
        ("General2nd", ["0", "9e8", "4e19", "0"], lambda s: 4e19 / (s * (s + 9e8))),
    ],
)
def test_analytic_response_including_conductivity(media, model, coefficients, response):
    props = f'.DispModelEps "{model}"\n.EpsInfinity "2"\n.Kappa "0.01"'
    for i, value in enumerate(coefficients, 1):
        props += f'\n.DispCoeff{i}Eps "{value}"'
    (law,) = media(props)
    f = np.linspace(2e9, 3e9, 47)
    s = 2j * np.pi * f
    np.testing.assert_allclose(
        complex_relative_permittivity(law, f),
        2 + response(s) + 0.01 / (s * epsilon_0),
        rtol=1e-12,
    )


def test_repeated_poles_and_conductivity(media):
    (law,) = media("""
.DispModelEps "General"
.EpsInfinity "2"
.AddDispEpsPole1stOrder "0","1e8"
.AddDispEpsPole1stOrder "2e10","3e10"
.AddDispEpsPole1stOrder "4e10","4e10"
""")
    assert law.poles == 2
    assert law.se == pytest.approx(epsilon_0 * 1e8)
    np.testing.assert_allclose(law.deltaer, [1.5, 1])


def test_real_tand_and_magnetic_samples(media):
    props = """.UseGeneralDispersionEps "True"
.UseGeneralDispersionMu "True"
.DispersiveFittingFormatEps "Real_Tand"
.MaterialUnit "Frequency","MHz" """
    for f in (3000, 2500, 2000):
        props += f'\n.AddDispersionFittingValueEps "{f}",\t"4,2",\t"{10 / f}", "2"'
        props += f'\n.AddGeneralDispersionValueMu "{f}","1.5","{40 / f}"'
    (law,) = media(props)
    frequencies = np.linspace(2e9, 3e9, 30)
    np.testing.assert_allclose(
        complex_relative_permittivity(law, frequencies),
        4.2 * (1 - 1j * 1e7 / frequencies),
    )
    np.testing.assert_allclose(
        complex_relative_permeability(law, frequencies), 1.5 - 1j * 4e7 / frequencies
    )


def test_diagonal_table_axes(media):
    axes = media("""
.Type "Anisotropic"
.UseGeneralDispersionEps "True"
.AddDispersionFittingValueXYZEps "2","2","0","3","0.03","4","0","1"
.AddDispersionFittingValueXYZEps "3","2","0","3","0.02","4","0","1"
""")
    np.testing.assert_allclose([m.er for m in axes], [2, 3, 4])
    np.testing.assert_allclose(
        [m.se for m in axes], [0, 2 * np.pi * epsilon_0 * 6e7, 0], atol=1e-13
    )


@pytest.mark.parametrize(
    "response",
    [
        lambda s: 2.4 + 2 / (1 + s * 7e-11),
        lambda s: 2.4 + 2e20 / (s * s + s * 3e9 + 2.5e20),
        lambda s: 2.4 + 3e20 / (s * (s + 2e9)),
    ],
    ids=["relaxation", "resonance", "plasma"],
)
def test_passive_table_fit_at_unseen_frequencies(media, response):
    props = '.UseGeneralDispersionEps "True"'
    for f in np.linspace(2, 3, 21):
        v = response(2j * np.pi * f * 1e9)
        props += f'\n.AddDispersionFittingValueEps "{f}","{v.real}","{-v.imag}","1"'
    (law,) = media(props)
    f = np.linspace(2.005e9, 2.995e9, 73)
    actual = complex_relative_permittivity(law, f)
    assert np.all(actual.imag <= 0)
    np.testing.assert_allclose(actual, response(2j * np.pi * f), rtol=0.005)


def test_inspect_constant_tangent_fit(tmp_path, capsys):
    from gprMax.toolboxes.cst import __main__ as cli

    path = _file(
        tmp_path,
        '.Epsilon "4.3"\n.TanDGiven "True"\n.TanD "0.025"\n.TanDModel "ConstTanD"',
    )
    cli.main([str(path), "--inspect"])
    board = json.loads(capsys.readouterr().out)["materials"]["board"]
    assert board["dispersion"]["model"] == "debye"
    report = board["electric_fit"]
    assert report["frequency_hz"] == [2e9, 3e9]
    assert report["max_relative_error"] < 0.005
    assert report["max_scaled_loss_error"] < 0.01


def test_wall_laws(tmp_path):
    for props, expected in [
        ('.Type "Ohmic Sheet"\n.OhmicSheetImpedance "25","0"', dict(resistance=25)),
        ('.Type "Lossy metal"\n.Mu "1.25"\n.Sigma "5e6"', dict(conductivity=4e6)),
    ]:
        assert _model(tmp_path, props).materials["board"] == expected
    props = '.SetTabulatedSurfaceImpedanceModel "Opaque"'
    for f in [2, 2.5, 3]:
        r = np.sqrt(np.pi * mu_0 * f * 1e9 / 5.8e7)
        props += f'\n.AddTabulatedSurfaceImpedanceFittingValue "{f}","{r}","{r}","1"'
    assert _model(tmp_path, props).materials["board"]["conductivity"] == pytest.approx(
        5.8e7
    )


@pytest.mark.parametrize(
    "props,message",
    [
        ('.DispModelMu "Drude"', "magnetic pole"),
        ('.Type "Anisotropic"\n.ReferenceCoordSystem "Solid"', "global Cartesian"),
        ('.Type "Nonlinear"', "material type"),
        ('.Type "Lossy Metal"\n.Kappa "5e7"\n.LossyMetalSIRoughness "1"', "roughness"),
        ('.TanDGiven "True"\n.TanD "0.03"', "tandfreq"),
        ('.Sigma "-1"', "Negative conductivity"),
        (
            '.DispModelEps "Debye1st"\n.DispCoeff1Eps "4"\n.DispCoeff2Eps "-1"',
            "Debye poles",
        ),
        (
            '.DispModelEps "Lorentz"\n.DispCoeff1Eps "2"\n.DispCoeff2Eps "3"\n.DispCoeff3Eps "7"',
            "damping",
        ),
        ('.DispModelEps "General"\n.AddDispEpsPole2ndOrder "0","3"', "argument count"),
        (
            '.UseGeneralDispersionEps "True"\n.AddGeneralDispersionValueEps "2","4","0.1"',
            "cover",
        ),
        (
            '.UseGeneralDispersionEps "True"\n.AddGeneralDispersionValueEps "2","4","-0.1"',
            "nonnegative",
        ),
        (
            '.UseGeneralDispersionMu "True"\n.AddGeneralDispersionValueMu "2","2","0.2"\n.AddGeneralDispersionValueMu "3","5","0.8"',
            "No accurate passive DGTD magnetic",
        ),
        ('.SetTabulatedSurfaceImpedanceModel "Transparent"', "opaque"),
        ('.Type "Ohmic sheet"\n.OhmicSheetImpedance "50","1"', "purely resistive"),
    ],
)
def test_unsupported_material_is_named(tmp_path, props, message):
    with pytest.raises(ValueError, match=f"CST material 'board'.*{message}"):
        _model(tmp_path, props)


def test_three_dispersive_axes_match_native_dgtd(tmp_path):
    pytest.importorskip("gmsh")
    from tests.dgtd.test_bulk_materials import add_axes

    model = _model(
        tmp_path,
        """
.Type "Anisotropic"
.MuY "1.1"
.MuZ "1.2"
.KappaY "0.003"
.KappaZ "0.006"
.DispModelEps "General"
.EpsInfinityX "2"
.EpsInfinityY "3"
.EpsInfinityZ "4"
.AddDispEpsPole1stOrderX "2.5e10","5e10"
.AddDispEpsPole2ndOrderY "(4*pi*1e9)^2","6e8","(4*pi*1e9)^2","0"
.AddDispEpsPole2ndOrderZ "0","3e8","(2*pi*1e9)^2","0"
""",
    )
    region = build_scene(model).dgtd_domain
    assert next(d["material_ids"] for _, d in region.solids if "material_ids" in d) == [
        "board_x",
        "board_y",
        "board_z",
    ]

    def run(name):
        dims = (0.01,) * 3
        region = g.DGTDDomain((0,) * 3, dims)
        if name == "cst":
            axes = add_materials(region, model)["board"]
        else:
            add_axes(region)
            axes = dict(material_ids=["axis0", "axis1", "axis2"])
        region.add(g.Box(p1=(0,) * 3, p2=dims, **axes))
        region.add(g.Box(p1=(0.003,) * 3, p2=(0.007,) * 3, tag="drive", **axes))
        region.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
        for axis in "xyz":
            region.add(
                g.VoltageSource(
                    gap="drive",
                    polarisation=axis,
                    resistance=200,
                    waveform_id="pulse",
                    id=axis,
                )
            )
        region.add(g.DGTDMesh(max_frequency=2.2e9, max_size=0.004))
        region.add(g.PMLThickness(thickness_m=0.001))
        region.add(g.DGTDSolver(time_integrator="lts-ab3"))
        scene = g.Scene()
        scene.add(g.OMPThreads(n=2))
        scene.add(g.TimeWindow(iterations=30))
        scene.add(region)
        g.run(
            scenes=[scene],
            outputfile=tmp_path / name,
            hide_progress_bars=True,
            cpu_precision="double",
            log_level=40,
        )
        with h5py.File(tmp_path / (name + ".h5")) as h:
            return [
                h["dgtd/final_fields"][:],
                *(h[f"ports/{axis}/Vtotal"][:] for axis in "xyz"),
            ]

    for imported, reference in zip(run("cst"), run("native")):
        assert np.isfinite(imported).all() and np.any(imported)
        np.testing.assert_allclose(imported, reference, atol=1e-12, rtol=1e-11)
