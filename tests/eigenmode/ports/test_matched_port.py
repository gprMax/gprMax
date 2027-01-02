"""Inline matching on both solvers and migration of legacy FDTD declarations."""

import warnings
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp_cache import _inputs
from gprMax.dgtd.virtual_guide import configurations
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.hash_cmds_file import get_user_objects
from gprMax.study_identity import fingerprint
from tests.cmds_multiuse.test_eigenmode_subgrid import _subgrid_scene
from tests.eigenmode.ports.test_eigenmode_study import _study, _two_virtual_port_scene
from tests.eigenmode.ports.test_virtual_waveguide_integration import _uniform_waveguide_scene


def _parse(*commands):
    return get_user_objects(
        [
            "#eigenmode_band: wg 4e9 6e9 21",
            "#eigenmode_port: 1 0.01 0.005 0 0.01 0.035 0.01 + 1 auto",
            "#eigenmode_port: 2 0.09 0.005 0 0.09 0.035 0.01 - 1 auto",
            *commands,
        ],
        checkessential=False,
    )


def test_legacy_guide_requires_an_explicit_port():
    with pytest.raises(TypeError, match="port"):
        g.VirtualWaveguide()


def test_legacy_hash_warns_on_build_and_keeps_its_settings(monkeypatch):
    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(general={"solver": "cpu"}, mpi=False))
    grid = FDTDGrid()
    grid.eigenmodeportdefs[1] = object()
    grid.eigenmodeportdefs[2] = object()
    grid.pmls["profiles"]["quiet"] = object()
    objects = _parse("#virtual_waveguide: 1", "#virtual_waveguide: 2 40 10 5 quiet")
    default, custom = [obj for obj in objects if isinstance(obj, g.VirtualWaveguide)]
    with pytest.warns(FutureWarning, match=r"VirtualWaveguide.*removed in gprMax 5\.0.*matched=True"):
        default.build(grid)
    with pytest.warns(
        FutureWarning, match=r"matched=.*length_cells.*40.*pml_cells.*10.*quiet.*#eigenmode_port"
    ):
        custom.build(grid)
    assert not grid.virtual_waveguide_specs[1].matched
    assert grid.virtual_waveguide_specs[2] == g.VirtualWaveguide(2, 40, 10, 5, "quiet").specification()
    with pytest.raises(ValueError, match="already has a virtual waveguide"):
        default.build(grid)


def test_legacy_hash_rejects_duplicates_and_invalid_parameters():
    with pytest.raises(ValueError, match="Duplicate #virtual_waveguide"):
        _parse("#virtual_waveguide: 1", "#virtual_waveguide: 1 40 10 5 quiet")
    with pytest.raises(ValueError, match="#virtual_waveguide requires at least one #eigenmode_port"):
        get_user_objects(["#virtual_waveguide: 1"], checkessential=False)
    for args in ("", "1 35 10 5 quiet extra", "1 30.5"):
        with pytest.raises(ValueError, match="#virtual_waveguide requires"):
            _parse(f"#virtual_waveguide: {args}")


def _port(port=1, **options):
    return g.EigenmodePort(port=port, p1=(0, 0, 0), p2=(0, 1, 1), direction="+", modes=1, **options)


def test_inline_options_bind_an_independent_guide_to_each_port():
    assert _port().matched is None
    assert _port(matched=False).matched is False
    assert _port(matched=True).matched.matched
    assert _port(matched={}).matched == _port(matched=True).matched
    custom = {"length_cells": 41, "pml_cells": 10, "source_clearance_cells": 4, "pml_profile": "quiet"}
    ports = [_port(number, matched=custom) for number in (1, 2)]
    assert "port" not in custom
    custom["length_cells"] = 99
    assert [port.matched.port for port in ports] == [1, 2]
    assert all(port.matched.profile_id == "quiet" for port in ports)
    assert all(port.kwargs["matched"]["length_cells"] == 41 for port in ports)
    assert configurations(ports)[2][1:] == (41, 10, 4)


def test_inline_options_reject_conflicts_and_invalid_types():
    for invalid in ("true", 1, None, g.VirtualWaveguide(port=1)):
        with pytest.raises(TypeError, match="matched must be"):
            _port(matched=invalid)
    for option in ("port", "length", "matched"):
        with pytest.raises(TypeError, match=f"Unknown EigenmodePort matched setting '{option}'"):
            _port(matched={option: 1})
    for invalid in (4, 35.5, True):
        with pytest.raises(ValueError, match="length_cells"):
            _port(matched={"length_cells": invalid})
    with pytest.raises(TypeError, match="pml_profile"):
        _port(matched={"pml_profile": 42})
    with pytest.raises(ValueError, match="open_aperture"):
        _port(matched=True, open_aperture=True)
    with pytest.raises(ValueError, match="launch_offset"):
        _port(matched=True, launch_offset=0.01)
    assert _port(matched=False, launch_offset=0.01).kwargs["launch_offset"] == 0.01
    with pytest.raises(TypeError, match="pml_backing"):
        _port(pml_backing=0.01)


def test_dgtd_cache_uses_bound_guide_settings():
    def key(setting):
        port = _port(matched=setting)
        return fingerprint(_inputs([port], SimpleNamespace(waveforms=[])))

    assert key(True) == key({}) == key({"length_cells": 30})
    assert key(True) != key({"length_cells": 44})
    assert key(True) != key(False)


@pytest.mark.parametrize("guide_first", [True, False])
@pytest.mark.parametrize("matched", [False, True, {"length_cells": 40}])
def test_inline_setting_conflicts_with_separate_guide_in_either_order(monkeypatch, guide_first, matched):
    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(general={"solver": "cpu"}, mpi=False))
    monkeypatch.setattr(g.config, "get_model_config", lambda: SimpleNamespace(mode="3D"))
    grid = FDTDGrid()
    grid.eigenmodeband = object()
    declarations = [_port(matched=matched), g.VirtualWaveguide(port=1)]
    if guide_first:
        declarations.reverse()
    with pytest.raises(ValueError, match="cannot combine matched="):
        g.Scene().build_grid_objects(declarations, grid)
    with pytest.raises(ValueError, match=r"FDTD-only.*5\.0.*matched=True"):
        configurations(declarations)


def test_hash_inline_matched_ports_and_passive_coverage(monkeypatch):
    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(geometry_only=False))
    lines = ["#eigenmode_band: wg 4e9 6e9 21", "#eigenmode_port: 1 0 0 0 0 1 1 + 1 auto"]

    def parse(tail, *extra):
        objects = get_user_objects([lines[0], lines[1] + tail, *extra], checkessential=False)
        return next(o for o in objects if isinstance(o, g.EigenmodePort))

    assert parse(" matched=true").matched.port == 1
    spec = parse(
        " pml_profile=quiet matched=true length_cells=41 pml_cells=10 source_clearance_cells=4"
    ).matched
    assert (
        spec
        == _port(
            matched={
                "length_cells": 41,
                "pml_cells": 10,
                "source_clearance_cells": 4,
                "pml_profile": "quiet",
            }
        ).matched
    )
    assert parse(" matched=true pml_profile=none").matched.profile_id is None
    for prefix in ("", " matched=false"):
        with pytest.raises(ValueError, match="require matched=true"):
            parse(prefix + " length_cells=41", "#eigenmode_excitation: 1 1 auto")
    with pytest.raises(ValueError, match="repeated eigenmode port option"):
        parse(" matched=true pml_cells=10 pml_cells=12")
    assert parse(" matched=false", "#eigenmode_excitation: 1 1 auto").matched is False
    with pytest.raises(ValueError, match="every port has a passive"):
        parse(" matched=false")
    with pytest.raises(ValueError, match="Invalid eigenmode port matched"):
        parse(" matched=maybe")
    with pytest.raises(ValueError, match="repeated eigenmode port option"):
        parse(" matched=true matched=false")
    for choice in ("true", "false"):
        with pytest.raises(ValueError, match="cannot combine"):
            parse(f" matched={choice}", "#virtual_waveguide: 1")


@pytest.mark.integration
@pytest.mark.parametrize("subgrid", [False, True], ids=["yee", "hsg"])
def test_inline_guide_matches_separate_guide_fields(tmp_path, subgrid):
    def solve(inline):
        if subgrid:
            scene, region = _subgrid_scene(virtual_waveguide=True)
            objects = region.children_grid
        else:
            scene = _uniform_waveguide_scene(normal_axis=0, direction="+")
            scene.add(g.OMPThreads(1))
            objects = scene.grid_objects
        if inline:
            guide = next(o for o in objects if isinstance(o, g.VirtualWaveguide))
            objects.remove(guide)
            settings = {k: v for k, v in guide.kwargs.items() if k != "port"}
            port = next(o for o in objects if isinstance(o, g.EigenmodePort))
            objects[objects.index(port)] = g.EigenmodePort(**port.kwargs, matched=settings)
        path = tmp_path / ("inline" if inline else "separate")
        g.run(
            scenes=[scene],
            outputfile=path,
            subgrid=subgrid,
            autotranslate=True,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
        with h5py.File(path.with_suffix(".h5")) as output:
            owner = output["subgrids/fine_grid"] if subgrid else output
            port = owner["eigenmode_ports/port1"]
            return np.stack([port[key][:] for key in ("incident", "outgoing", "S")])

    with pytest.warns(FutureWarning, match=r"VirtualWaveguide.*5\.0.*EigenmodePort"):
        reference = solve(False)
    assert np.all(np.isfinite(reference)) and np.any(reference[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        np.testing.assert_allclose(solve(True), reference, rtol=1e-9, atol=1e-12)


@pytest.mark.integration
def test_study_switches_active_port_with_shared_inline_settings(tmp_path):
    scene, excitation = _two_virtual_port_scene()
    scene.add(g.OMPThreads(1))
    settings = {"length_cells": 14, "pml_cells": 6, "source_clearance_cells": 3}
    scene.grid_objects[:] = [
        g.EigenmodePort(**obj.kwargs, matched=settings) if isinstance(obj, g.EigenmodePort) else obj
        for obj in scene.grid_objects
        if not isinstance(obj, g.VirtualWaveguide)
    ]
    study = _study(excitation)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "matched",
        study=study,
        hide_progress_bars=True,
        log_level=40,
    )
    saved = g.EigenmodeStudyResult.from_hdf5(tmp_path / "matched_study.h5")
    assert saved.coefficient_valid_s.all()
    np.testing.assert_array_equal(saved.channel_ports, (1, 2))
    np.testing.assert_array_equal(saved.s, study.result.s)
    assert "port" not in settings
