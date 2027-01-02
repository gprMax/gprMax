"""Legacy FDTD virtual guides and inline matched ports have distinct Yee stencils."""

import pytest

import gprMax as g
from gprMax.virtual_waveguide import VirtualWaveguide
from tests.eigenmode.ports.test_matched_port_clearance import _guide


def _use_legacy(scene, number):
    """Replace only the indicated termination in a pair of inline ports."""
    objects = scene.grid_objects
    port = next(obj for obj in objects if isinstance(obj, g.EigenmodePort) and obj.kwargs["port"] == number)
    options = {key: value for key, value in port.kwargs.items() if key != "matched"}
    objects[objects.index(port)] = g.EigenmodePort(**options)
    scene.add(g.VirtualWaveguide(port=number))


def _preview(scene, path):
    g.run(scenes=[scene], outputfile=path, geometry_only=True, hide_progress_bars=True, log_level=40)


def _preview_legacy(scene, path):
    with pytest.warns(FutureWarning, match=r"VirtualWaveguide.*5\.0"):
        _preview(scene, path)


@pytest.mark.integration
@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize("drive", [1, 2])
def test_legacy_port_rejects_flush_material_in_mixed_scene(tmp_path, number, drive):
    """An inline port at the other end cannot opt a legacy guide into one-sided sampling."""
    scene = _guide(0, None, drive)
    start, stop = (0, 0.004) if number == 1 else (0.036, 0.04)
    scene.add(g.Box(p1=(start, 0.002, 0.002), p2=(stop, 0.007, 0.008), material_id="dielectric"))
    _preview(scene, tmp_path / "matched")
    _use_legacy(scene, number)
    with pytest.raises(ValueError, match="locally uniform guide"):
        _preview_legacy(scene, tmp_path / "legacy")


@pytest.mark.integration
@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize("drive", [1, 2])
def test_legacy_port_still_requires_an_internal_plane(tmp_path, number, drive):
    scene = _guide(0, None, drive, exterior=True)
    _use_legacy(scene, number)
    with pytest.raises(ValueError, match="lower domain boundary|lower H plane|internal Yee plane"):
        _preview_legacy(scene, tmp_path / "legacy")


@pytest.mark.integration
def test_legacy_material_averaging_still_reaches_one_cell_beyond_cut(tmp_path):
    scene = _guide(0, None, 1)
    # Port 1 is at x = 4 mm. Both adjacent cells are air, but at x = 3 mm
    # the tangential electric edges include the dielectric in their average.
    scene.add(g.Box(p1=(0, 0.002, 0.002), p2=(0.003, 0.007, 0.008), material_id="dielectric", averaging="y"))
    _preview(scene, tmp_path / "matched")
    _use_legacy(scene, 1)
    with pytest.raises(ValueError, match="locally uniform guide"):
        _preview_legacy(scene, tmp_path / "legacy")


@pytest.mark.integration
@pytest.mark.parametrize("legacy", [1, 2])
def test_legacy_and_matched_stencils_are_per_port(tmp_path, monkeypatch, legacy):
    """Audit both the FDFD mode slice and the auxiliary grid material selection."""
    scene = _guide(0, None, legacy)
    _use_legacy(scene, legacy)
    build = VirtualWaveguide._build_auxiliary_grid
    seen = set()

    def audit(guide):
        grid, port = guide.main_grid, guide.port
        number, plane = port.port_index, port.plane_index
        seen.add(number)
        assert grid._matched_apertures == {3 - legacy}
        # Legacy guides take solids from the detached side, and all six
        # components on the cut. A matched guide takes the device-side cell.
        if number == legacy:
            cell = plane - 1 if port.direction == "+" else plane
            components = [plane] * 6
        else:
            cell = plane if port.direction == "+" else plane - 1
            components = [cell, plane, plane, plane, cell, cell]
        assert guide._solid_plane() == cell
        assert [guide._component_plane(i) for i in range(6)] == components
        assert [port._material_plane(grid, plane, i) for i in range(6)] == components
        return build(guide)

    monkeypatch.setattr(VirtualWaveguide, "_build_auxiliary_grid", audit)
    _preview_legacy(scene, tmp_path / "mixed")
    assert seen == {1, 2}
