"""Incident bandwidth travels between meshes; material properties do not."""

import pytest

import gprMax as g


pytestmark = [
    pytest.mark.integration,
    pytest.mark.parametrize("grid_type", (g.SubGridHSG, g.SubGridSHSG)),
]


def _model(grid_type, steps=80):
    scene = g.Scene()
    scene.add(g.Discretisation(p1=(0.002, 0.0025, 0.003)))
    scene.add(g.Domain(p1=(0.102, 0.0925, 0.117)))
    scene.add(g.TimeWindow(iterations=steps))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.OMPThreads(n=1))
    fine = grid_type(p1=(0.022, 0.03, 0.039), p2=(0.04, 0.0525, 0.072), ratio=3, id="fine")
    scene.add(fine)
    return scene, fine


def _build(scene, path, **kwargs):
    g.run(scenes=[scene], outputfile=path, subgrid=True, autotranslate=True,
          geometry_only=True, hide_progress_bars=True, **kwargs)


def _drive(owner, position, kind="contsine", frequency=5e9):
    owner.add(g.Waveform(wave_type=kind, freq=frequency, amp=1, id="pulse"))
    owner.add(g.HertzianDipole(p1=position, polarisation="z", waveform_id="pulse"))


def _target(owner, x, er):
    owner.add(g.Material(er=er, mr=1, se=0, sm=0, id="target"))
    owner.add(g.Box(p1=(x, 0.0375, 0.045), p2=(x + 0.006, 0.0475, 0.057), material_id="target"))


@pytest.mark.parametrize("target", ["fine", "main_grid"])
def test_remote_wave_checks_receiving_material(grid_type, target, tmp_path):
    scene, fine = _model(grid_type)
    if target == "fine":
        _drive(scene, (0.012, 0.0425, 0.051))
        _target(fine, 0.03, 36)
    else:
        _drive(fine, (0.026, 0.0425, 0.051))
        _target(scene, 0.054, 36)
    with pytest.raises(ValueError, match=rf"material 'target'.*grid \[{target}\]"):
        _build(scene, tmp_path / "remote")


def test_report_both_limiting_meshes_and_honour_explicit_override(grid_type, tmp_path):
    scene, fine = _model(grid_type)
    _drive(scene, (0.012, 0.0425, 0.051))
    _target(scene, 0.054, 36)
    _target(fine, 0.03, 64)
    with pytest.raises(ValueError) as exc:
        _build(scene, tmp_path / "both")
    assert "grid [main_grid]" in str(exc.value)
    assert "grid [fine]" in str(exc.value)
    _build(scene, tmp_path / "override", allow_underresolved=True)


def test_highest_band_reaches_a_sibling_grid(grid_type, tmp_path):
    scene, fine = _model(grid_type)
    other = grid_type(p1=(0.064, 0.03, 0.039), p2=(0.082, 0.0525, 0.072), ratio=3, id="other")
    scene.add(other)
    _drive(scene, (0.012, 0.0425, 0.051), frequency=1e9)
    _drive(fine, (0.026, 0.0425, 0.051))
    _target(other, 0.068, 36)
    with pytest.raises(ValueError, match=r"material 'target'.*grid \[other\]"):
        _build(scene, tmp_path / "sibling")


def test_fine_material_is_not_checked_at_coarse_spacing(grid_type, tmp_path):
    scene, fine = _model(grid_type)
    _drive(scene, (0.012, 0.0425, 0.051))
    fine.add(g.Waveform(wave_type="contsine", freq=100e9, amp=0, id="passive"))
    # At the 20 GHz band edge: 3.75 cells on the fine grid vs 1.25 if
    # this material were mistakenly attributed to the main grid.
    _target(fine, 0.03, 16)
    _build(scene, tmp_path / "resolved")


def test_full_fine_record_is_used_for_the_fft(grid_type, tmp_path):
    scene, fine = _model(grid_type, 90)
    _drive(fine, (0.026, 0.0425, 0.051), "ricker", 7e9)
    _target(fine, 0.03, 64)
    # Inspecting 90 instead of 270 fine samples falsely reports truncation.
    with pytest.raises(ValueError, match=r"material 'target'.*grid \[fine\]"):
        _build(scene, tmp_path / "local")
