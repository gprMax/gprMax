"""Each CAD download works independently of the gallery directory."""

import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GALLERY = ROOT / "examples/cad"
SCRIPTS = sorted(p for p in GALLERY.glob("*/*.py") if p.stem == p.parent.name)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_standalone_download(script, tmp_path, monkeypatch):
    pytest.importorskip("OCP")
    monkeypatch.chdir(tmp_path)
    # A default CAD installation does not require a VTK renderer.
    monkeypatch.setitem(sys.modules, "pyvista", None)
    local = tmp_path / script.name
    shutil.copyfile(script, local)
    runpy.run_path(str(local))
    assert local.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_documented_cad_files():
    guide = (ROOT / "docs/source/CAD_examples.rst").read_text(encoding="utf-8")
    assert SCRIPTS
    for script in GALLERY.glob("*/*.py"):
        assert "__main__" not in script.read_text(encoding="utf-8")
        assert f"<../../{script.relative_to(ROOT).as_posix()}>" in guide
    for script in SCRIPTS:
        image = script.with_suffix(".png")
        assert image.is_file()
        assert script.with_name("README.md").is_file()
        assert f".. figure:: ../../{image.relative_to(ROOT).as_posix()}" in guide
        assert f".. literalinclude:: ../../{script.relative_to(ROOT).as_posix()}" in guide
    for name in ("PROBE_FED.stp", "materials.csv", "patch_antenna_geometry.in"):
        asset = GALLERY / "patch_antenna" / name
        assert asset.is_file()
        assert f"<../../{asset.relative_to(ROOT).as_posix()}>" in guide
