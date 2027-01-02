"""A CAD workflow must not initialise a solver or require an optional mesher."""

import subprocess
import sys
from types import SimpleNamespace

import pytest


def test_lightweight_imports():
    code = """
import sys
from gprMax import cad
from gprMax.cad.voxelization import ConversionConfig, convert_step
assert not {'OCP', 'gmsh', 'gprMax.scene', 'gprMax.config', 'gprMax.dgtd',
            'gprMax.grid', 'mpi4py', 'pyvista'} & sys.modules.keys()
assert cad.Assembly().parts == {}
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_duplicate_labels_do_not_overwrite_a_real_name():
    pytest.importorskip("OCP")
    from gprMax.cad.io.step_parser import disambiguate_duplicate_names

    parts = [SimpleNamespace(name=name) for name in ("bolt", "bolt", "bolt_2", "bolt", "bolt_3")]
    disambiguate_duplicate_names(parts)
    assert [p.name for p in parts] == ["bolt", "bolt_4", "bolt_2", "bolt_5", "bolt_3"]
