"""Keep the Sphinx documentation build working without ReFrame."""

import runpy
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def test_sphinx_excludes_reframe_pages_when_reframe_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "reframe", None)
    config = runpy.run_path(str(ROOT / "docs/source/conf.py"))
    assert config["exclude_patterns"] == [
        "reframe_test_suite.rst",
        "developer_reference/reframe_tests.tests.*",
    ]
    assert set(config["suppress_warnings"]) == {"toc.excluded", "ref.doc"}


def test_sphinx_keeps_reframe_pages_when_reframe_is_available(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "reframe", types.ModuleType("reframe"))
    config = runpy.run_path(str(ROOT / "docs/source/conf.py"))
    assert config["exclude_patterns"] == []
    assert "suppress_warnings" not in config
