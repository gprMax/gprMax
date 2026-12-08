import re
from pathlib import Path

import pytest

from gprMax.toolboxes.Utilities.outputfiles_trace import discover_files


def test_discover_files_only_matches_numbered_series(tmp_path):
    base = tmp_path / "run"
    for name in ("run1.h5", "run2.h5", "run10.h5", "run_wet1.h5", "run_merged.h5"):
        (tmp_path / name).write_text("")

    files = [path.name for path in discover_files(str(base))]

    assert files == ["run1.h5", "run2.h5", "run10.h5"]


def test_discover_files_handles_brackets_in_path(tmp_path):
    directory = tmp_path / "run[1]"
    directory.mkdir()
    base = directory / "out"
    (directory / "out1.h5").write_text("")
    (directory / "out2.h5").write_text("")

    files = [path.name for path in discover_files(str(base))]

    assert files == ["out1.h5", "out2.h5"]
