"""A valid final basename must also work with transactional output staging."""

import os

import numpy as np
import pytest

from gprMax.toolboxes.Utilities.output_paths import atomic_output_path
from gprMax.toolboxes.Utilities.outputfiles_dt1 import write_dt1
from gprMax.toolboxes.Utilities.outputfiles_trace import TraceRecord


@pytest.fixture
def long_base(tmp_path):
    if not hasattr(os, "pathconf"):
        pytest.skip("Requires a filesystem reporting its component length limit")
    limit = os.pathconf(tmp_path, "PC_NAME_MAX")
    if not 64 <= limit <= 1024:
        pytest.skip("No suitable finite filename limit")
    return tmp_path / ("x" * (limit - len(".DT1")))


def test_atomic_output_near_name_limit(long_base):
    output = long_base.with_suffix(".sgy")
    output.write_bytes(b"old")
    with atomic_output_path(output) as staged:
        assert staged.name == output.name
        staged.write_bytes(b"new")
        assert output.read_bytes() == b"old"

    assert output.read_bytes() == b"new"
    assert list(output.parent.iterdir()) == [output]


def test_dt1_overwrite_near_name_limit(long_base):
    dt1 = long_base.with_suffix(".DT1")
    hd = long_base.with_suffix(".HD")
    dt1.write_bytes(b"previous data")
    hd.write_bytes(b"previous header")
    record = TraceRecord(np.array([0.0, 1.0]), (0, 0, 0), (1, 0, 0), "scan.h5")

    write_dt1(
        [record],
        long_base,
        dt=1e-10,
        time_offset=0.0,
        component="Ez",
        receiver=1,
        source_path="srcs/src1",
        overwrite=True,
    )

    assert len(dt1.read_bytes()) == 128 + 2 * 2
    assert "GPRMAX COMPONENT = Ez" in hd.read_text()
    assert set(long_base.parent.iterdir()) == {dt1, hd}
