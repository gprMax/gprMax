"""Receiver metadata follows the selected trace in the first input file."""

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.outputfiles_dt1 import export_dt1
from gprMax.toolboxes.Utilities.outputfiles_seg2 import export_seg2
from gprMax.toolboxes.Utilities.outputfiles_segy import export_segy


@pytest.fixture
def scans(tmp_path):
    files = [tmp_path / "scan1.h5", tmp_path / "scan2.h5"]
    for path, names in zip(files, [("A", "B"), ("B", "A")]):
        with h5py.File(path, "w") as output:
            output.attrs["dt"] = 1e-10
            output.create_group("srcs/src1").attrs["Position"] = (0, 0, 0)
            for number, name in enumerate(names, 1):
                rx = output.create_group(f"rxs/rx{number}")
                rx.attrs.update(Name=name, StudyID=f"probe-{name}", Position=(number, 0, 0))
                rx["Ez"] = [0.0, 2.0 if name == "B" else 1.0]
    return files


@pytest.mark.parametrize("selector", ["name:B", "study:probe-B", "/rxs/rx2/", "rx2", "2"])
def test_segy_header_uses_first_resolved_receiver(scans, tmp_path, selector):
    path = tmp_path / "scan.sgy"
    result = export_segy(scans, path, 1, "Ez", trace_group=selector)

    data = path.read_bytes()
    for start in (3600, 3600 + 240 + 8):
        samples = np.frombuffer(data, dtype=">f4", count=2, offset=start + 240)
        np.testing.assert_array_equal(samples, [0.0, 2.0])
    assert b"RECEIVER: RX2 " in data[:3200]
    assert result.receiver == 2


def test_seg2_descriptor_uses_first_resolved_receiver(scans, tmp_path):
    path = tmp_path / "scan.sg2"
    result = export_seg2(scans, path, 1, "Ez", trace_group="name:B")

    assert b"GPRMAX_RECEIVER 2\x00" in path.read_bytes()
    assert result.receiver == 2


def test_dt1_summary_uses_first_resolved_receiver(scans, tmp_path):
    result = export_dt1(scans, tmp_path / "scan", 1, "Ez", trace_group="name:B")
    assert result.receiver == 2


def test_numeric_selection_keeps_the_requested_receiver(scans, tmp_path):
    result = export_segy(scans, tmp_path / "scan.sgy", 1, "Ez")
    assert result.receiver == 1
    assert b"RECEIVER: RX1 " in result.outputfile.read_bytes()[:3200]
