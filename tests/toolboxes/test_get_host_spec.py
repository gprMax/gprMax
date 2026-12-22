# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

import pytest

from gprMax.toolboxes.Utilities import get_host_spec


def test_main_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc_info:
        get_host_spec.main(["--help"])

    assert exc_info.value.code == 0
    assert (
        "Print host, CPU, memory, and available accelerator information." in capsys.readouterr().out
    )


def test_main_unknown_argument_exits_two(capsys):
    with pytest.raises(SystemExit) as exc_info:
        get_host_spec.main(["--unknown-flag"])

    assert exc_info.value.code == 2
    assert "unrecognized arguments: --unknown-flag" in capsys.readouterr().err


def test_main_logs_host_and_accelerator_capabilities(monkeypatch, caplog):
    hostinfo = {
        "hostname": "test-host",
        "machineID": "Test Machine",
        "sockets": 1,
        "cpuID": "Test CPU",
        "physicalcores": 4,
        "logicalcores": 8,
        "hyperthreading": True,
        "ram": 16 * 1024**3,
        "osversion": "TestOS 1.0",
    }
    monkeypatch.setattr(get_host_spec, "get_host_info", lambda: hostinfo)
    monkeypatch.setattr(get_host_spec, "detect_cuda_gpus", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_opencl", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_metal", lambda: [])

    with caplog.at_level("INFO", logger="gprMax.toolboxes.Utilities.get_host_spec"):
        exit_code = get_host_spec.main([])

    assert exit_code == 0
    text = caplog.text
    assert "test-host" in text
    assert "Test Machine" in text
    assert "Test CPU" in text
    assert "8 logical cores with Hyper-Threading" in text
    assert "OpenMP threads: 4" in text
    assert "Nothing detected." in text


pytestmark = pytest.mark.unit
