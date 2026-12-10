"""Regression tests for Windows CPU names that do not contain "CPU"."""

import pytest

from gprMax.utilities.host_info import get_host_info


def test_windows_cpu_name_without_cpu_token_is_detected(windows_host):
    windows_host.register(
        ["wmic", "cpu", "get", "Name"],
        b"Name\r\r\nAMD Ryzen 7 5800H with Radeon Graphics\r\r\n",
    )

    hostinfo = get_host_info()

    assert hostinfo["sockets"] == 1
    assert hostinfo["cpuID"] == "AMD Ryzen 7 5800H with Radeon Graphics"


def test_windows_multiple_cpu_names_without_cpu_token(windows_host):
    windows_host.register(
        ["wmic", "cpu", "get", "Name"],
        b"Name\r\r\nAMD Ryzen 7 5800H with Radeon Graphics\r\r\n"
        b"13th Gen Intel(R) Core(TM) i7-13700H\r\r\n",
    )

    hostinfo = get_host_info()

    assert hostinfo["sockets"] == 2
