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

import argparse
import json
import logging

import humanize

from gprMax.utilities.host_info import (
    detect_cuda_gpus,
    detect_metal,
    detect_opencl,
    get_host_info,
    print_cuda_info,
    print_metal_info,
    print_opencl_info,
)
from gprMax.utilities.utilities import get_terminal_width

logger = logging.getLogger(__name__)


def _serialize_value(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_value(v) for v in value]
    if hasattr(value, "__dict__"):
        return {k: _serialize_value(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


def collect_host_spec() -> dict:
    """Collect host, CPU, memory, OpenMP, and accelerator information as a dict."""
    hostinfo = get_host_info()
    return {
        "host": {
            "hostname": hostinfo["hostname"],
            "machineID": hostinfo["machineID"],
            "sockets": hostinfo["sockets"],
            "cpuID": hostinfo["cpuID"],
            "physicalcores": hostinfo["physicalcores"],
            "logicalcores": hostinfo["logicalcores"],
            "hyperthreading": hostinfo["hyperthreading"],
            "ram": hostinfo["ram"],
            "osversion": hostinfo["osversion"],
        },
        "openmp": {"threads": hostinfo["physicalcores"]},
        "cuda": [_serialize_value(d) for d in (detect_cuda_gpus() or [])],
        "opencl": [_serialize_value(d) for d in (detect_opencl() or [])],
        "metal": [_serialize_value(d) for d in (detect_metal() or [])],
    }


def main(argv: list[str] | None = None) -> int:
    """Print host, CPU, memory, and available accelerator information."""
    parser = argparse.ArgumentParser(
        description="Print host, CPU, memory, and available accelerator information.",
        usage="python -m gprMax.toolboxes.Utilities.get_host_spec",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="output host and accelerator capabilities as JSON",
    )
    args = parser.parse_args(argv)

    if args.json:
        print(json.dumps(collect_host_spec(), indent=2))
        return 0

    logging.basicConfig(format="%(message)s", level=logging.INFO)

    hostinfo = get_host_info()
    hyperthreading = (
        f", {hostinfo['logicalcores']} logical cores with Hyper-Threading"
        if hostinfo["hyperthreading"]
        else ""
    )
    hostname = f"\n=== {hostinfo['hostname']}"
    logger.info("%s %s", hostname, "=" * max(0, get_terminal_width() - len(hostname) - 1))
    logger.info("\n%-12s %s", "Mfr/model:", hostinfo["machineID"])
    logger.info(
        "%-12s %s x %s (%s physical cores%s)",
        "CPU:",
        hostinfo["sockets"],
        hostinfo["cpuID"],
        hostinfo["physicalcores"],
        hyperthreading,
    )
    logger.info("%-12s %s", "RAM:", humanize.naturalsize(hostinfo["ram"], True))
    logger.info("%-12s %s", "OS/Version:", hostinfo["osversion"])

    logger.info("\n\n=== OpenMP capabilities\n")
    logger.info("OpenMP threads: %s", hostinfo["physicalcores"])

    logger.info("\n\n=== CUDA capabilities\n")
    devices = detect_cuda_gpus()
    print_cuda_info(devices) if devices else logger.info("Nothing detected.")

    logger.info("\n\n=== OpenCL capabilities\n")
    devices = detect_opencl()
    print_opencl_info(devices) if devices else logger.info("Nothing detected.")

    logger.info("\n\n=== Apple Metal capabilities\n")
    devices = detect_metal()
    print_metal_info(devices) if devices else logger.info("Nothing detected.")

    logger.info("\n%s\n", "=" * max(0, get_terminal_width() - 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
