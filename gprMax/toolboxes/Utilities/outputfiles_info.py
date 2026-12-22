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

"""Inspect metadata, grids, receivers, and fields in gprMax HDF5 output files."""

import argparse
import json
from pathlib import Path

import h5py

from .outputfiles_merge import _grid_group, _output_grid_paths
from .receiver_identity import natural_key, receiver_recorded


def _decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def inspect_output_file(filename: str | Path) -> dict:
    """Return a JSON-serializable summary of a gprMax HDF5 (.h5/.out) file."""
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Output file does not exist: {path}")

    with h5py.File(path, "r") as f:
        grid_paths = _output_grid_paths(f)
        grids = {}
        for grid_path in grid_paths:
            grid = _grid_group(f, grid_path)
            rxs = grid.get("rxs", {})
            receivers = []
            for key in sorted(rxs, key=natural_key):
                rx = rxs[key]
                fields = sorted(k for k in rx.keys() if isinstance(rx[k], h5py.Dataset))
                receivers.append(
                    {
                        "id": key,
                        "name": _decode_attr(rx.attrs.get("Name", "")),
                        "position": _decode_attr(rx.attrs.get("Position", None)),
                        "recorded": bool(receiver_recorded(rx)),
                        "fields": fields,
                    }
                )
            grids[grid_path or "/"] = {
                "iterations": (
                    int(grid.attrs["Iterations"]) if "Iterations" in grid.attrs else None
                ),
                "dt": float(grid.attrs["dt"]) if "dt" in grid.attrs else None,
                "nrx": int(grid.attrs.get("nrx", len(receivers))),
                "receivers": receivers,
            }

        study = None
        if "study" in f:
            study_grp = f["study"]
            study = {k: _decode_attr(v) for k, v in study_grp.attrs.items()}

        return {
            "file": str(path),
            "title": _decode_attr(f.attrs.get("Title", "")),
            "gprMax": _decode_attr(f.attrs.get("gprMax", "")),
            "grids": grids,
            "study": study,
        }


def _format_summary(info: dict) -> str:
    lines = [f"File: {info['file']}"]
    if info["title"]:
        lines.append(f"Title: {info['title']}")
    if info["gprMax"]:
        lines.append(f"gprMax: {info['gprMax']}")
    for grid_name, g in info["grids"].items():
        lines.append(
            f"Grid '{grid_name}': iterations={g['iterations']}, dt={g['dt']}, nrx={g['nrx']}"
        )
        for rx in g["receivers"]:
            fields = ", ".join(rx["fields"]) or "none"
            lines.append(
                f"  - {rx['id']} (name={rx['name']!r}, pos={rx['position']}, "
                f"recorded={rx['recorded']}, fields=[{fields}])"
            )
    if info["study"] is not None:
        lines.append(f"Study metadata: {info['study']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for inspecting gprMax HDF5 output files."""
    parser = argparse.ArgumentParser(
        description="Inspect metadata, grids, receivers, and fields in a gprMax HDF5 output file.",
        usage="python -m gprMax.toolboxes.Utilities.outputfiles_info outputfile [--json]",
    )
    parser.add_argument("outputfile", help="path to gprMax .h5 or .out file")
    parser.add_argument("--json", action="store_true", help="print output as JSON")
    args = parser.parse_args(argv)

    info = inspect_output_file(args.outputfile)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(_format_summary(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
