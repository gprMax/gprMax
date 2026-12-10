"""Preserve COMSOL quadrature samples and export machine-readable reference data."""

import argparse
import csv
from pathlib import Path
import re
import tempfile

import numpy as np


def format_export(directory, frequencies=(8, 9, 10, 11, 12), s11_only=False):
    path = directory / "surface_fields.csv"
    fields = ["frequency_hz", "x", "y", "z", "nx", "ny", "nz", "area_m2"]
    fields += [f"{component}_{part}" for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz") for part in ("re", "im")]
    first = ""
    if not s11_only:
        with path.open(encoding="utf-8-sig") as src:
            first = src.readline()
    if first.startswith("%"):
        # COMSOL emits its model/units preamble as %-prefixed comments.
        data = np.loadtxt(path, delimiter=",", comments="%", encoding="utf-8-sig")
        if data.shape != (len(frequencies) * 6 * 36**2, len(fields)) or not np.isfinite(data).all():
            raise ValueError(f"Incomplete or nonfinite FEM field export {data.shape}")
        with tempfile.NamedTemporaryFile("w", dir=directory, delete=False, newline="") as out:
            tmp = Path(out.name)
            np.savetxt(out, data, delimiter=",", fmt="%.16g", header=",".join(fields), comments="")
        tmp.replace(path)

    log = (
        (directory / "export_console.log")
        if (directory / "export_console.log").exists()
        else directory / "fem_console.log"
    ).read_text(encoding="utf-8-sig")
    matches = re.findall(r"RESPONSE frequency=([^ ]+) S11=([^,]+),([^ ]+) guideEy=([^ ]+) rearEy=([^\s]+)", log)
    rows = np.array(matches, dtype=float)
    if rows.shape != (len(frequencies), 5) or not np.isfinite(rows).all():
        raise ValueError("Missing a finite S11 or orientation probe at a requested frequency")
    np.testing.assert_allclose(rows[:, 0], np.array(frequencies) * 1e9)
    if np.any(rows[:, 3] <= rows[:, 4]):
        raise ValueError("Check feed orientation: a guide-side field was smaller than its rear-side check")
    with (directory / "s11.csv").open("w", newline="") as out:
        csv.writer(out).writerows([["frequency_hz", "S11_re", "S11_im"], *rows[:, :3]])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frequencies", nargs="+", type=float, default=(8, 9, 10, 11, 12))
    parser.add_argument("--s11-only", action="store_true")
    args = parser.parse_args()
    print(format_export(args.directory, args.frequencies, args.s11_only))
