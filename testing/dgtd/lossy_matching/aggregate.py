"""Pair finite-box errors with Whitney and collect independent cavity summaries.

Pulse gains are 20 log10(Whitney error / fitted error), positive for improvement.
Each cavity control is recorded once under base, shared by both fits.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

# Directory, fit, case count, DG box width in host cells.
SWEEPS = (
    ("pulses", "base", 56, 4),
    ("res", "base", 32, 4),
    ("jpulse", "joint", 20, 4),
    ("jtest", "joint", 16, 4),
    ("size6", "joint", 8, 6),
    ("size8", "joint", 8, 8),
)
# The off-grid pulse test only ran the short-listed row counts per permittivity.
JTEST = {2: {0, 3}, 3: {0, 3, 4}, 4: {0, 4}, 6: {0, 4}}


def _gain(control, candidate):
    ref, value = float(control), float(candidate)
    if not (0 < ref < math.inf and 0 < value < math.inf):
        raise ValueError(f"Invalid relative errors {ref}, {value}")
    return 20 * math.log10(ref / value)


def _pulse(root, sweep, fit, count, cells):
    folder = root / sweep
    files = (
        sorted(folder.glob("case*/metrics.csv")) if sweep == "jtest" else [folder / "metrics.csv"]
    )
    cases = {}
    for path in files:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                case, n = row["case"], int(row["rows"])
                if sweep == "jtest" and case != path.parent.name:
                    raise ValueError(f"Mislabelled pulse case {case} in {path}")
                profiles = cases.setdefault(case, {})
                if n in profiles or int(row.get("cells", 4)) != cells:
                    raise ValueError(f"Duplicate profile or incorrect box width in {path}, {case}")
                profiles[n] = {"fit": fit, "sweep": sweep, "case": case, "cells": cells, **row}
    if set(cases) != {f"case{i:04d}" for i in range(count)}:
        raise ValueError(f"{sweep} requires {count} consecutive cases, found {len(cases)}")

    parameters = ("er", "se_S_m", "dx_m", "frequency_Hz")
    common = (*parameters, "steps", "dt_s", "mesh", "backend")
    seen = set()
    for case, profiles in sorted(cases.items()):
        control = profiles.get(0)
        if control is None or control["profile"] != "none":
            raise ValueError(f"Missing Whitney control for {sweep}/{case}")
        key = tuple(float(control[k]) for k in parameters)
        if key in seen:
            raise ValueError(f"Duplicate material, grid and pulse settings in {sweep}/{case}")
        seen.add(key)
        expected = JTEST[float(control["er"])] if sweep == "jtest" else {0, 3, 4}
        if set(profiles) != expected:
            raise ValueError(f"{sweep}/{case} needs rows {expected}, found {set(profiles)}")
        for n, row in sorted(profiles.items()):
            if n and row["profile"] != f"material-{n}":
                raise ValueError(f"Unexpected {n}-row profile for {sweep}/{case}")
            if any(row[k] != control[k] for k in common):
                raise ValueError(f"Control metadata mismatch for {sweep}/{case}")
            for field, label in (
                ("upstream_residual", "upstream"),
                ("transmission_error", "transmission"),
            ):
                row[label + "_gain_dB"] = _gain(control[field], row[field])
            yield row


def _stability(root):
    records = []
    for folder in root.iterdir():
        match = re.fullmatch(r"(j?)c(\d+)s(\d+)", folder.name)
        if not match or not folder.is_dir():
            continue
        joint, er, ms = match.groups()
        for path in folder.glob("rows[034].json"):
            row = json.loads(path.read_text())
            n = int(path.stem[-1])
            if (row["er"], row["se"], row["rows"]) != (int(er), int(ms) / 1000, n):
                raise ValueError(f"Material or profile mismatch in {path}")
            fit = "joint" if joint else "base"
            records.append(
                {
                    "fit": fit,
                    "case": folder.name,
                    "er": row["er"],
                    "se": row["se"],
                    "rows": n,
                    **row,
                }
            )
    common = ("er", "se", "dx", "mesh", "steps", "dt_s", "interval")
    controls = [r for r in records if r["fit"] == "base" and r["rows"] == 0]
    if not controls:
        raise ValueError("No Whitney cavity controls found")
    for row in records:
        if not any(all(row[k] == c[k] for k in common) for c in controls):
            raise ValueError(f"Missing Whitney cavity control for {row['case']}")
    return sorted(records, key=lambda r: (r["er"], r["se"], r["fit"], r["rows"]))


def main():
    """Validate both studies before writing pulse.csv and stability.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Raw sweep directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    pulse = [row for sweep in SWEEPS for row in _pulse(args.root, *sweep)]
    stability = _stability(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (("pulse", pulse), ("stability", stability)):
        path = args.output / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(f"Wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()
