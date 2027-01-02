"""Qualify conductive profiles against Whitney on every measured input."""

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .aggregate import _gain
from .fit import write
from .validate import candidates

RESULTS = Path(__file__).with_name("results")
SPACINGS = (2, 3, 4, 6)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def collect(root, output):
    """Collect paired controls for both insert sizes and two tessellations."""
    waves = []
    stable = []
    for folder in ("joint", "planar"):
        stable.extend(read(root / folder / "cavity" / "stable.csv"))
        for cells in (4, 6):
            for mesh in ("kuhn", "native"):
                for r in read(root / folder / f"{mesh}{cells}" / "wave.csv"):
                    if int(r["cells"]) != cells:
                        raise ValueError("Wrong geometry")
                    waves.append(dict(tessellation=mesh, **r))
    write(output / "angular_pulse.csv", waves)
    write(output / "angular_stability.csv", stable)


def summarize(output):
    """Return one row per profile and box. Any missing observation is an error."""
    # Centered modal amplitude, with both co- and cross-polarized reflections.
    planar = defaultdict(dict)
    with gzip.open(output / "centered.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            key = int(r["er"]), round(1000 * float(r["se"])), int(r["rows"])
            ray = r["subset"], r["cpw"], r["theta"], r["phi"], r["pol"]
            planar[key][ray] = _gain(r["whitney"], r["amplitude"])

    waves = {}
    for r in read(output / "angular_pulse.csv"):
        mm = round(1000 * float(r["dx_m"]))
        ms = round(1000 * float(r["se_S_m"]) * mm / 3)
        case = int(r["er"]), ms, int(r["rows"]), int(r["cells"]), r["tessellation"], mm
        if case in waves or not math.isclose(float(r["se_S_m"]) * mm, 0.003 * ms, rel_tol=1e-12):
            raise ValueError(f"Duplicate or inconsistent waveform {case}")
        waves[case] = r
    stable = {}
    for r in read(output / "angular_stability.csv"):
        key = int(r["er"]), round(1000 * float(r["se"])), int(r["rows"])
        if key in stable or int(r["steps"]) != 50_000:
            raise ValueError(f"Duplicate or incomplete cavity {key}")
        stable[key] = r

    joint = candidates()
    for (er, ms), options in sorted((joint | candidates(True)).items()):
        for n in sorted(options, reverse=True):
            key = er, ms, n
            check = planar[key]
            if len(check) != 830:
                raise ValueError(f"Missing planar observations for {key}")
            audit = [value for ray, value in check.items() if ray[0] == "audit"]
            cavity = stable[key]
            if cavity["mesh"] != stable[er, ms, 0]["mesh"]:
                raise ValueError(f"Changed cavity mesh for {key}")
            decay = [
                float(cavity[f"{part}_late_over_early"])
                for part in ("shared", "host", "dg", "total")
            ]
            if not np.isfinite(decay).all():
                raise ValueError(f"Nonfinite cavity decay for {key}")
            for cells in (4, 6):
                gains = {}
                for mesh in ("kuhn", "native"):
                    paired = []
                    for mm in SPACINGS if mesh == "kuhn" else (3,):
                        control = waves[er, ms, 0, cells, mesh, mm]
                        r = waves[er, ms, n, cells, mesh, mm]
                        if any(
                            control[k] != r[k]
                            for k in ("mesh", "steps", "frequency_Hz", "dt_s", "backend")
                        ):
                            raise ValueError(f"Invalid waveform control for {key}")
                        paired.append(
                            [
                                _gain(control[k], r[k])
                                for k in ("upstream_residual", "transmission_error")
                            ]
                        )
                    gains[mesh + "_upstream_dB"], gains[mesh + "_transmission_dB"] = np.min(
                        paired, axis=0
                    )
                passed = min(*check.values(), *gains.values()) > 0 and max(decay) < 1
                yield dict(
                    er=er,
                    se=ms / 1000,
                    rows=n,
                    joint=int((er, ms) in joint),
                    cells=cells,
                    worst_planar_dB=min(check.values()),
                    audit_median_dB=np.median(audit),
                    **gains,
                    late_over_early=cavity["total_late_over_early"],
                    eligible=int(passed),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Raw validation runs, otherwise read the archived CSVs"
    )
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.root:
        collect(args.root, args.output)
    rows = list(summarize(args.output))
    write(args.output / "eligibility.csv", rows)
    print(sum(r["eligible"] for r in rows), "of", len(rows), "profile and size combinations passed")


if __name__ == "__main__":
    main()
