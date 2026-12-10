"""Compare exterior Yee far fields for three subgrids with PEC Mie theory."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from testing.dgtd.pec_sphere.sampling import ANGLE, FREQ, RADIUS, read_fields, read_rcs
from testing.validation.mie_pec import pec_sphere_bistatic_rcs

METHODS = {
    "direct": "DGTD direct flux",
    "huygens": "DGTD Huygens",
    "fdtd_hsg": "FDTD Huygens (3:1)",
}


def extract(runs, order):
    columns = {}
    grid = np.meshgrid(FREQ / 1e9, ["H", "E"], ANGLE, indexing="ij")
    for name, values in zip(("GHz", "plane", "angle_deg"), grid):
        columns[name] = values.ravel()
    columns["Mie_m2"] = np.array(
        [
            pec_sphere_bistatic_rcs(f, RADIUS, np.deg2rad(ANGLE), polarisation=p)
            for f in FREQ
            for p in ("perpendicular", "parallel")
        ]
    ).ravel()
    reference_scale = None
    for method in METHODS:
        filename = "fdtd_hsg_r3.h5" if method == "fdtd_hsg" else f"{method}_p{order}.h5"
        with h5py.File(runs / filename) as h:
            if method == "fdtd_hsg":
                attrs = h["subgrids/sphere"].attrs
                if (
                    attrs["coupling_mode"] != "refining_hsg"
                    or attrs["ratio"] != 3
                    or attrs["is_os_sep"] != 2
                ):
                    raise ValueError(f"{filename} must contain the 3:1 Yee Huygens sphere case")
            elif h["dgtd"].attrs["coupling"] != method or h["dgtd"].attrs["order"] != order:
                raise ValueError(f"{filename} has unexpected DGTD coupling or order")
            sigma = read_rcs(h)
            power = np.sum(abs(read_fields(h)) ** 2, axis=-1)
            scale = sigma.sum(axis=(1, 2)) / power.sum(axis=(1, 2))
            np.testing.assert_allclose(sigma, power * scale[:, None, None], rtol=1e-9, atol=1e-40)
            if not np.all(np.isfinite(scale) & (scale > 0)) or np.min(scale) < 1e-4 * np.max(scale):
                raise ValueError("Insufficient incident power across the requested band")
            if reference_scale is None:
                reference_scale = scale
            else:
                np.testing.assert_allclose(
                    scale,
                    reference_scale,
                    rtol=1e-9,
                    atol=0,
                    err_msg="The exterior incident normalization differs between runs",
                )
            columns[method + "_m2"] = sigma.ravel()
    return pd.DataFrame(columns)


def plot(data, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    cut = data[(data.GHz == 3.5) & (data.plane == "H")]
    for name, label in METHODS.items():
        errors = [
            100 * np.linalg.norm(group[name + "_m2"] - group.Mie_m2) / np.linalg.norm(group.Mie_m2)
            for _, group in data.groupby("GHz", sort=True)
        ]
        print(f"{label}: band RMS error {np.sqrt(np.mean(np.square(errors))):.3f}%")
        left.plot(np.sort(data.GHz.unique()), errors, "o-", label=label)
        right.plot(cut.angle_deg, 10 * np.log10(cut[name + "_m2"]), label=label)
    right.plot(cut.angle_deg, 10 * np.log10(cut.Mie_m2), "k--", label="Mie theory")
    left.set(xlabel="Frequency (GHz)", ylabel="Relative angular RCS error (%)")
    right.set(xlabel="Scattering angle (degrees)", ylabel="RCS (dBsm)", title="3.5 GHz, H plane")
    for axis in (left, right):
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Directory containing the two DGTD runs and the refined FDTD run"
    )
    parser.add_argument("--order", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    csv = args.output / "comparison.csv"
    if args.runs is not None:
        extract(args.runs, args.order).to_csv(csv, index=False, lineterminator="\n")
    plot(pd.read_csv(csv), args.output / "comparison.png")
