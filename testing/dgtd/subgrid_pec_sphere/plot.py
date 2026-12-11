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

from testing.dgtd.pec_sphere.sampling import ANGLE, FREQ, RADIUS, read_fields, read_rcs, read_solve_seconds
from testing.validation.mie_pec import pec_sphere_bistatic_rcs

METHODS = {
    "direct": "gprMax DGTD direct",
    "huygens": "gprMax DGTD Huygens",
    "fdtd_hsg": "gprMax FDTD Huygens (3:1)",
}


def normalized_rcs(h):
    sigma = read_rcs(h)
    power = np.sum(abs(read_fields(h)) ** 2, axis=-1)
    scale = sigma.sum(axis=(1, 2)) / power.sum(axis=(1, 2))
    np.testing.assert_allclose(sigma, power * scale[:, None, None], rtol=1e-9, atol=1e-40)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Invalid incident normalization in the exterior Yee far field")
    # Yee KSIR stores sigma = 4 pi |E_far|^2 / |E_inc|^2.
    if np.min(scale) / np.max(scale) < 1e-4:
        raise ValueError("Incident power falls below -40 dB relative to the band peak")
    return sigma, scale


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
    reference_scales, summaries = {}, []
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
            else:
                attrs = h["dgtd"].attrs
                expected = {"coupling": method, "order": order, "time_integrator": "rk4"}
                if method == "direct":
                    expected.update(interface_flux="alternating", interface_time="symmetric")
                else:
                    expected.update(huygens_filter=True, absorber="auto", local_absorber="graded_loss", is_os_sep=2)
                if any(attrs.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"{filename} does not match the benchmark configuration {expected}")
            dt = h.attrs["dt"]
            dl = h.attrs["dx_dy_dz"]
            cfl = dt * 299792458.0 * np.linalg.norm(1 / dl)
            np.testing.assert_allclose(dl, 0.0025, rtol=1e-12, atol=0)
            np.testing.assert_allclose(cfl, 0.5 if method == "direct" else 1.0, rtol=1e-10, atol=0)
            if h.attrs["Iterations"] != int(np.ceil(1.6e-9 / dt)) + 1:
                raise ValueError(f"{filename} does not cover the benchmark time window")
            sigma, scale = normalized_rcs(h)
            # Each host step samples a different discrete incident pulse. Runs
            # at the same step must agree on its spectrum.
            np.testing.assert_allclose(scale, reference_scales.setdefault(dt, scale), rtol=1e-9, atol=0)
            columns[method + "_m2"] = sigma.ravel()
            theory = columns["Mie_m2"].reshape(sigma.shape)
            error = np.linalg.norm(sigma - theory, axis=(1, 2)) / np.linalg.norm(theory, axis=(1, 2))
            log = (runs / filename).with_suffix(".log")
            summaries.append(dict(method=method, host_courant=cfl, host_dt_s=dt, host_steps=h.attrs["Iterations"],
                                  order=attrs.get("order"), tetrahedra=attrs.get("tetrahedra"),
                                  mesh_hash=attrs.get("mesh_sha256"), local_dt_s=attrs["dt"],
                                  flux=attrs.get("interface_flux"), exchange=attrs.get("interface_time"),
                                  absorber=attrs.get("absorber"), local_absorber=attrs.get("local_absorber"),
                                  is_os_sep=attrs.get("is_os_sep"),
                                  filtered=attrs.get("huygens_filter", attrs.get("filter")),
                                  weakest_incident_db=10 * np.log10(scale.min() / scale.max()),
                                  band_rms_relative_rcs_error=np.sqrt(np.mean(error**2)),
                                  solve_seconds=read_solve_seconds(log) if log.exists() else np.nan))
    return pd.DataFrame(columns), pd.DataFrame(summaries)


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
        cuts, summary = extract(args.runs, args.order)
        cuts.to_csv(csv, index=False, lineterminator="\n")
        summary.to_csv(args.output / "run_summary.csv", index=False, float_format="%.12g", lineterminator="\n")
    plot(pd.read_csv(csv), args.output / "comparison.png")
