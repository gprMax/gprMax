"""Compare sphere scattering in a DGTD subgrid with PEC or dielectric Mie theory."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import epsilon_0

from testing.dgtd.pec_sphere.sampling import (
    ANGLE,
    FREQ,
    RADIUS,
    read_fields,
    read_rcs,
    read_solve_seconds,
    relative_error,
    rms,
)
from testing.dgtd.subgrid_pec_sphere.host import default_courant
from testing.validation.mie_dielectric import dielectric_sphere_bistatic_rcs
from testing.validation.mie_pec import pec_sphere_bistatic_rcs

METHODS = {
    "dgtd_subgrid": "DGTD subgrid",
    "fdtd_hsg": "Refined Yee grid (3:1)",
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


def sphere_target(group):
    """Read the material used by the DG sphere, distinguishing PEC and lossy volumes."""
    names = list(group["tet_names"].asstr()[:])
    if "dielectric" in names:
        axes = json.loads(group.attrs["constitutive_axes_xyz"])[names.index("dielectric")]
        material = axes[0]
        if any(axis != material for axis in axes):
            raise ValueError("The Mie comparison requires an isotropic dielectric")
        er, sigma, mr, sm = (material[k] for k in ("er", "se", "mr", "sm"))
        if not np.isfinite([er, sigma]).all() or er <= 1 or sigma < 0 or mr != 1 or sm != 0:
            raise ValueError("Expected a passive, non-magnetic dielectric sphere")
        if "law" in material and "debye" not in material["law"].lower():
            raise ValueError(
                "The sphere benchmark supports constant conductivity and Debye dispersion"
            )
        return material
    if "pec" not in group["tri_names"].asstr()[:]:
        raise ValueError("The Mie comparison requires a PEC or dielectric sphere")
    return None


def mie_cuts(target):
    """Evaluate both principal planes with the exp(jωt) phasor convention."""
    angles = np.deg2rad(ANGLE)
    cuts = []
    for frequency in FREQ:
        if target is None:
            solver, parameters = pec_sphere_bistatic_rcs, ()
        else:
            jw = 1j * 2 * np.pi * frequency
            relative = target["er"] + target["se"] / (jw * epsilon_0)
            for delta_er, tau in zip(target.get("deltaer", []), target.get("tau", []), strict=True):
                relative += delta_er / (1 + jw * tau)
            solver, parameters = dielectric_sphere_bistatic_rcs, (relative,)
        for polarisation in ("perpendicular", "parallel"):
            cuts.append(solver(frequency, RADIUS, *parameters, angles, polarisation=polarisation))
    return np.array(cuts).reshape(len(FREQ), 2, len(ANGLE))


def extract(runs, order, integrator="verlet", host_courant=None):
    columns = {}
    grid = np.meshgrid(FREQ / 1e9, ["H", "E"], ANGLE, indexing="ij")
    for name, values in zip(("GHz", "plane", "angle_deg"), grid):
        columns[name] = values.ravel()
    summaries = []
    target = None
    for method in ("dgtd_subgrid", "fdtd_hsg"):
        # The refined Yee reference voxelizes only the PEC target.
        if method == "fdtd_hsg" and target is not None:
            continue
        filename = "fdtd_hsg_r3.h5" if method == "fdtd_hsg" else f"dgtd_subgrid_p{order}.h5"
        with h5py.File(runs / filename) as h:
            if method == "fdtd_hsg":
                attrs = h["subgrids/sphere"].attrs
                if (
                    attrs["coupling_mode"] != "refining_hsg"
                    or attrs["ratio"] != 3
                    or attrs["is_os_sep"] != 2
                ):
                    raise ValueError(f"{filename} must contain the 3:1 refined Yee sphere case")
            else:
                attrs = h["dgtd"].attrs
                expected = dict(
                    coupling="dgtd_subgrid",
                    order=order,
                    time_integrator=integrator,
                    interface_flux="alternating",
                    interface_time="symmetric",
                    interior_flux="centered",
                    yee_trace="mass_corrected",
                    yee_exchange="dgtd_subgrid",
                    magnetic_space="nodal",
                )
                if any(attrs.get(k) != v for k, v in expected.items()):
                    raise ValueError(
                        f"{filename} does not match the benchmark configuration {expected}"
                    )
                target = sphere_target(h["dgtd"])
                columns["Mie_m2"] = mie_cuts(target).ravel()
            dt = h.attrs["dt"]
            dl = h.attrs["dx_dy_dz"]
            cfl = dt * 299792458.0 * np.linalg.norm(1 / dl)
            np.testing.assert_allclose(dl, 0.0025, rtol=1e-12, atol=0)
            expected_cfl = 1.0
            if method == "dgtd_subgrid":
                expected_cfl = host_courant
                if expected_cfl is None:
                    expected_cfl = default_courant(dielectric=target is not None)
            if not np.isclose(cfl, expected_cfl, rtol=1e-10, atol=0):
                raise ValueError(
                    f"{filename} has host Courant factor {cfl:g}, expected {expected_cfl:g}"
                )
            duration = 1.6e-9 if target is None else 3.2e-9
            if h.attrs["Iterations"] != int(np.ceil(duration / dt)) + 1:
                raise ValueError(f"{filename} does not cover the benchmark time window")
            sigma, scale = normalized_rcs(h)
            columns[method + "_m2"] = sigma.ravel()
            theory = columns["Mie_m2"].reshape(sigma.shape)
            error = relative_error(sigma, theory)
            log = (runs / filename).with_suffix(".log")
            summaries.append(
                dict(
                    method=method,
                    target="pec" if target is None else "dielectric",
                    relative_permittivity_inf=target["er"] if target is not None else None,
                    conductivity_S_per_m=target["se"] if target is not None else None,
                    debye_delta_er=target.get("deltaer") if target is not None else None,
                    debye_tau_s=target.get("tau") if target is not None else None,
                    host_courant=cfl,
                    host_dt_s=dt,
                    host_steps=h.attrs["Iterations"],
                    order=attrs.get("order"),
                    tetrahedra=attrs.get("tetrahedra"),
                    mesh_hash=attrs.get("mesh_sha256"),
                    local_dt_s=attrs["dt"],
                    integrator=attrs.get("time_integrator"),
                    yee_trace=attrs.get("yee_trace"),
                    yee_exchange=attrs.get("yee_exchange"),
                    interior_flux=attrs.get("interior_flux"),
                    weakest_incident_db=10 * np.log10(scale.min() / scale.max()),
                    band_rms_relative_rcs_error=rms(error),
                    solve_seconds=read_solve_seconds(log) if log.exists() else np.nan,
                )
            )
    return pd.DataFrame(columns), pd.DataFrame(summaries)


def plot(data, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    cut = data[(data.GHz == 3.5) & (data.plane == "H")]
    for name, label in METHODS.items():
        if name + "_m2" not in data:
            continue
        errors = [
            100 * np.linalg.norm(group[name + "_m2"] - group.Mie_m2) / np.linalg.norm(group.Mie_m2)
            for _, group in data.groupby("GHz", sort=True)
        ]
        print(f"{label}: band RMS error {rms(np.array(errors)):.3f}%")
        style = "o-" if name == "dgtd_subgrid" else "s--"
        left.plot(np.sort(data.GHz.unique()), errors, style, label=label)
        right.plot(cut.angle_deg, 10 * np.log10(cut[name + "_m2"]), style, markevery=6, label=label)
    right.plot(cut.angle_deg, 10 * np.log10(cut.Mie_m2), "k:", label="Mie theory")
    left.set(xlabel="Frequency (GHz)", ylabel="Relative angular RCS error (%)")
    right.set(xlabel="Scattering angle (degrees)", ylabel="RCS (dBsm)", title="3.5 GHz, H plane")
    left.set_ylim(bottom=0)
    right.set_xticks(np.arange(0, 181, 30))
    for axis in (left, right):
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right" if axis is left else "lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Directory with the DGTD run and, for PEC, the refined Yee run"
    )
    parser.add_argument("--integrator", choices=("verlet", "lts-verlet"), default="verlet")
    parser.add_argument(
        "--host-courant", type=float, help="Expected DGTD host factor (PEC 1.0, dielectric 0.5)"
    )
    parser.add_argument("--order", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    csv = args.output / "comparison.csv"
    if args.runs is not None:
        cuts, summary = extract(args.runs, args.order, args.integrator, args.host_courant)
        cuts.to_csv(csv, index=False, lineterminator="\n")
        summary.to_csv(
            args.output / "run_summary.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    plot(pd.read_csv(csv), args.output / "comparison.png")
