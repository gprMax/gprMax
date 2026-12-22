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
    band = h["ntff/box/frequency/band"]
    cuts = band["far_field/cuts"]
    for group in (band, cuts, cuts.get("fields", {})):
        for name in ("rcs_valid", "incident_power_valid"):
            if name in group and not np.all(group[name][()] == 1):
                raise ValueError(f"Invalid spectral samples in {group.name}/{name}")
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


def extract(runs, order, integrator="lts-verlet", host_courant=None, *, yee_runs=None):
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
        folder = yee_runs if method == "fdtd_hsg" and yee_runs is not None else runs
        with h5py.File(folder / filename) as h:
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
                    yee_trace=(
                        "transverse-whitney"
                        if attrs.get("interface_matching") in ("broadband", "broadband-phase")
                        else "whitney"
                    ),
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
            log = (folder / filename).with_suffix(".log")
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
                    geometry_order=attrs.get("geometry_order"),
                    curved_tetrahedra=attrs.get("curved_tetrahedra"),
                    slow_tetrahedra=attrs.get("slow_tetrahedra"),
                    lts_levels=attrs.get("lts_levels"),
                    tetrahedra=attrs.get("tetrahedra"),
                    mesh_hash=attrs.get("mesh_sha256"),
                    local_dt_s=attrs["dt"],
                    integrator=attrs.get("time_integrator"),
                    yee_trace=attrs.get("yee_trace"),
                    requested=attrs.get("interface_matching_requested"),
                    resolved=attrs.get("interface_matching"),
                    matching_rows=attrs.get("interface_matching_rows"),
                    matching_version=attrs.get("interface_matching_version"),
                    phase_correction=attrs.get("phase_correction"),
                    yee_exchange=attrs.get("yee_exchange"),
                    interior_flux=attrs.get("interior_flux"),
                    weakest_incident_db=10 * np.log10(scale.min() / scale.max()),
                    band_rms_relative_rcs_error=rms(error),
                    solve_seconds=read_solve_seconds(log) if log.exists() else np.nan,
                )
            )
    return pd.DataFrame(columns), pd.DataFrame(summaries)


def extract_matching(runs):
    """Compare a complete five-profile sweep with one common PEC reference."""
    manifest = json.loads((runs / "manifest.json").read_text())
    profiles = ("none", "compact", "broadband", "broadband-phase", "auto")
    if manifest["status"] != "complete" or set(manifest["completed"]) != {"fdtd_hsg", *profiles}:
        raise ValueError("Incomplete PEC matching sweep")
    summaries = []
    strides = None
    for profile in profiles:
        data, summary = extract(
            runs / profile, 2, manifest.get("integrator", "lts-verlet"), yee_runs=runs
        )
        row = summary.iloc[0].copy()
        if row.integrator == "lts-verlet":
            with h5py.File(runs / profile / "dgtd_subgrid_p2.h5") as h:
                current = h["dgtd/element_time_stride"][:]
                if (
                    row.geometry_order != 2
                    or row.lts_levels != 4
                    or current.shape != (int(row.tetrahedra),)
                    or not np.isin(current, (1, 2, 4, 8)).all()
                    or np.count_nonzero(current > 1) != row.slow_tetrahedra
                ):
                    raise ValueError(f"Invalid P2/Q2 time tiers for {profile}")
                if strides is None:
                    strides = current
                np.testing.assert_array_equal(current, strides)
        expected = "broadband" if profile == "auto" else profile
        if (
            row.target != "pec" or row.requested != profile or row.resolved != expected
            or row.mesh_hash != manifest["mesh"] or row.matching_version != 1
            or row.phase_correction != ("aperture" if profile == "broadband-phase" else "none")
        ):
            raise ValueError(f"Unexpected PEC configuration for {profile}")
        row["method"] = profile
        if profile == "none":
            combined = data.rename(columns={"dgtd_subgrid_m2": "none_m2"})
            reference = summary.iloc[1]
        else:
            for column in ("GHz", "plane", "angle_deg", "Mie_m2", "fdtd_hsg_m2"):
                np.testing.assert_array_equal(data[column], combined[column])
            combined[profile + "_m2"] = data.dgtd_subgrid_m2
        summaries.append(row)
    np.testing.assert_allclose(combined.auto_m2, combined.broadband_m2, rtol=1e-9, atol=1e-16)
    result = pd.DataFrame([*summaries, reference]).reset_index(drop=True)
    for column in ("host_dt_s", "host_steps", "local_dt_s"):
        values = result[column] if column != "local_dt_s" else result[column][:-1]
        if values.nunique() != 1:
            raise ValueError(f"Inconsistent {column} in matching sweep")
    return combined, result


def angular_errors(data, method):
    """Relative L2 error in linear RCS over both principal planes, in percent."""
    return np.array([
        100 * np.linalg.norm(group[method + "_m2"] - group.Mie_m2) / np.linalg.norm(group.Mie_m2)
        for _, group in data.groupby("GHz", sort=True)
    ])


def plot_matching(data, path):
    """Show the two-plane error and resolve the overlapping H-plane traces."""
    from testing.dgtd.subgrid_interface_matching.plot import STYLES

    styles = {**STYLES, "fdtd_hsg": ("Refined Yee (3:1)", "#935c99", "v--")}
    np.testing.assert_allclose(data.auto_m2, data.broadband_m2, rtol=1e-9, atol=1e-16)
    fig, ((frequency, band), (rcs, residual)) = plt.subplots(2, 2, figsize=(11.2, 6.7))
    cut = data[(data.GHz == 3.5) & (data.plane == "H")]
    angles = cut.angle_deg
    theory = 10 * np.log10(cut.Mie_m2)
    for i, (name, (label, color, style)) in enumerate(styles.items()):
        errors = angular_errors(data, name)
        value = rms(errors)
        print(f"{label}: band RMS error {value:.3f}%")
        line = dict(color=color, lw=1.6, ms=5, mfc="white", mew=1.3)
        frequency.plot(np.sort(data.GHz.unique()), errors, style, label=label, **line)
        band.barh(i, value, color=color, height=0.64)
        band.text(value + 0.13, i, f"{value:.3f}%", va="center", fontsize=9)
        measured = 10 * np.log10(cut[name + "_m2"])
        for ax, values in ((rcs, measured), (residual, measured - theory)):
            ax.plot(angles, values, style, markevery=(2 * i, 12), **line)
    rcs.plot(angles, theory, "k:", lw=1.7, label="Mie theory")
    residual.axhline(0, color="#64748b", lw=0.8)
    frequency.set(xlabel="Frequency (GHz)", ylabel="Relative angular RCS error (%)", yscale="log")
    ticks = [
        v
        for v in (0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 10, 15, 20)
        if frequency.get_ylim()[0] <= v <= frequency.get_ylim()[1]
    ]
    frequency.set_yticks(ticks, labels=[str(t) for t in ticks])
    band.set_yticks(range(len(styles)), labels=[v[0] for v in styles.values()])
    band.invert_yaxis()
    band.set(xlabel="Band RMS error (%)", xlim=(0, 1.2 * band.get_xlim()[1]))
    band.tick_params(axis="y", length=0)
    rcs.set_ylabel("RCS (dBsm)")
    residual.set_ylabel("RCS difference (dB)")
    for ax in (rcs, residual):
        ax.set_xticks(np.arange(0, 181, 30))
        ax.set_xlabel("Scattering angle (degrees)")
    for ax, title in zip(fig.axes, (
        "Angular error in both planes", "Band RMS error, 2–5 GHz",
        "H-plane cut at 3.5 GHz", "H-plane difference from Mie at 3.5 GHz",
    )):
        ax.set_title(title, weight="bold", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is band else "y", alpha=0.22)
        ax.set_axisbelow(True)
    handles, labels = frequency.get_legend_handles_labels()
    fig.legend([*handles, rcs.lines[-1]], [*labels, "Mie theory"], loc="upper center",
               frameon=False, ncol=6, fontsize=9.5, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.4)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot(data, path):
    if "auto_m2" in data:
        return plot_matching(data, path)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    cut = data[(data.GHz == 3.5) & (data.plane == "H")]
    for name, label in METHODS.items():
        if name + "_m2" not in data:
            continue
        errors = angular_errors(data, name)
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
    parser.add_argument("--integrator", choices=("verlet", "lts-verlet"), default="lts-verlet")
    parser.add_argument(
        "--host-courant", type=float, help="Expected DGTD host factor (PEC 1.0, dielectric 0.5)"
    )
    parser.add_argument("--order", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--output", type=Path, help="Defaults to --runs or the case figures directory")
    args = parser.parse_args()
    case = Path(__file__).resolve().parent
    output = args.output or args.runs or case / "figures"
    output.mkdir(parents=True, exist_ok=True)
    csv = (output if args.runs else case / "results") / "comparison.csv"
    if args.runs is not None:
        if (args.runs / "manifest.json").is_file():
            cuts, summary = extract_matching(args.runs)
        else:
            cuts, summary = extract(args.runs, args.order, args.integrator, args.host_courant)
        cuts.to_csv(csv, index=False, lineterminator="\n")
        summary.to_csv(
            output / "run_summary.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    plot(pd.read_csv(csv), output / "comparison.png")
