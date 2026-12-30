"""Compare three gprMax discretisations of one PEC sphere against Mie scattering."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

import gprMax as g

if __package__:
    from .plot_pec_sphere_rcs import pec_mie_rcs
else:
    from plot_pec_sphere_rcs import pec_mie_rcs


CASES = ("fdtd", "dgtd", "hybrid")
CENTRE = (0.060,) * 3
RADIUS = 0.016
FREQUENCIES = np.arange(2, 5.01, 0.5) * 1e9
ANGLES = np.arange(0, 181, 3.0)
YEE_SPACING = 0.625e-3
RMS_LIMIT_PERCENT = 0.1
PEAK_LIMIT_PERCENT = 0.2


def build_scene(case, spacing=YEE_SPACING, *, dgtd_max_frequency=8e9):
    """Change the spatial discretisation while keeping excitation and outputs fixed."""
    scene = g.Scene()
    sphere = g.Sphere(p1=CENTRE, r=RADIUS, material_id="pec")
    if case == "dgtd":
        scene.add(g.DGTDDomain(p1=(0.120,) * 3))
        scene.add(g.DGTDMesh("coarse", max_frequency=dgtd_max_frequency))
        scene.add(g.DGTDSolver(field_order=3))
        # Leave one layer of air tetrahedra beyond the 80 mm Huygens box.
        # Both sides of each sampled face must stay clear of the PML.
        scene.add(g.Box(p1=(0.016,) * 3, p2=(0.104,) * 3, material_id="free_space"))
        scene.add(sphere)
    elif case in ("fdtd", "hybrid"):
        scene.add(g.Domain(p1=(0.120,) * 3))
        scene.add(g.Discretisation(p1=(spacing,) * 3))
        if case == "fdtd":
            scene.add(sphere)
        else:
            subgrid = g.SubGridDGTD(
                p1=(0.040,) * 3, p2=(0.080,) * 3, id="sphere", interface_matching="broadband-phase"
            )
            subgrid.add(g.DGTDMesh("coarse", max_frequency=7e9))
            subgrid.add(g.DGTDSolver(field_order=3))
            subgrid.add(sphere)
            scene.add(subgrid)
    else:
        raise ValueError(f"Choose one of {CASES}")

    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=2.4e-9))
    scene.add(g.PMLThickness(thickness_m=0.015))
    scene.add(g.Waveform(wave_type="ricker", freq=3.5e9, amp=1, id="pulse"))
    scene.add(
        g.DiscretePlaneWaveAxial(p1=(0.025,) * 3, p2=(0.095,) * 3, axis="x", psi=90, waveform_id="pulse")
    )
    scene.add(g.NTFFSurface(p1=(0.020,) * 3, p2=(0.100,) * 3, origin=CENTRE, id="box"))
    scene.add(
        g.NTFFFrequencyTransform(
            "box",
            "band",
            FREQUENCIES,
            save_surface_dft=False,
            plane_wave_index=0,
            rcs_incident_floor_db=-40,
        )
    )
    # From forward to backward in the x-y plane, then in the x-z plane.
    theta = np.r_[np.full_like(ANGLES, 90), abs(90 - ANGLES)]
    phi = np.r_[ANGLES, np.where(ANGLES > 90, 180.0, 0.0)]
    scene.add(
        g.NTFFFarField(
            theta=theta, phi=phi, transform_id="band", id="cuts", outputs=("Etheta", "Ephi", "rcs")
        )
    )
    return scene


def mie_reference():
    """Use the incident E field's orientation relative to each scattering plane."""
    angles = np.deg2rad(ANGLES)
    return np.array(
        [
            np.r_[pec_mie_rcs(f, RADIUS, angles), pec_mie_rcs(f, RADIUS, angles, parallel=True)]
            for f in FREQUENCIES
        ]
    )


def read_result(filename):
    """Check the spectral band and cut ordering before comparing linear RCS."""
    with h5py.File(filename) as h5:
        band = h5["ntff/box/frequency/band"]
        cuts = band["far_field/cuts"]
        if not np.array_equal(band["frequencies"][:], FREQUENCIES) or not cuts["rcs_valid"][:].all():
            raise ValueError(f"{filename} has missing or invalid RCS frequencies")
        angles = np.deg2rad(ANGLES)
        x, y, zero = np.cos(angles), np.sin(angles), np.zeros_like(angles)
        expected = np.vstack((np.c_[x, y, zero], np.c_[x, zero, y]))
        if not np.allclose(cuts["directions"][:], expected, rtol=0, atol=1e-10):
            raise ValueError(f"{filename} has unexpected far-field directions")
        rcs = cuts["fields/rcs"][:]
        if rcs.shape != (len(FREQUENCIES), len(expected)) or not np.all(np.isfinite(rcs) & (rcs >= 0)):
            raise ValueError(f"{filename} has invalid RCS samples")
        return rcs, float(h5.attrs["time_loop_seconds"])


def angular_errors(rcs, reference):
    """Relative L2 errors in percent, one per frequency, over both cuts."""
    return 100 * np.linalg.norm(rcs - reference, axis=1) / np.linalg.norm(reference, axis=1)


def score(errors):
    """Require both a small band RMS and a bound at every sampled frequency."""
    rms = np.sqrt(np.mean(errors**2))
    peak = np.max(errors)
    return rms, peak, rms <= RMS_LIMIT_PERCENT and peak <= PEAK_LIMIT_PERCENT


def save_cuts(results, reference, path):
    """Save both angular cuts in linear square metres for independent comparisons."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["frequency_Hz", "plane", "angle_deg", "mie_m2", *[f"{key}_m2" for key in results]])
        for i, frequency in enumerate(FREQUENCIES):
            for j, angle in enumerate(np.tile(ANGLES, 2)):
                plane = "xy" if j < len(ANGLES) else "xz"
                writer.writerow([frequency, plane, angle, reference[i, j], *[v[i, j] for v in results.values()]])


def plot_comparison(results, reference, path):
    """Show one angular cut and the error over both planes across the band."""
    import matplotlib.pyplot as plt

    styles = {
        "fdtd": ("FDTD", "#285fa4", "o"),
        "dgtd": ("DGTD", "#00806b", "^"),
        "hybrid": ("DGTD subgrid", "#be5015", "s"),
    }
    fig, (pattern, errors) = plt.subplots(1, 2, figsize=(10, 4.2))
    fig.subplots_adjust(left=0.085, bottom=0.17, right=0.976, top=0.77, wspace=0.31)
    cut = np.s_[-1, : len(ANGLES)]
    pattern.plot(ANGLES, 10 * np.log10(reference[cut]), color="#222831", lw=2.5, label="Mie")
    for i, case in enumerate(CASES):
        rcs = results[case]
        label, color, marker = styles[case]
        style = dict(color=color, marker=marker, ms=5, mfc="white", lw=1.6, label=label)
        pattern.plot(ANGLES, 10 * np.log10(rcs[cut]), markevery=(2 * i, 6), **style)
        errors.semilogy(FREQUENCIES / 1e9, angular_errors(rcs, reference), **style)
    errors.axhline(PEAK_LIMIT_PERCENT, color="#5d6775", ls="--", lw=1.2)
    errors.text(
        0.03, PEAK_LIMIT_PERCENT, f" {PEAK_LIMIT_PERCENT:g}% ceiling per frequency",
        transform=errors.get_yaxis_transform(), va="bottom", color="#424953",
    )
    pattern.set(xlabel="Scattering angle (degrees)", ylabel="RCS (dBsm)", xticks=np.arange(0, 181, 30))
    errors.set(xlabel="Frequency (GHz)", ylabel="Relative error (%)", xticks=FREQUENCIES / 1e9)
    for ax, title in zip(
        (pattern, errors), ("Scattering at 5 GHz, x-y plane", "Error across both planes")
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dde3eb")
        ax.set_axisbelow(True)
    fig.legend(*pattern.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sphere-comparison"))
    parser.add_argument("--gpu", type=int, help="CUDA device number (default: CPU)")
    parser.add_argument("--repeat", type=int, default=1, help="complete runs per solver")
    parser.add_argument(
        "--check-resolution", action="store_true",
        help="also run each solver with coarser spatial resolution",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = mie_reference()
    results = {}
    timings_path = args.output / "timings.csv"
    if timings_path.exists():
        parser.error(f"{timings_path} already exists. Choose a new --output directory.")
    with timings_path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "solver",
                "run",
                "solve_s",
                "elapsed_s",
                "rms_percent",
                "worst_percent",
                "meets_target",
                *[f"error_{f / 1e9:g}GHz_percent" for f in FREQUENCIES],
            ]
        )
        runs = [(case, case, {}) for case in CASES]
        if args.check_resolution:
            runs.extend([
                ("fdtd_coarse", "fdtd", dict(spacing=2 * YEE_SPACING)),
                ("hybrid_coarse", "hybrid", dict(spacing=2 * YEE_SPACING)),
                ("dgtd_coarse", "dgtd", dict(dgtd_max_frequency=7e9)),
            ])
        for label, case, settings in runs:
            timings = []
            # Standalone DGTD already uses double precision on both devices.
            options = {} if args.gpu is None else {"gpu": [args.gpu]}
            if case != "dgtd":
                options["cpu_precision" if args.gpu is None else "gpu_precision"] = "double"
            for run in range(1, args.repeat + 1):
                scene = build_scene(case, **settings)
                target = args.output / f"{label}_{run}"
                start = perf_counter()
                g.run(scenes=[scene], outputfile=target, **options)
                elapsed = perf_counter() - start
                rcs, solve = read_result(target.with_suffix(".h5"))
                errors = angular_errors(rcs, reference)
                rms, peak, passed = score(errors)
                writer.writerow([label, run, solve, elapsed, rms, peak, passed, *errors])
                stream.flush()
                timings.append((solve, elapsed))
                results.setdefault(label, rcs)
                print(
                    f"{label} run {run}    RMS {rms:.4f}%    worst {peak:.4f}% at "
                    f"{FREQUENCIES[errors.argmax()] / 1e9:g} GHz    {'PASS' if passed else 'FAIL'}",
                    flush=True,
                )
            solve, elapsed = np.median(timings, axis=0)
            print(f"{label} median    solve {solve:.3f} s    elapsed {elapsed:.3f} s", flush=True)
    save_cuts(results, reference, args.output / "angular_rcs.csv")
    plot_comparison(results, reference, args.output / "solver_sphere_comparison.png")


if __name__ == "__main__":
    main()
