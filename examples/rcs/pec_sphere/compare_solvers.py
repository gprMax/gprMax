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


def build_scene(case):
    """Change the spatial discretisation while keeping excitation and outputs fixed."""
    scene = g.Scene()
    sphere = g.Sphere(p1=CENTRE, r=RADIUS, material_id="pec")
    if case == "dgtd":
        scene.add(g.DGTDDomain(p1=(0.120,) * 3))
        scene.add(g.DGTDMesh("coarse", max_frequency=6e9))
        # This vacuum partition keeps the injection elements out of the PML.
        scene.add(g.Box(p1=(0.020,) * 3, p2=(0.100,) * 3, material_id="free_space"))
        scene.add(sphere)
    elif case in ("fdtd", "hybrid"):
        scene.add(g.Domain(p1=(0.120,) * 3))
        scene.add(g.Discretisation(p1=(0.0025,) * 3))
        if case == "fdtd":
            scene.add(sphere)
        else:
            patch = g.SubGridDGTD(p1=(0.040,) * 3, p2=(0.080,) * 3, id="sphere")
            patch.add(g.DGTDMesh("coarse", max_frequency=6e9))
            patch.add(sphere)
            scene.add(patch)
    else:
        raise ValueError(f"Choose one of {CASES}")

    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=1.6e-9))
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
    cut = np.s_[len(FREQUENCIES) // 2, : len(ANGLES)]
    pattern.plot(ANGLES, 10 * np.log10(reference[cut]), color="#222831", lw=2.5, label="Mie")
    for i, (case, rcs) in enumerate(results.items()):
        label, color, marker = styles[case]
        style = dict(color=color, marker=marker, ms=5, mfc="white", lw=1.6, label=label)
        pattern.plot(ANGLES, 10 * np.log10(rcs[cut]), markevery=(2 * i, 6), **style)
        errors.semilogy(FREQUENCIES / 1e9, angular_errors(rcs, reference), **style)
    pattern.set(xlabel="Scattering angle (degrees)", ylabel="RCS (dBsm)", xticks=np.arange(0, 181, 30))
    errors.set(xlabel="Frequency (GHz)", ylabel="Relative error (%)", xticks=FREQUENCIES / 1e9)
    for ax, title in zip(
        (pattern, errors), ("Scattering at 3.5 GHz, x-y plane", "Error across both planes")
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
                *[f"error_{f / 1e9:g}GHz_percent" for f in FREQUENCIES],
            ]
        )
        for case in CASES:
            timings = []
            # Standalone DGTD already uses double precision on both devices.
            options = {} if args.gpu is None else {"gpu": [args.gpu]}
            if case != "dgtd":
                options["cpu_precision" if args.gpu is None else "gpu_precision"] = "double"
            for run in range(1, args.repeat + 1):
                scene = build_scene(case)
                target = args.output / f"{case}_{run}"
                start = perf_counter()
                g.run(scenes=[scene], outputfile=target, **options)
                elapsed = perf_counter() - start
                rcs, solve = read_result(target.with_suffix(".h5"))
                errors = angular_errors(rcs, reference)
                rms = np.sqrt(np.mean(errors**2))
                writer.writerow([case, run, solve, elapsed, rms, *errors])
                stream.flush()
                timings.append((solve, elapsed, rms))
                results.setdefault(case, rcs)
            solve, elapsed, rms = np.median(timings, axis=0)
            print(
                f"{case} median    solve {solve:.3f} s    elapsed {elapsed:.3f} s    error {rms:.3f}%",
                flush=True,
            )
    plot_comparison(results, reference, args.output / "solver_sphere_comparison.png")


if __name__ == "__main__":
    main()
