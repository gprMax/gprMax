"""Measure spurious reflection and transmission error of an empty 2D DG insert.

Run from the checkout with

    python -m testing.dgtd.subgrid_interface_matching.validate_matching2d \
        --profiles none compact broadband --output runs/dgtd_2d/validation

Both arrays are outside the insert. Upstream differences include scattering
from every side and corner of the finite box. They are normalized to the
incident signal at those same receivers. These are finite-box residuals.
"""

import argparse
import json
from math import inf
from pathlib import Path

import h5py
import numpy as np

import gprMax as g

DX = 0.005
STEPS = 550
OFFSETS = (-9, -4, 0, 4, 9)
FREQUENCIES = {"vacuum": 4e9, "soil": 2e9}


def _layout(excitation):
    """Two five-point arrays through the beam axis and near the box corners."""
    for side in (-1, 1):
        for offset in OFFSETS:
            x, y = 17 * side, offset
            if excitation == "diagonal":
                x, y = x - offset, x + offset
            yield ((50 + x) * DX, (50 + y) * DX, inf)


def _scene(mode, medium, excitation, profile):
    """Use 15 nominal Yee cells per central wavelength in both media."""
    scene = g.Scene()
    frequency = FREQUENCIES[medium]
    upper = (0.50, 0.50, inf)
    scene.add(g.DomainMode(mode=mode))
    scene.add(g.Domain(p1=upper))
    scene.add(g.Discretisation(p1=(DX,) * 3))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(iterations=STEPS))
    scene.add(g.PMLThickness(thickness=10))
    if medium == "soil":
        scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
        scene.add(g.Box(p1=(0, 0, 0), p2=upper, material_id="soil"))

    if profile != "yee":
        lo, hi = (0.205, 0.205, 0), (0.295, 0.295, inf)
        region = g.SubGridDGTD(p1=lo, p2=hi, interface_matching=profile)
        if medium == "soil":
            region.add(g.Box(p1=lo, p2=hi, material_id="soil"))
        region.add(g.DGTDMesh(max_frequency=2 * frequency, geometry_order=2))
        region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
        scene.add(region)

    amplitude = DX if mode == "TE" and excitation == "point" else 1
    scene.add(g.Waveform(wave_type="ricker", amp=amplitude, freq=frequency, id="pulse"))
    if excitation == "point":
        source = g.HertzianDipole if mode == "TM" else g.MagneticDipole
        scene.add(source(p1=(0.115, 0.25, inf), polarisation="z", waveform_id="pulse"))
    else:
        source = dict(
            p1=(0.085, 0.085, inf),
            p2=(0.415, 0.415, inf),
            psi=90 if mode == "TM" else 0,
            waveform_id="pulse",
        )
        if excitation == "diagonal":
            scene.add(g.DiscretePlaneWaveAngles(theta=90, phi=45, **source))
        else:
            scene.add(g.DiscretePlaneWaveAxial(axis="x", **source))
    component = "Ez" if mode == "TM" else "Hz"
    for i, point in enumerate(_layout(excitation)):
        scene.add(g.Rx(id=f"probe{i}", p1=point, outputs=[component]))
    return scene


def _read(path, mode, profile):
    """Read the unshifted Yee receiver samples and verify their physical clock."""
    component = "Ez" if mode == "TM" else "Hz"
    with h5py.File(path, "r") as output:
        count = 2 * len(OFFSETS)
        receivers = [output[f"rxs/rx{i + 1}/{component}"] for i in range(count)]
        times = {(rx.attrs["SampleInterval"], rx.attrs["TimeSampleOffset"]) for rx in receivers}
        if len(times) != 1:
            raise ValueError(f"Inconsistent receiver clocks in {path}")
        dt, offset = times.pop()
        fields = np.stack([rx[:] for rx in receivers])
        if fields.shape != (count, STEPS) or not np.isfinite(fields).all():
            raise ValueError(f"Invalid receiver data in {path}")
        info = dict(dt=float(dt), offset=float(offset))
        if profile != "yee":
            attrs = output["dgtd"].attrs
            info.update(
                requested=str(attrs["interface_matching_requested"]),
                mesh=str(attrs["mesh_sha256"]),
                triangles=int(attrs["triangles"]),
                resolved=str(attrs["interface_matching"]),
                rows=int(attrs["interface_matching_rows"]),
                substeps=2 * int(attrs["substeps_per_half_step"]),
            )
            if info["requested"] != profile or (profile != "auto" and info["resolved"] != profile):
                raise ValueError(f"Unexpected profile in {path}: {info['resolved']}")
    return info, fields.reshape(2, len(OFFSETS), STEPS)


def _metrics(reference, fields):
    """Compute all-sample L2 errors without time registration or amplitude fitting."""
    delta = fields - reference

    def relative(error, incident):
        scale = np.linalg.norm(incident)
        if not scale > 0:
            raise ValueError("A probe array was not illuminated")
        return float(np.linalg.norm(error) / scale)

    return dict(
        reflected=relative(delta[0], reference[0]),
        transmitted_error=relative(delta[1], reference[1]),
        reflected_center=relative(delta[0, 2], reference[0, 2]),
        reflected_outer=relative(delta[0, [0, -1]], reference[0, [0, -1]]),
        late_residual=relative(delta[..., 3 * STEPS // 4 :], reference),
        transmission_norm_ratio=relative(fields[1], reference[1]),
    )


def _spectrum(reference, fields, medium, row):
    """Project the complex downstream field onto the all-Yee wave at each frequency."""
    time = np.arange(STEPS) * row["dt"] + row["offset"]
    frequencies = FREQUENCIES[medium] * np.array([0.5, 1.0, 1.5, 2.0])
    transform = np.exp(-2j * np.pi * np.outer(time, frequencies))
    incident = reference @ transform
    actual = fields @ transform
    reflected = np.linalg.norm(actual[0] - incident[0], axis=0) / np.linalg.norm(
        incident[0], axis=0
    )
    # Least-squares complex gain across the array, preserving the spatial
    # phase ramp of a cylindrical wave. Positive phase denotes a lead.
    transmitted = np.sum(np.conj(incident[1]) * actual[1], axis=0) / np.sum(
        abs(incident[1]) ** 2, axis=0
    )
    return dict(
        frequency_hz=frequencies.tolist(),
        reflected=reflected.tolist(),
        transmission_amplitude=abs(transmitted).tolist(),
        transmission_phase_deg=np.angle(transmitted, deg=True).tolist(),
    )


def run(directory, profiles, reuse_baselines=False):
    """Publish raw records and a machine-readable summary for each illumination."""
    directory.mkdir(parents=True, exist_ok=True)
    measurements = {}
    for excitation, medium in (
        ("point", "vacuum"),
        ("point", "soil"),
        ("axial", "vacuum"),
        ("diagonal", "vacuum"),
    ):
        for mode in ("TM", "TE"):
            key = f"{excitation}_{medium}_{mode}"
            summary = {}
            for profile in dict.fromkeys(("yee", "none", *profiles)):
                path = directory / f"{key}_{profile}.h5"
                if not (reuse_baselines and profile in ("yee", "none") and path.is_file()):
                    g.run(
                        scenes=[_scene(mode, medium, excitation, profile)],
                        outputfile=path.with_suffix(""),
                        cpu_precision="double",
                        hide_progress_bars=True,
                        log_level=40,
                    )
                summary[profile], fields = _read(path, mode, profile)
                row = summary[profile]
                if profile == "yee":
                    reference = fields
                    continue
                if any(row[k] != summary["yee"][k] for k in ("dt", "offset")):
                    raise ValueError(f"Changed sample clock in {path}")
                if row["mesh"] != summary["none"]["mesh"]:
                    raise ValueError(f"Changed DG mesh in {path}")
                row.update(_metrics(reference, fields))
                row["spectrum"] = _spectrum(reference, fields, medium, row)
                measurements.setdefault(profile, []).append(row)
                print(
                    f"{key:23s} {profile:12s} reflected {row['reflected']:8.4%}  "
                    f"transmitted error {row['transmitted_error']:8.4%}  "
                    f"late residual {row['late_residual']:.2e}",
                    flush=True,
                )
            (directory / f"{key}.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )
    rms = {
        name: {
            field: float(np.sqrt(np.mean([row[field] ** 2 for row in rows])))
            for field in ("reflected", "transmitted_error", "late_residual")
        }
        for name, rows in measurements.items()
    }
    (directory / "rms.json").write_text(json.dumps(rms, indent=2, allow_nan=False) + "\n")
    return rms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=("none", "compact", "broadband", "auto"),
        default=["none", "compact", "broadband"],
    )
    parser.add_argument("--output", type=Path, default=Path("runs/dgtd_2d/validation"))
    parser.add_argument("--reuse-baselines", action="store_true")
    args = parser.parse_args()
    run(args.output, args.profiles, args.reuse_baselines)
