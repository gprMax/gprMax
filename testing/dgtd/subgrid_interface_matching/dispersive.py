"""Compare homogeneous dispersive DGTD inserts with all-Yee pulses at full Courant.

Use the finite-box pulse study's native four-cell P2 insert, axial dipole,
upstream and downstream Ez probes, and eight-cell PML. Both grids inherit
the same background law. Relative L2 errors use all samples without alignment.
The upstream residual includes finite-box scattering and dipole near fields.
"""

import csv
import json
import sys
from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from gprMax.dgtd import runtime
from testing.dgtd.lossy_matching import cavity, pulse

DX, FREQUENCY, STEPS = 0.003, 1.5e9, 512


def _properties(name):
    # Freeze one PeplinskiSoil bin at 10% water. See the README for the mixture.
    if name == "soil":
        return 5.773915380180274, 0.03244176065540203
    # These values would qualify for a conductive profile without poles.
    return 4.0, 0.01


# Debye times are in seconds, resonance and plasma frequencies in Hz,
# and damping and collision rates in inverse seconds.
CASES = {
    "soil": (
        g.AddDebyeDispersion,
        {"er_delta": [2.037383995633208], "tau": [8.099395053946554e-12]},
    ),
    "debye": (g.AddDebyeDispersion, {"er_delta": [2.0], "tau": [80e-12]}),
    "debye2": (g.AddDebyeDispersion, {"er_delta": [1.2, 0.8], "tau": [30e-12, 200e-12]}),
    "lorentz": (g.AddLorentzDispersion, {"er_delta": [0.6], "omega": [2.5e9], "delta": [4e9]}),
    "drude": (g.AddDrudeDispersion, {"omega": [0.75e9], "alpha": [5e9]}),
    "drude_strong": (g.AddDrudeDispersion, {"omega": [1.5e9], "alpha": [5e9]}),
}


@contextmanager
def _omit_edge_poles():
    """Disable only polarization in the shared electric solve, retaining Ohmic loss."""
    bind = runtime.bind_yee_material
    omitted = False

    def without_poles(*args, **kwargs):
        nonlocal omitted
        if not kwargs.get("impulse", False) and len(kwargs.get("poles", ())):
            kwargs["poles"] = None
            omitted = True
        return bind(*args, **kwargs)

    with patch.object(runtime, "bind_yee_material", without_poles):
        yield
    if not omitted:
        raise ValueError("The diagnostic control did not intercept the shared electric poles")


def _check_medium(dg, name, params, poles):
    a = dg.attrs
    er, se = _properties(name)
    if (
        a["interface_matching_requested"] != "auto"
        or a["interface_matching"] != "none"
        or "yee_storage" in dg
        or a["field_precision"] != "double"
        or a["yee_electric_poles"] != poles
    ):
        raise ValueError(f"Unexpected interface or precision for {name}")
    np.testing.assert_allclose(a["yee_electric_loss_rate"], se / (er * g.config.e0))
    np.testing.assert_array_equal(dg["volume_properties"][:], [[er, se, 1, 0]])
    expected = {
        "id": "background",
        "er": er,
        "se": se,
        "mr": 1,
        "sm": 0,
        "law": {
            g.AddDebyeDispersion: "debye",
            g.AddLorentzDispersion: "lorentz",
            g.AddDrudeDispersion: "drude",
        }[CASES[name][0]],
        "deltaer": params.get("er_delta", []),
        "tau": params.get("tau", params.get("omega")),
        "alpha": params.get("delta", params.get("alpha", [])),
    }
    if json.loads(a["constitutive_axes_xyz"]) != [[expected] * 3]:
        raise ValueError(f"DG volume does not reproduce the {name} background")


def _add_dispersion(scene, name, material):
    law, params = CASES[name]
    poles = len(params.get("tau", params.get("omega")))
    scene.add(law(poles=poles, material_ids=[material], **params))
    return poles


def _trace(folder, name, mode, gpu, refinement=1):
    coupled = mode != "yee"
    steps = STEPS * refinement
    scene = pulse._scene(
        *_properties(name),
        DX,
        FREQUENCY,
        steps,
        coupled,
        half_width=2,
        native=True,
        refinement=refinement,
    )
    poles = _add_dispersion(scene, name, "background")
    stem = folder / f"{name}_{mode}"
    with _omit_edge_poles() if mode == "omit" else nullcontext():
        g.run(
            scenes=[scene],
            outputfile=stem,
            gpu=None if gpu is None else [gpu],
            cpu_precision="double",
            gpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
        )
    with h5py.File(stem.with_suffix(".h5")) as f:
        dt = f.attrs["dt"]
        np.testing.assert_allclose(
            dt, DX / refinement / (np.sqrt(3) * g.config.c), rtol=1e-12, atol=0
        )
        data = np.stack([f[f"rxs/rx{i}/Ez"][:] for i in (1, 2)])
        if data.shape != (2, steps) or data.dtype != np.float64 or not np.isfinite(data).all():
            raise ValueError(f"Incomplete or invalid traces for {stem}")
        if not np.all(np.linalg.norm(data, axis=1) > 0) or coupled != ("dgtd" in f):
            raise ValueError(f"Missing signal or unexpected model for {stem}")
        if not coupled:
            return data, {}
        dg = f["dgtd"]
        _check_medium(dg, name, CASES[name][1], poles)
        return data, {
            "dx_m": DX / refinement,
            "tetrahedra": dg.attrs["tetrahedra"],
            "slow_tetrahedra": dg.attrs["slow_tetrahedra"],
            "backend": dg.attrs["backend"],
            "mesh": dg.attrs["mesh_sha256"],
            "dt_s": dt,
            "substeps": 2 * dg.attrs["substeps_per_half_step"],
        }


def _ringdown(folder, name, gpu):
    """Track the field norm in a closed cavity with and without physical conductivity.

    The norm excludes polarization energy. It diagnoses sustained field
    growth, without assuming a conserved energy in the dispersive medium.
    """
    steps = 50_000
    dt = DX / (np.sqrt(3) * g.config.c)
    stop = 3.2 / FREQUENCY
    release = int(np.floor(stop / dt)) + 2
    er, se = _properties(name)
    for sigma in (0.0, se):
        prefix = folder / f"{name}_{'conductive' if sigma else 'zero_conductivity'}"
        scene = cavity._scene(er, sigma, DX, steps, FREQUENCY, stop)
        poles = _add_dispersion(scene, name, "medium")
        samples = cavity._solve(scene, prefix, None, steps, 50, er, DX, gpu, release)
        path = prefix.with_suffix(".h5")
        with h5py.File(path) as f:
            if f["dgtd"].attrs["yee_electric_poles"] != poles:
                raise ValueError("Wrong number of poles at the dispersive interface")
        report = cavity._summary(path, None, steps, er, sigma, dt, release, samples)
        yield {"law": name, "se": sigma, "steps": steps, **report}


def main():
    """Print metrics as CSV and optionally keep the reference and coupled HDF5 records."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Retain the HDF5 traces and metrics.csv")
    parser.add_argument("--gpu", type=int, help="CUDA device index (default OpenMP)")
    parser.add_argument("--law", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument(
        "--refinement",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="Divide pulse benchmark spacing by this factor at full Courant",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--omit", action="store_true", help="Also omit shared-edge polarization")
    options.add_argument("--cavity", action="store_true", help="Check 50,000-step PEC ringdown")
    args = parser.parse_args()
    if args.cavity and args.refinement != 1:
        parser.error("Refinement applies to the pulse benchmark only")
    records = []
    with TemporaryDirectory() as temp:
        folder = args.output or Path(temp)
        folder.mkdir(exist_ok=True, parents=True)
        for name in args.law:
            if args.cavity:
                for row in _ringdown(folder, name, args.gpu):
                    print(name, row["se"], row["total_late_over_early"], flush=True)
                    records.append(row)
                continue
            reference, _ = _trace(folder, name, "yee", args.gpu, args.refinement)
            previous = None
            for mode in ("dgtd", "omit") if args.omit else ("dgtd",):
                data, metadata = _trace(folder, name, mode, args.gpu, args.refinement)
                if previous is not None and metadata != previous:
                    raise ValueError(f"Different mesh or time stepping for {name} control")
                previous = metadata
                up, down = np.linalg.norm(data - reference, axis=1) / np.linalg.norm(
                    reference, axis=1
                )
                actual, expected = abs(data[1]), abs(reference[1])
                row = {
                    "law": name,
                    "mode": mode,
                    "upstream_residual": up,
                    "transmission_error": down,
                    "peak_ratio": actual.max() / expected.max(),
                    "peak_shift_steps": actual.argmax() - expected.argmax(),
                    **metadata,
                }
                if not records:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
                records.append(row)
        if args.output:
            pulse.write_rows(folder / "metrics.csv", records)


if __name__ == "__main__":
    main()
