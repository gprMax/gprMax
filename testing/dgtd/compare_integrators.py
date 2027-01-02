"""Compare standalone or subgrid time integrators on one DGTD mesh."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import h5py
import numpy as np
from scipy.constants import c

from gprMax.dgtd import STANDALONE_INTEGRATORS, SUBGRID_INTEGRATORS
from examples.dgtd.coaxial_monopole.spectra import BAND, db, load
from examples.dgtd.pec_sphere import sampling

CASES = ("sphere", "line", "monopole", "horn", "patch")


def _metadata(h):
    dg = h["dgtd"]
    a = dg.attrs
    coupled = a.get("coupling") == "dgtd_subgrid"
    output_dt = float(h.attrs["dt"])
    samples = int(h.attrs["Iterations"])
    identity = dict(
        mesh_sha256=str(a["mesh_sha256"]),
        order=int(a["order"]),
        tetrahedra=int(a["tetrahedra"]),
        backend=str(a["backend"]),
        region="subgrid" if coupled else "standalone",
    )
    if coupled:
        identity.update(host_dt_s=output_dt, host_samples=samples)
    result = dict(
        time_integrator=str(a["time_integrator"]),
        step_s=float(a.get("integration_dt", a["dt"])),
        output_dt_s=output_dt,
        samples=samples,
        slow_tetrahedra=int(a.get("slow_tetrahedra", 0)),
    )
    allowed = SUBGRID_INTEGRATORS if coupled else STANDALONE_INTEGRATORS
    if result["time_integrator"] not in allowed:
        raise ValueError(f"Unexpected time integrator for a {identity['region']} run")
    intervals = np.array([output_dt, result["step_s"]])
    if samples < 2 or not np.isfinite(intervals).all() or np.any(intervals <= 0):
        raise ValueError("Invalid recording window or integration step")
    local = result["time_integrator"].startswith("lts-")
    levels = int(a.get("lts_levels", 0)) if local else 1
    if not 1 <= levels <= 4:
        raise ValueError("Invalid local time-step metadata")
    result["lts_levels"] = levels
    span = 1 << (levels - 1)
    steps = 2 * int(a["substeps_per_half_step"]) if coupled else span
    if not np.isclose(output_dt, steps * result["step_s"], rtol=1e-12, atol=0):
        raise ValueError("The integration step is inconsistent with the recorded output interval")
    if "element_time_stride" in dg:
        stride = dg["element_time_stride"][:]
        if (
            stride.shape != (identity["tetrahedra"],)
            or not np.isin(stride, (1, 2, 4, 8)[:levels]).all()
            or (stride > 1).sum() != result["slow_tetrahedra"]
            or (steps // 2 if coupled else steps) % int(stride.max())
        ):
            raise ValueError("Invalid local time-step metadata")
        result["stride_counts"] = {
            str(int(s)): int(n) for s, n in zip(*np.unique(stride, return_counts=True))
        }
    elif local or result["slow_tetrahedra"]:
        raise ValueError("Missing element time strides")
    if "time_loop_seconds" in a:
        result["solve_s"] = float(a["time_loop_seconds"])
    elif (log := Path(h.filename).with_suffix(".log")).is_file():
        result["solve_s"] = sampling.read_solve_seconds(log)
    return identity, (samples - 1) * output_dt, result


def _sphere(path, result):
    from testing.dgtd.subgrid_pec_sphere.plot import mie_cuts, normalized_rcs, sphere_target

    with h5py.File(path) as h:
        if h["dgtd"].attrs.get("coupling") == "dgtd_subgrid":
            reference = mie_cuts(sphere_target(h["dgtd"]))
            sigma, _ = normalized_rcs(h)
        else:
            if not h["ntff/box/frequency/band/rcs_valid"][:].all():
                raise ValueError("Some incident frequencies are too weak for the Mie comparison")
            reference = mie_cuts(None)
            sigma = sampling.read_rcs(h)
        result["mie_rcs_rms_percent"] = float(
            100 * sampling.rms(sampling.relative_error(sigma, reference))
        )
        return sampling.read_fields(h)


def _coax(path, case, result):
    spectra, _, _, cuts = load(path)
    if np.any(np.abs(spectra) > 1.05):
        raise ValueError(f"Check power and late-time stability of the passive {case} in {path}")
    result["peak_s11_db"] = float(db(spectra[0]).max())
    if case == "line":
        if len(spectra) != 2 or cuts is not None:
            raise ValueError("Expected a two-port through-line")
        theory = np.exp(-2j * np.pi * BAND * 0.012 / c)
        result["max_s21_phase_error_deg"] = float(
            abs(np.angle(spectra[1] / theory, deg=True)).max()
        )
        return np.array(spectra)
    if len(spectra) != 1 or cuts is None:
        raise ValueError("Expected a one-port monopole and its radiation cut")
    return spectra[0], cuts


def _horn(path, result):
    from examples.dgtd.horn.spectra import gprmax_results

    run = gprmax_results(path)
    np.testing.assert_allclose(run["port_f"], np.linspace(8e9, 12e9, 41))
    np.testing.assert_allclose(run["theta"], np.repeat(np.arange(0, 181, 5), 72))
    np.testing.assert_allclose(run["phi"], np.tile(np.arange(0, 360, 5), 37))
    result["peak_s11_db"] = float(db(run["s"]).max())
    result["radiated_to_accepted"] = [float(f) for f in run["power_fraction"]]
    return run["s"], run["direction"]


def _patch(path, result):
    from examples.dgtd.microstrip_patch.plot import S_HZ, read_run

    spectrum, _, cuts = read_run(path)
    result["peak_s11_db"] = float(db(spectrum).max())
    result["minimum_s11_db"] = float(db(spectrum).min())
    result["frequency_at_minimum_hz"] = float(S_HZ[np.argmin(abs(spectrum))])
    return spectrum, cuts.normalized_E.to_numpy()


def compare(case, paths):
    """Use the first run as the reference for complex sample differences."""
    if case not in CASES:
        raise ValueError(f"Unknown comparison case {case!r}")
    runs = []
    for path in paths:
        with h5py.File(path) as h:
            config, duration, result = _metadata(h)
            attrs = h["dgtd"].attrs
            model = tuple(
                np.asarray(attrs.get(key, "")).tolist()
                for key in (
                    "constitutive_axes_xyz",
                    "materials",
                    "pml_formulation",
                    "pml_thickness_m",
                    "impedance_sha256",
                    "boundaries",
                    "interface_matching",
                    "interface_matching_version",
                    "phase_correction",
                )
            )
        if not runs:
            identity, window = config, duration
            physics = model
        elif config != identity or not np.isclose(duration, window, rtol=1e-12, atol=0):
            raise ValueError(f"{path} has a different mesh, order, backend or recording window")
        elif model != physics:
            raise ValueError(f"{path} has different constitutive, boundary or interface data")
        if any(
            old["time_integrator"] == result["time_integrator"]
            and old["lts_levels"] == result["lts_levels"]
            for old in runs
        ):
            raise ValueError("Supply one file per integrator and level count")
        if case == "sphere":
            value = _sphere(path, result)
        elif case == "horn":
            value = _horn(path, result)
        elif case == "patch":
            value = _patch(path, result)
        else:
            value = _coax(path, case, result)
        if not runs:
            reference = value
        if case == "sphere":
            if not np.linalg.norm(reference):
                raise ValueError("Empty reference scattering field")
            result["relative_complex_field_difference"] = float(
                np.linalg.norm(value - reference) / np.linalg.norm(reference)
            )
        else:
            result["max_complex_s11_difference"] = float(abs(value[0] - reference[0]).max())
            delta = value[1] - reference[1]
            if case == "horn":
                result["rms_directivity_difference_db"] = float(np.sqrt(np.mean(delta**2)))
            else:
                key = (
                    "max_complex_s21_difference"
                    if case == "line"
                    else "max_normalized_cut_difference"
                )
                result[key] = float(abs(delta).max())
        runs.append(result)
    if len(runs) < 2:
        raise ValueError("Supply at least two integrations on one mesh")
    return dict(case=case, **identity, last_sample_s=window, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("files", type=Path, nargs="+", help="HDF5 runs, reference first")
    args = parser.parse_args()
    print(json.dumps(compare(args.case, args.files), indent=2, allow_nan=False))
