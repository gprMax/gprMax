"""Matched 4 ns inset antenna comparison using the stored manually refined references."""

import argparse
import json
import sys
import warnings
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from examples.dgtd.mesh_refinement.inset import FREQUENCIES, build_scene, spectrum
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import with_orders

CASES = ("uniform", "h", "p", "p_board", "matched", "hp", "guarded")


def run(output, case, gpu, *, expanded=False):
    output.mkdir(parents=True, exist_ok=True)
    name = output / case
    if name.with_suffix(".h5").exists():
        raise FileExistsError(name)
    scene = build_scene(mesh_refinement=case in ("h", "hp", "matched", "guarded"))
    domain = scene.dgtd_domain
    domain.mesh = replace(domain.mesh, geometry_order=1)
    if case in ("p", "hp", "matched", "guarded", "p_board"):
        # Keep P2 on the PCB and a small air layer around the printed conductors.
        def board(xyz):
            return np.all(np.abs(xyz - [0.0, 0.0, 0.0008]) < [0.023, 0.025, 0.004], axis=1)

        domain.solver = with_orders(
            domain.solver,
            hp_refinement=_DegreePolicy(
                resolve_frequency=FREQUENCIES[-1],
                refine_fraction=0.35,
                min_order=2 if case == "matched" else 1,
                protect=board if case in ("guarded", "p_board") else None,
            ),
        )
    start = perf_counter()
    # Exercise the original history-only layout on the same solver build.
    control = (
        patch("gprMax.dgtd.standalone._compact_eligible", return_value=False)
        if expanded else nullcontext()
    )
    with control:
        g.run(
            scenes=[scene],
            outputfile=name,
            gpu=[gpu] if gpu is not None else None,
            log_level=40,
            hide_progress_bars=True,
        )
    elapsed = perf_counter() - start
    return measure(name.with_suffix(".h5"), elapsed)


def measure(path, elapsed):
    ref = Path(__file__).resolve().parents[4] / "examples/dgtd/mesh_refinement/results/reference_s11.csv"
    f, a, b, c, d = np.loadtxt(ref, delimiter=",", skiprows=1).T
    np.testing.assert_allclose(f * 1e9, FREQUENCIES)
    with h5py.File(path) as h:
        dg, port = h["dgtd"], h["ports/input"]
        cutoff = port["polynomial_intervals_per_wavelength"][1] * port["frequency"][1] / 10
        if cutoff < FREQUENCIES[-1]:
            warnings.warn(
                f"Coarse mesh above {cutoff / 1e9:.3f} GHz. Check S11 on a finer mesh.",
                RuntimeWarning,
                stacklevel=2,
            )
        np.testing.assert_allclose(port["time"][-1], 4e-9, atol=1e-17, rtol=1e-5)
        np.testing.assert_allclose(port.attrs["GapLength"], 0.0016)
        np.testing.assert_allclose(port.attrs["ReferenceImpedance"], 50.0)
        s = spectrum(port, FREQUENCIES)
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite S11")
        i = np.argmin(abs(s))
        k = len(dg["element_time_stride"])
        hp = dg.get("hp")
        orders = hp["orders"][:] if hp is not None else np.full(k, 2)
        loop = float(dg.attrs["time_loop_seconds"])
        report = dict(
            case=path.stem,
            mesh_sha256=dg.attrs["mesh_sha256"],
            tetrahedra=k,
            time_strides={
                str(i): int(np.sum(dg["element_time_stride"][:] == i)) for i in (1, 2, 4, 8)
            },
            output_samples=len(port["time"]),
            p1=int((orders == 1).sum()),
            p2=int((orders == 2).sum()),
            dof_ratio=float(hp.attrs["dof_ratio"]) if hp is not None else 1.0,
            dt_ps=float(dg.attrs["integration_dt"] * 1e12),
            cutoff_GHz=float(cutoff / 1e9),
            minimum_GHz=float(f[i]),
            minimum_dB=float(20 * np.log10(abs(s[i]))),
            rms_04=float(np.sqrt(np.mean(abs(s - (a + 1j * b)) ** 2))),
            rms_06=float(np.sqrt(np.mean(abs(s - (c + 1j * d)) ** 2))),
            loop_seconds=loop,
            total_seconds=elapsed,
        )
        if hp is not None:
            report["storage"] = hp.attrs["storage"]
            for key in (
                "history_bytes", "full_history_bytes", "transfer_bytes", "active_dofs",
                "volume_bytes", "full_volume_bytes", "maxwell_table_bytes", "tier_bytes", "register_bytes",
            ):
                if key in hp.attrs:
                    report[key] = int(hp.attrs[key])
        if "mesh_refinement" in dg:
            refinement = dg["mesh_refinement"]
            report["refinement_seconds"] = float(refinement.attrs["elapsed_seconds"])
            report["remeshed"] = bool(refinement["pass_1"].attrs["accepted"])
        np.savetxt(
            path.with_suffix(".csv"),
            np.array([f, s.real, s.imag]).T,
            delimiter=",",
            header="frequency_GHz,S11_real,S11_imag",
            fmt="%.12g",
        )
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--expanded", action="store_true", help="Use the expanded CUDA hp control")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=CASES,
    )
    args = parser.parse_args()
    for case in args.cases:
        print(run(args.output, case, args.gpu, expanded=args.expanded), flush=True)
