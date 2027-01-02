"""Seeded soil echo comparison with fixed bin assignments and a lossy inclusion."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from testing.dgtd.hp_refinement.controls import OrderSolver
from testing.dgtd.hp_refinement.ground.run import GATE, TIMES, WINDOW, measure


def scene(degree, hp, present):
    model = g.Scene()
    model.add(g.DomainMode(mode="TM"))
    model.add(g.OMPThreads(n=1))
    model.add(g.TimeWindow(time=WINDOW))
    domain = g.DGTDDomain((0, 0, 0), (0.36, 0.30, np.inf))
    model.add(domain)
    domain.add(
        g.DGTDMesh(
            "coarser", max_frequency=1.5e9, max_size=0.018, terrain_intervals=16, geometry_order=1
        )
    )
    domain.add(OrderSolver(field_order=degree, time_integrator="lts-ab3", hp_refinement=hp))
    domain.add(g.PMLThickness(thickness_m=0.04))
    domain.add(g.Material(id="base", er=4, mr=1, se=0.01, sm=0))
    domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.10, np.inf), material_id="base"))
    # Both models have the same fitted rectangle. Only its conductivity changes.
    domain.add(g.Material(id="insert", er=4, mr=1, se=0.3 if present else 0.01, sm=0))
    domain.add(g.Box(p1=(0.16, 0.06, 0), p2=(0.20, 0.09, np.inf), material_id="insert"))
    domain.add(
        g.SoilPeplinski(
            sand_fraction=0.5,
            clay_fraction=0.2,
            bulk_density=1.5,
            sand_density=2.66,
            water_fraction_lower=0.05,
            water_fraction_upper=0.14,
            id="soil",
        )
    )
    domain.add(
        g.FractalBox(
            p1=(0, 0.1, 0),
            p2=(0.36, 0.16, np.inf),
            frac_dim=1.5,
            weighting=(1, 1, 1),
            n_materials=3,
            mixing_model_id="soil",
            seed=42,
            id="ground",
        )
    )
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    domain.add(g.HertzianDipole((0.15, 0.18, np.inf), "z", "pulse"))
    domain.add(g.Rx(p1=(0.21, 0.18, np.inf), outputs=["Ez"]))
    return model


def run(directory, gpu=None):
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    fixed = None
    controls = [("p4", 4, False), ("p3", 3, False), ("p2", 2, False), ("mixed", 3, True)]
    for case, degree, hp in controls:
        traces = []
        elapsed = 0
        for present in (False, True):
            path = directory / f"{case}_{int(present)}.h5"
            start = perf_counter()
            g.run(
                scenes=[scene(degree, hp, present)],
                outputfile=path,
                gpu=[gpu] if gpu is not None else None,
                log_level=40,
                hide_progress_bars=True,
            )
            duration = perf_counter() - start
            elapsed += duration
            data, trace = measure(path, duration)
            with h5py.File(path) as f:
                dg = f["dgtd"]
                mesh = [dg[key][:] for key in ("vertices", "tri", "tri_group", "tri_names")]
                if fixed is None:
                    fixed = mesh
                for before, after in zip(fixed, mesh):
                    np.testing.assert_array_equal(before, after)
            traces.append(trace)
        echo = (traces[1] - traces[0])[GATE]
        if case == "p4":
            reference = echo
            assert np.linalg.norm(reference) > 0
        results[case] = dict(
            field_dofs=data["field_dofs"],
            degree_counts=data["degree_counts"],
            relative_l2=float(np.linalg.norm(echo - reference) / np.linalg.norm(reference)),
            peak_ns=float(TIMES[GATE][np.argmax(np.abs(echo))] * 1e9),
            total_pair_s=elapsed,
            mesh_sha256=data["mesh_sha256"],
        )
        print(case, results[case], flush=True)
    (directory / "seeded.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    run(args.output, args.gpu)
