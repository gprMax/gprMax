"""Time independent transmitter positions with a new, exact or shared P2 pilot."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import gprMax as g
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

WINDOW = 1.4e-9
TIMES = np.linspace(0.0, WINDOW, 701)


def model(x, policy, directory):
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(time=WINDOW))
    scene.add(g.OMPThreads(n=1))
    domain = g.DGTDDomain((0, 0, 0), (0.16, 0.12, np.inf))
    domain.add(g.DGTDMesh("coarser", max_frequency=1.5e9, max_size=0.028, geometry_order=1))
    degree = 6 if policy == "P6" else 5
    hp = None
    if not policy.startswith("P"):
        hp = _DegreePolicy(
            selector="cost",
            min_order=3,
            refine_fraction=1 / 3,
            pilot_cache=directory / ("shared" if policy == "shared" else "exact"),
            pilot_group="antenna" if policy == "shared" else None,
        )
    domain.add(OrderSolver(field_order=degree, time_integrator="lts-ab3", hp_refinement=hp))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    domain.add(g.HertzianDipole((x, 0.057, np.inf), "z", "pulse"))
    domain.add(g.Rx(p1=(0.113, 0.063, np.inf), outputs=["Ez"]))
    scene.add(domain)
    return scene


def solve(x, policy, directory):
    scene = model(x, policy, directory)
    path = directory / policy
    start = perf_counter()
    g.run(
        scenes=[scene],
        outputfile=path,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    elapsed = perf_counter() - start
    with h5py.File(path.with_suffix(".h5")) as output:
        dg = output["dgtd"]
        values = output["rxs/rx1/Ez"][:]
        time = np.arange(len(values)) * output.attrs["dt"]
        np.testing.assert_allclose(time[-1], WINDOW, atol=1e-20, rtol=0)
        assert np.isfinite(values).all() and np.any(values)
        samples = CubicSpline(time, values)(TIMES)
        if "hp" in dg:
            metadata = dg["mesh_refinement/pass_1"].attrs
            orders = dg["hp/orders"][:]
            assert metadata["pilot_cache_hit"] == (
                policy == "replay" or (policy == "shared" and x != 0.055)
            )
        else:
            metadata = {}
            orders = np.full(dg.attrs["triangles"], dg.attrs["order"])
        row = dict(
            source_x_m=x,
            policy=policy,
            triangles=len(orders),
            active_dofs=3 * ((orders + 1) * (orders + 2) // 2).sum(),
            hit=metadata.get("pilot_cache_hit", ""),
            same_source=metadata.get("pilot_cache_same_excitation", ""),
            pilot_s=metadata.get("pilot_seconds", 0),
            pilot_evolution_s=metadata.get("pilot_advance_seconds", 0),
            loop_s=dg.attrs["time_loop_seconds"],
            total_s=elapsed,
        )
        return row, samples, orders, dg.attrs["mesh_sha256"]


def runs(directory):
    for x in (0.055, 0.057, 0.065):
        data = {k: solve(x, k, directory) for k in ("P5", "P6", "fresh", "replay", "shared")}
        assert len({v[-1] for v in data.values()}) == 1
        reference = data["P6"][1]
        fresh = data["fresh"][1]
        np.testing.assert_array_equal(fresh, data["replay"][1])
        for row, samples, orders, _ in data.values():
            row["relative_l2_vs_P6"] = np.linalg.norm(samples - reference) / np.linalg.norm(
                reference
            )
            row["relative_l2_vs_fresh"] = np.linalg.norm(samples - fresh) / np.linalg.norm(fresh)
            row["changed_orders"] = np.count_nonzero(orders != data["fresh"][2])
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as root, args.output.open("w", newline="") as file:
        for i, row in enumerate(runs(Path(root))):
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)
