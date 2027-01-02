"""Check tetrahedral hp placement in homogeneous and layered lossy soil."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.hp_refinement.volume import compare


def scene(depth, hp):
    # Keep the wavelength in soil and the number of source cycles equal
    # to those of the 100 mm air example. All three probes are in soil.
    model = g.Scene()
    model.add(g.TimeWindow(time=1.26e-9))
    model.add(g.OMPThreads(n=2))
    domain = g.DGTDDomain((0.0,) * 3, (0.1,) * 3)
    domain.add(
        g.DGTDMesh(
            max_frequency=2e9,
            geometry_order=1,
            elements_per_wavelength=16,
            interface_factor=1,
            growth_rate=1.85,
            feed_refinement=False,
        )
    )
    policy = g.DGTDMeshRefinement(
        hp_refinement=hp,
        pilot_duration=0.90e-9,
        pilot_preset="fine",
        indicator="gradient",
        max_work_ratio=6,
        target_size=0.001,
    )
    domain.add(g.DGTDSolver(time_integrator="lts-ab3", mesh_refinement=policy))
    domain.add(g.PMLThickness(thickness=0))
    domain.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    domain.add(g.Box(p1=(0.0,) * 3, p2=(0.1, 0.1, depth), material_id="soil"))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=0.5e9, id="pulse"))
    domain.add(g.HertzianDipole(p1=(0.031,) * 3, polarisation="z", waveform_id="pulse"))
    domain.add(g.Rx(p1=(0.04,) * 3))
    domain.add(g.Rx(p1=(0.052, 0.047, 0.039), outputs=["Ez"]))
    domain.add(g.Rx(p1=(0.048, 0.031, 0.031), outputs=["Ez"]))
    model.add(domain)
    return model


def material_counts(dg):
    material = dg["tet_group"][:]
    orders = dg["hp/orders"][:] if "hp" in dg else np.full(len(material), 2)
    counts = {}
    for i, name in enumerate(dg["tet_names"].asstr()[:]):
        degrees, cells = np.unique(orders[material == i], return_counts=True)
        counts[name] = {f"P{p}": int(n) for p, n in zip(degrees, cells, strict=True)}
    return counts


def solve(folder, depth, *, gpu=None, metal=False):
    folder.mkdir(exist_ok=True, parents=True)
    hp = g.DGTDHPRefinement(calibration="refresh")
    for name, policy in (("mesh", False), ("joint", hp)):
        g.run(
            scenes=[scene(depth, policy)],
            outputfile=folder / name,
            gpu=None if gpu is None else [gpu],
            metal=metal or None,
            hide_progress_bars=True,
            log_level=40,
        )
    result = compare(folder / "mesh.h5", folder / "joint.h5")
    with h5py.File(folder / "joint.h5") as f:
        result["orders_by_material"] = material_counts(f["dgtd"])
    result["soil_depth_mm"] = depth * 1000
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--gpu", type=int)
    backend.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    metrics = {
        name: solve(args.output / name, depth, gpu=args.gpu, metal=args.metal)
        for name, depth in (("soil", 0.1), ("layers", 0.064))
    }
    report = json.dumps(metrics, indent=2)
    (args.output / "dielectric.json").write_text(report + "\n")
    print(report)
