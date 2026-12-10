"""PEC-sphere RCS sweep. Run one case per process, with the CUDA device idle."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gprMax as g
import h5py
from testing.validation.sphere_farfield_study import CENTER, RADIUS, receivers
from gprMax.subgrids.dgtd.scattered_wave import ScatteredRickerPlaneWave


def run(folder, solver, size):
    folder.mkdir(exist_ok=True, parents=True)
    case = f"{solver}_{size:g}mm".replace(".", "p")
    path = folder / case
    if (folder / (case + ".h5")).exists():
        raise FileExistsError(path)
    scene = g.Scene()
    scene.add(g.TimeWindow(time=2.4e-9))
    if solver.startswith("fdtd"):
        dx = size * 0.001
        matched = solver == "fdtd90"
        center = 0.045 if matched else CENTER
        source_half = 0.018 if matched else 0.051
        scene.add(g.Domain(p1=(2 * center,) * 3))
        scene.add(g.Discretisation(p1=(dx,) * 3))
        scene.add(g.PMLThickness(thickness=round(0.015 / dx)))
        scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
        scene.add(g.DiscretePlaneWaveAxial(p1=(center-source_half,) * 3, p2=(center+source_half,) * 3, axis="x", psi=90, waveform_id="pulse"))
        scene.add(g.Sphere(p1=(center,) * 3, r=RADIUS, material_id="pec", averaging="n"))
        receivers(scene, False, center, 0.021 if matched else 0.057)
    else:
        geo = folder / (case + ".geo")
        geo.write_text(f"h={size:g};\n" + Path(__file__).with_name("pec_sphere_p2.geo").read_text())
        region = g.DGTDDomain(p1=(0.036,) * 3, p2=(0.126,) * 3, id="sphere")
        region.add(g.GmshGeometry(geo, length_scale=1e-3))
        region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, max_size=size*1e-3))
        region.add(g.DGTDSolver(field_order=2))
        region.add(g.PMLThickness(thickness_m=0.015))
        region.add(ScatteredRickerPlaneWave(frequency=3.5e9, origin=(CENTER,) * 3, delay=0.55e-9))
        receivers(region, True)
        scene.add(region)
    start = perf_counter()
    g.run(scenes=[scene], outputfile=path, gpu=[0], cpu_precision="double", gpu_precision="double", hide_progress_bars=True)
    meta = dict(solver=solver, size_mm=size, wall_seconds=perf_counter()-start, case=case)
    with h5py.File(folder / (case + ".h5")) as result:
        if solver == "dg":
            attrs = result["dgtd"].attrs
            meta.update(order=int(attrs["order"]), tetrahedra=int(attrs["tetrahedra"]),
                        mesh_hash=str(attrs["mesh_sha256"]), solve_seconds=float(attrs["time_loop_seconds"]))
    (folder / (case + ".json")).write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("solver", choices=("dg", "fdtd", "fdtd90"))
    parser.add_argument("size", type=float, help="Yee spacing or DG bulk mesh cap, in mm")
    args = parser.parse_args()
    run(args.folder, args.solver, args.size)
