"""Compare ordinary and joint refinement on homogeneous and seeded GPR shots."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

import gprMax as g
from testing.dgtd.hp_refinement.ground import run, seeded


def scene(case, present, hp):
    if case == "pipe":
        model = run.scene("uniform2", present)
    else:
        model = seeded.scene(2, False, present)
    model.dgtd_domain.mesh = replace(model.dgtd_domain.mesh, preset="normal")
    policy = g.DGTDMeshRefinement(
        pilot_preset="production",
        fraction=0.01,
        target_size=0.007,
        max_work_ratio=3,
        hp_refinement=hp,
    )
    model.dgtd_domain.solver = g.DGTDSolver(
        field_order=2, time_integrator="lts-ab3", mesh_refinement=policy
    )
    return model


def compare(output, case):
    output.mkdir(exist_ok=True, parents=True)
    rows, echoes = {}, {}
    for hp in (False, True):
        pair = "joint" if hp else "mesh"
        traces = []
        for present in (False, True):
            name = f"{case}_{pair}_{int(present)}"
            path = output / (name + ".h5")
            if not path.exists():
                start = perf_counter()
                g.run(
                    scenes=[scene(case, present, hp)],
                    outputfile=output / name,
                    cpu_precision="double",
                    hide_progress_bars=True,
                    log_level=40,
                )
                elapsed = perf_counter() - start
            else:
                elapsed = None
            data, trace = run.measure(path, elapsed)
            traces.append(trace)
            if hp:
                before = rows[f"{case}_mesh_{int(present)}"]
                with h5py.File(path) as f:
                    step = f["dgtd/mesh_refinement/pass_1"]
                    assert (
                        step.attrs["hp_reference_mesh_sha256"] == before["mesh_sha256"]
                    )
                    for key in ("integration_dt_ps", "sample_dt_ps"):
                        assert data[key] == before[key]
                    soil = step["hp_centers"][:, 1] < 0.16
                    score = step["hp_smoothness"][:]
                    data.update(
                        hp_reason=step.attrs["hp_reason"],
                        soil_cells=int(soil.sum()),
                        smooth_soil=int((soil & (score <= 0.1)).sum()),
                        very_smooth_soil=int((soil & (score <= 0.025)).sum()),
                    )
                    data.update(
                        {
                            key: str(val)
                            for key, val in step.attrs.items()
                            if key.startswith("hp_p")
                        }
                    )
            rows[name] = data
            print(name, data, flush=True)
        echoes[pair] = (traces[1] - traces[0])[run.GATE]
    mesh, joint = echoes["mesh"], echoes["joint"]
    rows["relative_change"] = float(np.linalg.norm(mesh - joint) / np.linalg.norm(mesh))
    if case == "pipe":
        reference = np.loadtxt(
            Path(run.__file__).parent / "results/echoes.csv", delimiter=","
        )[run.GATE, 1]
        for name, echo in echoes.items():
            rows[name + "_error"] = float(
                np.linalg.norm(echo - reference) / np.linalg.norm(reference)
            )
    (output / (case + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
    print(case, rows["relative_change"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("case", choices=["pipe", "seeded"])
    args = parser.parse_args()
    compare(args.output, args.case)
