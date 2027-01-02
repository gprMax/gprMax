"""Separate tetrahedral remeshing from degree changes in the volume benchmark."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.hp_refinement.volume import compare, scene
from gprMax.dgtd import refinement
from gprMax.dgtd.hp_mesh import Clock, Proposal, _neighbors


def uniform_control(self, report):
    # Diagnostic only. Repeat the winning sizing request but remove the degree
    # jump after sizing. This bypasses the production requirement for promotion.
    base = self.selected
    report["hp_reference_mesh_sha256"] = self._mesh_hash(base)
    order = self.policy.hp_refinement.max_order
    trial = next(
        candidate
        for candidate in refinement.proposals(
            base, self.samples, self.policy.hp_refinement, self.targets
        )
        if candidate.spec.order == order
    )
    degrees = Proposal.degrees

    def uniform(proposal, *args, **kwargs):
        orders, larger, rough = degrees(proposal, *args, **kwargs)
        orders.fill(proposal.nominal)
        return orders, larger, rough

    with patch.object(Proposal, "degrees", uniform):
        control = self._prepare_joint(trial, report, f"hp_p{order}")
    assert Clock.capture(control) == Clock.capture(base)
    assert np.all(control.op.hp.orders == trial.nominal)
    self.selected = control


def transition(rings, factor):
    original = refinement.proposals

    def proposals(reference, *args, **kwargs):
        adjacent = _neighbors(reference.op)
        for trial in original(reference, *args, **kwargs):
            scale = trial.targets.factors
            for _ in range(rings):
                edge = (scale > 1) & ((adjacent < 0) | (scale[adjacent] <= 1)).any(
                    axis=1
                )
                scale[edge] = factor
            yield trial

    return patch.object(refinement, "proposals", proposals)


def differences(a, b, components, rx):
    x, y = (np.array([f[f"rxs/{rx}/{c}"][:] for c in components]) for f in (a, b))
    return float(np.linalg.norm(x - y) / np.linalg.norm(x))


def diagnostics(folder):
    result = {}
    with h5py.File(folder / "uniform.h5") as a, h5py.File(folder / "joint.h5") as b:
        np.testing.assert_allclose(
            a["dgtd/vertices"][:], b["dgtd/vertices"][:], atol=1e-12, rtol=0
        )
        cells = [
            sorted(map(tuple, np.sort(f["dgtd/tet"][:, :4], axis=1))) for f in (a, b)
        ]
        assert cells[0] == cells[1]
        result["mixed_vs_uniform"] = {
            rx: differences(a, b, ["Ez"], rx) for rx in a["rxs"]
        }
    for name in ("joint", "uniform", "buffer1", "buffer2", "ramp125", "ramp150"):
        path = folder / (name + ".h5")
        run = compare(folder / "mesh.h5", path)
        if name not in ("joint", "uniform") and not run["planner"]["hp_accepted"]:
            result[name] = run["planner"]["hp_reason"]
            continue
        with h5py.File(folder / "mesh.h5") as a, h5py.File(path) as b:
            result[name] = {
                "tetrahedra": run["tetrahedra"][1],
                "relative_l2": run["relative_l2"],
                "rx1_vector_l2": differences(a, b, ["Ex", "Ey", "Ez"], "rx1"),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Completed volume run at resolution 14"
    )
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    with h5py.File(args.folder / "joint.h5") as joint:
        step = joint["dgtd/mesh_refinement/pass_1"].attrs
        if not step["hp_accepted"]:
            raise ValueError("The joint run must select a mixed-order mesh")
        ceiling = int(step["hp_order_ceiling"])
    for name, control in (
        (
            "uniform",
            patch.object(refinement.Refinement, "_joint_trial", uniform_control),
        ),
        ("buffer1", transition(1, 1)),
        ("buffer2", transition(2, 1)),
        ("ramp125", transition(1, 1.25)),
        ("ramp150", transition(1, 1.5)),
    ):
        hp = g.DGTDHPRefinement(
            max_order=ceiling, calibration="refresh", retry_wavelength=True
        )
        with control:
            g.run(
                scenes=[scene(14, hp)],
                outputfile=args.folder / name,
                gpu=None if args.gpu is None else [args.gpu],
                hide_progress_bars=True,
                log_level=40,
            )
    (args.folder / "transitions.json").write_text(
        json.dumps(diagnostics(args.folder), indent=2) + "\n"
    )
