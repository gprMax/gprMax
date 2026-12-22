"""Run identical DGTD cases against a local double-precision CPU reference.

Run once per platform, selecting either cuda (device zero) or metal. This
checks numerical outputs, not where each calculation runs or how fast it is.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.acceleration_audit.trace_transfers import standalone_case
from tests.dgtd.test_dgtd_api import _run_coupled
from tests.dgtd.test_mesh_refinement import run


def standalone(path, device):
    options = {"CUDA": {"gpu": [0]}, "Metal": {"metal": True}, "OpenMP": {}}
    with (
        h5py.File(run(standalone_case(), path, **options[device])) as h,
        h5py.File(path.parent / f"{path.name}_snaps" / "point.h5") as snap,
    ):
        dg = h["dgtd"]
        pilot = dg["mesh_refinement/pass_1"]
        assert pilot.attrs["accepted"]
        assert dg.attrs["backend"] == device
        assert dg.attrs["time_integrator"] == "lts-ab3"
        print(device, "field_precision", dg.attrs.get("field_precision", "(absent)"),
              "final_fields dtype", dg["final_fields"].dtype)
        fields = dg["final_fields"][:]
        far = h["ntff/surface/frequency/ff/far_field/cut/fields"]
        data = {
            "pilot scores": pilot["scores"][:],
            "receiver Ez": h["rxs/rx1/Ez"][:],
            "feed voltage": h["ports/feed/Vtotal"][:],
            "feed current": h["ports/feed/Itotal"][:],
            "snapshot Ez": snap["Ez"][:],
            "energy": dg["convergence/field_energy_J"][:],
            "far field": np.stack([far["Etheta"][:], far["Ephi"][:]]),
            "final E": fields[..., :3],
            "final H": fields[..., 3:],
        }
        return dg.attrs["mesh_sha256"], data


def coupled(path, device, drive):
    options = {"CUDA": {"gpu": 0}, "Metal": {"metal": True, "precision": "single"}, "OpenMP": {}}
    paths = {"CUDA": "gpu_double.h5", "Metal": "metal_single.h5", "OpenMP": "cpu_double.h5"}
    case = dict(method="lts-verlet")
    if drive == "host":
        case.update(interface_matching="broadband-phase", host_courant=1.0)
    traces = _run_coupled(path, drive, **case, **options[device])
    names = ["DG Ez" if drive == "host" else "feed voltage", "Yee Ez", "far field"]
    if drive == "network":
        names.append("network current")
    with h5py.File(path / paths[device]) as h:
        dg = h["dgtd"]
        assert dg.attrs["backend"] == device
        print(device, "field_precision", dg.attrs.get("field_precision", "(absent)"),
              "DG trace dtype", traces[0].dtype, "Yee trace dtype", traces[1].dtype)
        return dg.attrs["mesh_sha256"], dict(zip(names, traces, strict=True))


def compare(device, reference, observed):
    cpu_mesh, expected = reference
    gpu_mesh, actual = observed
    assert cpu_mesh == gpu_mesh, "different meshes invalidate pointwise comparisons"
    assert actual.keys() == expected.keys()
    for label, ref in expected.items():
        values = actual[label]
        assert ref.shape == values.shape
        assert np.isfinite(ref).all() and np.isfinite(values).all()
        peak = np.max(np.abs(ref))
        assert peak > 0, f"empty signal for {label}"
        error = np.max(np.abs(values - ref)) / peak
        print(f"  {label:18} peak-normalized maximum error {error:.4g}")
        # Use separate scales for observables in different units and for E and H.
        rtol, atol = (1e-7, 1e-8) if device == "CUDA" else (3e-5, 3e-5)
        if device == "Metal" and label == "energy":
            rtol, atol = 2e-4, 1e-9
        np.testing.assert_allclose(values, ref, rtol=rtol, atol=atol * peak, err_msg=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "metal"))
    device = {"cuda": "CUDA", "metal": "Metal"}[parser.parse_args().backend]
    with tempfile.TemporaryDirectory(prefix="dgtd_compare_") as work:
        root = Path(work)
        print("Standalone LTS-AB3")
        compare(device, standalone(root / "cpu", "OpenMP"), standalone(root / "gpu", device))
        for drive in ("host", "network"):
            print(f"Coupled LTS-Verlet with {drive} drive")
            path = root / drive
            path.mkdir()
            compare(device, coupled(path, "OpenMP", drive), coupled(path, device, drive))


if __name__ == "__main__":
    main()
