"""Shared validation, provenance and plot conventions for the antenna benchmarks."""

import json
from pathlib import Path

import h5py
import numpy as np

# Draw sparse FEM samples above the curves, with open circles so overlap stays visible.
STYLES = {
    "gprMax FDTD": dict(color="#bf5221", ls="--", lw=1.6),
    "gprMax DGTD": dict(color="#007972", lw=1.9),
    "COMSOL": dict(color="#172f48", marker="o", mfc="white", ms=4, mew=1, lw=1),
}


def read_samples(path):
    """Preserve full floating-point precision when reusing archived solver rows."""
    import pandas as pd

    # Round-trip conversion is the default in pandas 3 and later.
    options = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    return pd.read_csv(path, **options)


def style_axes(axes):
    for ax in np.asarray(axes).flat:
        ax.set_axisbelow(True)
        ax.grid(color="#dae3eb", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9faebe")
        ax.tick_params(length=3, color="#9faebe")


def yee_metadata(path, frequencies):
    """Check that the numerical feed covers the published comparison bins."""
    with h5py.File(path) as h:
        port = h["eigenmode_ports/port1"]
        anchors = port.attrs["AnchorFrequencies"]
        if len(anchors) < 2 or anchors[0] > min(frequencies) or anchors[-1] < max(frequencies):
            raise ValueError(f"The Yee feed needs broadband modal coverage of the comparison band in {path}")
        tracking = port.get("mode_tracking")
        return dict(
            output_dt_s=float(h.attrs["dt"]),
            recorded_steps=int(h.attrs["Iterations"]),
            cells=h.attrs["nx_ny_nz"].tolist(),
            spacing_m=h.attrs["dx_dy_dz"].tolist(),
            solve_seconds=float(h.attrs["time_loop_seconds"]),
            tracking=str(port.attrs["Tracking"]),
            midpoint_refinement=bool(tracking is not None and tracking.attrs.get("MidpointRefinementEnabled", False)),
            anchor_policy=str(port.attrs["ResolvedAnchorPolicy"]),
            active_anchors=len(anchors),
            adaptive_anchors=len(tracking["adaptive_frequencies"]) if tracking is not None else 0,
        )


def run_metadata(path, frequencies):
    """Describe a standalone solve, checking all published bins on each port.

    A tracking band can include additional mode-solve frequencies outside the
    source bandwidth. Record those separately from the measured S-parameters.
    """
    frequencies = np.asarray(frequencies)
    with h5py.File(path) as h:
        dg = h["dgtd"]
        a = dg.attrs
        ports = {}
        for name, port in h["eigenmode_ports"].items():
            recorded = port["frequency"][:]
            i = np.searchsorted(recorded, frequencies)
            if np.any(i >= len(recorded)) or not np.allclose(recorded[i], frequencies, rtol=1e-12):
                raise ValueError(f"Missing requested frequencies on {name} in {path}")
            valid = port["power_wave_valid_S"][:].astype(bool)
            valid &= port["coefficient_valid_S"][:].astype(bool)
            valid &= np.isfinite(port["S"][:])
            if not valid[:, i].all():
                raise ValueError(f"Invalid in-band scattering data on {name} in {path}")
            ports[name] = dict(
                valid_bins=len(i),
                invalid_out_of_band_hz=recorded[~valid.all(axis=0)].tolist(),
            )
        if not ports:
            raise ValueError(f"No eigenmode ports in {path}")
        counts = {}
        if "element_time_stride" in dg:
            strides, sizes = np.unique(dg["element_time_stride"][:], return_counts=True)
            counts = {str(k): int(n) for k, n in zip(strides, sizes)}
        summary = dict(
            order=int(a["order"]),
            geometry_order=int(a["geometry_order"]),
            backend=str(a["backend"]),
            precision=str(dg["final_fields"].dtype),
            gmsh_version=str(a["gmsh_version"]),
            preset=json.loads(a["mesh_sizing"])["preset"],
            mesh_hash=str(a["mesh_sha256"]),
            tetrahedra=int(a["tetrahedra"]),
            physical_tetrahedra=int(a["physical_tetrahedra"]),
            curved_tetrahedra=int(a["curved_tetrahedra"]),
            time_integrator=str(a["time_integrator"]),
            lts_levels=int(a.get("lts_levels", 1)),
            stride_counts=counts,
            integration_dt_s=float(a.get("integration_dt", a["dt"])),
            output_dt_s=float(h.attrs["dt"]),
            recorded_steps=int(h.attrs["Iterations"]),
            solve_seconds=float(a["time_loop_seconds"]),
            ports=ports,
        )
        if "mesh_refinement" in dg:
            refinement = dg["mesh_refinement"]
            first = refinement["pass_1"].attrs
            summary["refinement"] = dict(
                base_tetrahedra=int(refinement.attrs["base_tetrahedra"]),
                pilot_tetrahedra=int(first["pilot_tetrahedra"]),
                accepted=bool(first["accepted"]),
                reason=str(first["reason"]),
                elapsed_seconds=float(refinement.attrs["elapsed_seconds"]),
            )
    return summary


def write_summary(output, summary):
    (Path(output) / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
