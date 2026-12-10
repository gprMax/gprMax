"""Read the calibrated numerical TEM port and monopole radiation cut."""

import csv

import h5py
import numpy as np

BAND = np.linspace(3e9, 6e9, 7)


def load(path):
    with h5py.File(path) as h:
        scope = h if "eigenmode_ports" in h else h["dgtd"]
        dg = h["dgtd"]
        meta = dict(
            order=int(dg.attrs["order"]),
            mesh_hash=str(dg.attrs["mesh_sha256"]),
            tetrahedra=int(dg.attrs["tetrahedra"]),
            gmsh_version=str(dg.attrs["gmsh_version"]),
            backend=str(dg.attrs["backend"]),
            time_integrator=str(dg.attrs["time_integrator"]),
            dg_dt_s=float(dg.attrs["dt"]),
            output_dt_s=float(h.attrs["dt"]),
            recorded_steps=int(h.attrs["Iterations"]),
        )
        assert meta["order"] == 2
        spectra = []
        for g in scope["eigenmode_ports"].values():
            if g.attrs["Mode"] != "numerical_TEM":
                raise ValueError(f"Expected a numerical TEM port in {path}")
            index = np.searchsorted(g["frequency"][:], BAND)
            np.testing.assert_allclose(g["frequency"][:][index], BAND)
            if not g["power_wave_valid_S"][0, index].all():
                raise ValueError(f"Invalid powered frequency in {path}")
            s = g["S"][0, index]
            assert np.isfinite(s).all()
            spectra.append(s)
        port = scope["eigenmode_ports/port1"]
        z = port.attrs["TerminationImpedance"]
        meta["next_cutoff_hz"] = float(port.attrs["NextCutoffFrequency"])
        cuts = None
        if "ntff" in scope:
            transform = scope["ntff/box/frequency/ff"]
            np.testing.assert_allclose(transform["frequencies"][:], BAND[[0, 3, 6]])
            ff = transform["far_field/cut"]
            np.testing.assert_allclose(ff["theta"][:], np.arange(0, 181, 5))
            np.testing.assert_allclose(ff["phi"][:], np.zeros(37))
            cuts = np.hypot(abs(ff["fields/Etheta"][:]), abs(ff["fields/Ephi"][:]))
            if not np.isfinite(cuts).all() or np.any(cuts.max(axis=1) <= 0):
                raise ValueError(f"Empty or nonfinite far-field cut in {path}")
            cuts /= cuts.max(axis=1, keepdims=True)
        return spectra, z, meta, cuts


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1e-12))


def write(path, cols, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
