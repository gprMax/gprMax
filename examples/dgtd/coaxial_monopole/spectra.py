"""Read the coaxial eigenmode port and monopole radiation cut."""

import h5py
import numpy as np
from examples.dgtd._shared.coax_impedance import dg_impedance, yee_impedance

BAND = np.linspace(3e9, 6e9, 7)


def load(path, yee_modes=None):
    with h5py.File(path) as h:
        scope = h if "eigenmode_ports" in h else h["dgtd"]
        meta = dict(
            output_dt_s=float(h.attrs["dt"]),
            recorded_steps=int(h.attrs["Iterations"]),
        )
        if yee_modes is None:
            dg = h["dgtd"].attrs
            meta.update(
                order=int(dg["order"]),
                mesh_hash=str(dg["mesh_sha256"]),
                tetrahedra=int(dg["tetrahedra"]),
                gmsh_version=str(dg["gmsh_version"]),
                backend=str(dg["backend"]),
                time_integrator=str(dg["time_integrator"]),
            )
        else:
            meta.update(cells=h.attrs["nx_ny_nz"].tolist(), spacing_m=h.attrs["dx_dy_dz"].tolist())
        spectra = []
        for g in scope["eigenmode_ports"].values():
            if yee_modes is None and g.attrs["Mode"] != "vector_FEM":
                raise ValueError(f"Expected a DGTD eigenmode port in {path}")
            index = np.searchsorted(g["frequency"][:], BAND)
            np.testing.assert_allclose(g["frequency"][:][index], BAND)
            if not (g["power_wave_valid_S"][0, index].all() and g["coefficient_valid_S"][0, index].all()):
                raise ValueError(f"Invalid powered frequency in {path}")
            s = g["S"][0, index]
            if not np.isfinite(s).all():
                raise ValueError(f"Nonfinite scattering coefficients in {path}")
            spectra.append(s)
        port = scope["eigenmode_ports/port1"]
        z = dg_impedance(port)[index] if yee_modes is None else yee_impedance(yee_modes, BAND, 0.030)
        meta["line_impedance_ohm"] = z.tolist()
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
