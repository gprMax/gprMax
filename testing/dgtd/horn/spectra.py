"""Validate horn port powers and collect principal-plane directivity from a gprMax run."""

import h5py
import numpy as np
from scipy.constants import physical_constants

from gprMax.ntff.antenna import directivity_from_intensity

FREQUENCIES = np.arange(8, 13) * 1e9
VACUUM_IMPEDANCE = physical_constants["characteristic impedance of vacuum"][0]


def gprmax_results(path):
    with h5py.File(path) as f:
        root = f if "eigenmode_ports" in f else f["dgtd"]
        port = root["eigenmode_ports/port1"]
        band_path = "ntff/surface/frequency/band"
        exterior = root.name == "/dgtd" and band_path in f
        band = (f if exterior else root)[band_path]
        pat = band["far_field/pattern"]
        mask = port["power_wave_valid_S"][:].ravel() & port["coefficient_valid_S"][:].ravel()
        s = port["S"][:].ravel()
        if (
            not mask.all()
            or not np.asarray(port["power_wave_valid"]).all()
            or not np.isfinite(s).all()
        ):
            raise ValueError(f"{path} contains invalid modal reflection data")
        if np.any(abs(s) > 1.05):
            raise ValueError(
                f"Check reflection and late-time stability of the passive horn in {path}"
            )
        np.testing.assert_allclose(band["frequencies"][:], FREQUENCIES, rtol=1e-12)
        d = pat["fields/directivity_dbi"][:]
        if d.shape != (5, len(pat["theta"])) or not np.isfinite(d).all():
            raise ValueError(f"{path} contains incomplete far fields")
        # The time-domain transforms carry a time factor in E/H. Spectral
        # powers consequently have units W s², which cancel in each ratio.
        radiated = pat["radiated_power"][:]
        if exterior:
            from gprMax import NTFFAntennaPorts
            from gprMax.dgtd.native_ntff import _port_power

            association = NTFFAntennaPorts(transform_id="band", port_ids=("port1",))
            incident, accepted, valid = _port_power(root, association, FREQUENCIES)
        else:
            powers = pat["port_power"] if "port_power" in pat else pat["antenna_power"]
            accepted = powers["accepted_power"][:]
            incident = powers["incident_power"][:]
            valid = powers["gain_valid"][:] & powers["realized_gain_valid"][:]
        if not (
            valid.all()
            and np.isfinite([radiated, accepted, incident]).all()
            and np.min([radiated, accepted, incident]) > 0
        ):
            raise ValueError(f"{path} contains invalid radiated, incident or accepted powers")
        intensity = (abs(pat["fields/Etheta"][:]) ** 2 + abs(pat["fields/Ephi"][:]) ** 2) / (
            2 * VACUUM_IMPEDANCE
        )
        np.testing.assert_allclose(d, directivity_from_intensity(intensity, radiated)[1], atol=2e-6)
        if not exterior:
            np.testing.assert_allclose(
                pat["fields/realized_gain_dbi"][:],
                directivity_from_intensity(intensity, incident)[1],
                atol=2e-6,
            )
            np.testing.assert_allclose(pat["fields/radiation_efficiency"][:], radiated / accepted)
        return dict(
            direction=d,
            theta=pat["theta"][:],
            phi=pat["phi"][:],
            port_f=port["frequency"][:],
            s=s,
            power_fraction=radiated / accepted,
        )


def cut(run, i, angle):
    t, p = run["theta"], run["phi"]
    # Both meridians contain theta=0. Keep one boresight sample so that the
    # beam RMS gives it the same weight as every other angular sample.
    l, r = np.isclose(p, angle + 180) & ~np.isclose(t, 0), np.isclose(p, angle)
    tl, tr = t[l], t[r]
    il, ir = np.argsort(-tl), np.argsort(tr)
    return np.r_[-tl[il], tr[ir]], np.r_[run["direction"][i, l][il], run["direction"][i, r][ir]]
