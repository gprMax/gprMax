"""Circuit reference impedances for coaxial antenna comparisons."""

import h5py
import numpy as np
from scipy.constants import physical_constants


def vacuum_coax_impedance(pin_radius, bore_radius):
    """Line impedance of the fundamental TEM mode in a circular vacuum coax."""
    eta0 = physical_constants["characteristic impedance of vacuum"][0]
    return eta0 * np.log(bore_radius / pin_radius) / (2 * np.pi)


def dg_impedance(port):
    """Voltage-to-current impedance of the fundamental two-conductor mode."""
    z = port["line_impedance"][0]
    if not np.all(np.isfinite(z)) or np.any(z.real <= 0) or not np.allclose(z.imag, 0, atol=1e-7):
        raise ValueError("Expected a real positive line impedance for the vacuum coax")
    return z.real


def renormalize(s, z, zref):
    """Convert reflection between real reference impedances, including at an open circuit."""
    return ((z - zref) + (z + zref) * s) / ((z + zref) + (z - zref) * s)


def yee_impedance(path, frequencies, centre):
    """TEM voltage from radial Yee edges, power from the port's own staggered overlap."""
    with h5py.File(path) as data:
        g = data["ports/1"]
        ex, ey, hx, hy = [g[f"fields/{key}/values"][:, 0] for key in ("Ex", "Ey", "Hx", "Hy")]

        def midpoint_u(field):
            return (field[:, 1:] + field[:, :-1]) / 2

        def midpoint_v(field):
            return (field[:, :, 1:] + field[:, :, :-1]) / 2

        dx = np.diff(g["fields/Ex/u"][:]).mean()
        dy = np.diff(g["fields/Ey/v"][:]).mean()
        flux = midpoint_v(ex) * midpoint_v(hy).conj() - midpoint_u(ey) * midpoint_u(hx).conj()
        power = 0.5 * flux.sum(axis=(1, 2)).real * dx * dy

        vx = ex[:, :, np.argmin(abs(g["fields/Ex/v"][:] - centre))]
        vy = ey[:, np.argmin(abs(g["fields/Ey/u"][:] - centre)), :]
        voltages = []
        for values, coords, spacing in ((vx, g["fields/Ex/u"][:], dx), (vy, g["fields/Ey/v"][:], dy)):
            for sign in (-1, 1):
                voltages.append(sign * spacing * values[:, sign * (coords - centre) > 0].sum(axis=1))
        z = abs(np.array(voltages)) ** 2 / (2 * power)
        np.testing.assert_allclose(z, np.broadcast_to(z.mean(axis=0), z.shape), rtol=1e-5)
        return np.interp(frequencies, g["frequencies"][:], z.mean(axis=0))
