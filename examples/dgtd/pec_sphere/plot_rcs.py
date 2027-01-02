"""Plot one PEC sphere run against the Mie solution at the pulse centre frequency."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np

from examples.dgtd.pec_sphere.sampling import ANGLE, FREQ, RADIUS, read_rcs
from examples.rcs.mie_pec import pec_sphere_bistatic_rcs


def plot_rcs(filename):
    """Read the two principal cuts for the default +x incidence and z polarisation."""
    index = list(FREQ).index(3.5e9)
    with h5py.File(filename) as h:
        band = h["ntff/box/frequency/band"]
        for group in (band, band["far_field/cuts"], band["far_field/cuts/fields"]):
            for key in ("rcs_valid", "incident_power_valid"):
                if key in group and not np.all(group[key][index]):
                    raise ValueError("The incident wave is too weak at 3.5 GHz for a valid cut")
        cuts = read_rcs(h, index=index)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained", sharey=True)
    columns = [ANGLE]
    for ax, data, plane, polarisation in zip(
        axes, cuts, ("H", "E"), ("perpendicular", "parallel"), strict=True
    ):
        reference = pec_sphere_bistatic_rcs(
            FREQ[index], RADIUS, np.deg2rad(ANGLE), polarisation=polarisation
        )
        columns.extend((data, reference))
        error = np.linalg.norm(data - reference) / np.linalg.norm(reference)
        print(f"{plane}-plane relative L2 error at 3.5 GHz = {error:.3%}")
        ax.plot(ANGLE, reference * 1e6, color="#175878", label="Mie solution")
        ax.plot(ANGLE, data * 1e6, "o", ms=4, mfc="none", color="#c15721", label="Simulation")
        ax.set(title=f"{plane}-plane at 3.5 GHz", xlabel="Scattering angle (degrees)")
        ax.set_xticks(np.arange(0, 181, 30))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Radar cross section (mm²)")
    axes[1].legend()
    np.savetxt(
        filename.with_name("rcs.csv"), np.column_stack(columns), delimiter=",",
        header="angle_deg,H_m2,Mie_H_m2,E_m2,Mie_E_m2", comments="",
    )
    figure = filename.with_name("rcs.png")
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    print(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", type=Path, help="Default PEC sphere HDF5 output")
    plot_rcs(parser.parse_args().filename)
