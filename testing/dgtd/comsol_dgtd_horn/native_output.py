"""Convert COMSOL-native far-field components to intensity, power and directivity."""

import argparse
from pathlib import Path

import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import simpson


def convert(src, dest):
    data = np.loadtxt(src / "native_field_table.csv", comments="%", delimiter=",")
    frequencies = np.unique(data[:, 0])
    ntheta, nphi = 37, 72
    assert len(data) == len(frequencies) * ntheta * nphi and np.isfinite(data).all()
    eta = physical_constants["characteristic impedance of vacuum"][0]
    intensity = np.sum(data[:, 3:] ** 2, axis=1).reshape((-1, ntheta, nphi)) / (2 * eta)
    angles = np.deg2rad(np.arange(ntheta) * 5)

    # Solid-angle integral over sin(theta)dtheta dphi. Periodicity makes the
    # azimuth trapezoidal rule the uniform mean multiplied by 2*pi.
    def integrate(values, step):
        keep = slice(None, None, step)
        return 2 * np.pi * simpson(values[:, keep, keep].mean(axis=2) * np.sin(angles[keep]), x=angles[keep], axis=1)

    power = integrate(intensity, 1)
    coarse = integrate(intensity, 2)
    directivity = 4 * np.pi * intensity / power[:, None, None]
    ref = np.loadtxt(src / "s11.csv", delimiter=",", skiprows=1, ndmin=2)
    np.testing.assert_allclose(ref[:, 0], frequencies)
    accepted = 1 - np.sum(ref[:, 1:] ** 2, axis=1)
    summary = np.column_stack(
        (
            frequencies,
            power,
            coarse,
            accepted,
            np.sqrt(2 * eta * intensity[:, 0, 0]),
            10 * np.log10(directivity[:, 0, 0]),
            10 * np.log10(4 * np.pi * intensity[:, 0, 0]),
        )
    )
    dest.mkdir(parents=True, exist_ok=True)
    summary_header = (
        "frequency_hz,native_radiated_W,native_radiated_decimated_W,port_accepted_W,"
        "boresight_Efar_V,boresight_directivity_dbi,boresight_realized_gain_dbi"
    )
    np.savetxt(dest / "native_summary.csv", summary, fmt="%.16g", delimiter=",", comments="", header=summary_header)
    out = np.column_stack((data, intensity.ravel(), 10 * np.log10(directivity.ravel())))
    np.savetxt(
        dest / "native_farfield.csv.gz",
        out,
        fmt="%.16g",
        delimiter=",",
        comments="",
        header="frequency_hz,theta_deg,phi_deg,Efarx_re,Efarx_im,Efary_re,Efary_im,"
        "Efarz_re,Efarz_im,intensity_W_per_sr,directivity_dbi",
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dest)
