"""Uncoupled CST FarfieldArray patterns from a solved element."""

import csv

import h5py
import numpy as np
from scipy.constants import c

from .archive import evaluate
from .project import _args


def array_factor(project, frequency, theta, phi):
    """Return the complex voltage factor in the exp(+jwt) convention."""
    settings = project.array

    def numbers(args):
        return tuple(evaluate(v, project.parameters) for v in args)

    theta, phi = np.deg2rad(theta), np.deg2rad(phi)
    directions = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    k = 2 * np.pi * frequency * project.length_scale / c
    kind = _args(settings.get("arraytype", "rectangular"))[0].lower()
    factor = np.ones_like(theta, dtype=complex)
    if kind == "rectangular" or (kind == "edit" and "setlist" in settings):
        for axis, direction in zip("xyz", directions):
            count, spacing, phase = numbers(_args(settings.get(axis + "set", "1,0,0")))
            if not count.is_integer() or count < 1:
                raise ValueError("A rectangular array requires positive integer counts")
            # Stable finite geometric sum, including exact broadside.
            angle = k * spacing * direction + np.deg2rad(phase)
            cycles = (angle / (2 * np.pi) + 0.5) % 1 - 0.5
            factor *= (
                count
                * np.sinc(count * cycles)
                / np.sinc(cycles)
                * np.exp(1j * np.pi * (count - 1) * cycles)
            )
    elif kind == "edit" and settings.get("elements"):
        factor.fill(0)
    else:
        raise ValueError("Expected a rectangular or explicit CST antenna list")
    if kind == "edit":
        for row in settings.get("elements", []):
            x, y, z, amp, phase = numbers(row)
            factor += amp * np.exp(1j * (k * np.dot((x, y, z), directions) + np.deg2rad(phase)))
    return factor


def write_array_pattern(project, folder):
    """Preserve the element in the native viewer, also save the synthesized DFT."""
    if _args(project.array.get("usearray", "false"))[0].lower() not in ("true", "1"):
        return
    if project.plane_wave or not project.frequencies("farfield"):
        raise ValueError("FarfieldArray requires an antenna farfield monitor")
    with (
        h5py.File(folder / "simulation.h5") as f,
        (folder / "array_pattern.csv").open("w", newline="") as fp,
    ):
        radiation = f["ntff/box/frequency/radiation"]
        pattern = radiation["far_field/pattern"]
        theta, phi = pattern["theta"][:], pattern["phi"][:]
        writer = csv.writer(fp)
        writer.writerow(
            (
                "frequency_hz",
                "theta_deg",
                "phi_deg",
                "Etheta_real",
                "Etheta_imag",
                "Ephi_real",
                "Ephi_imag",
            )
        )
        for i, hz in enumerate(radiation["frequencies"]):
            factor = array_factor(project, hz, theta, phi)
            et = factor * pattern["fields/Etheta"][i]
            ep = factor * pattern["fields/Ephi"][i]
            writer.writerows(
                zip(
                    np.repeat(hz, len(theta)),
                    theta,
                    phi,
                    et.real,
                    et.imag,
                    ep.real,
                    ep.imag,
                )
            )
