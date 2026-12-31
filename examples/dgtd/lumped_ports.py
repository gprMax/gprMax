"""Compare DGTD feeds between two PEC contacts in a small closed cavity.

Run one geometry and one circuit per invocation. The short time window
illustrates placement and terminal signals. See the dipole example for antenna impedance.
"""

import argparse
from math import pi, sqrt
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c

import gprMax as g

GEOMETRIES = ("point", "line", "sheet", "cylinder", "box")
CIRCUITS = ("voltage", "tl", "network")


def placement(region, shape):
    p1 = (0.006, 0.006, 0.004)
    p2 = (0.006, 0.006, 0.008)
    a = 0.0004
    if shape == "point":
        return dict(p1=(0.006,) * 3, polarisation="z")
    if shape == "line":
        return dict(p1=p1, p2=p2, radius=a)
    if shape == "sheet":
        region.add(
            g.DGTDSheetGap(
                p1=(0.005, 0.006, p1[2]), p2=(0.007, 0.006, p2[2]), tag="feed_gap"
            )
        )
    elif shape == "cylinder":
        region.add(
            g.Cylinder(p1=p1, p2=p2, r=a, material_id="free_space", tag="feed_gap")
        )
    elif shape == "box":
        half = sqrt(pi) * a / 2
        region.add(
            g.Box(
                p1=(0.006 - half, 0.006 - half, p1[2]),
                p2=(0.006 + half, 0.006 + half, p2[2]),
                material_id="free_space",
                tag="feed_gap",
            )
        )
    else:
        raise ValueError(shape)
    return dict(gap="feed_gap", polarisation="z")


def excite(region, feed, circuit):
    amp = 0.5 if circuit == "tl" else 1.0
    region.add(g.Waveform(id="drive", wave_type="sine", freq=2e9, amp=amp))
    if circuit == "voltage":
        region.add(
            g.VoltageSource(**feed, resistance=50, waveform_id="drive", id="port")
        )
    elif circuit == "tl":
        region.add(g.TransmissionLine(**feed, resistance=50, waveform_id="drive"))
    elif circuit == "network":
        region.add(g.RationalNetwork(id="R", conductance=1 / 50))
        region.add(g.NetworkTerminal(**feed, network_id="R", id="port"))
        region.add(g.NetworkExcitation(terminal_id="port", waveform_id="drive"))
        region.add(g.NetworkPort(terminal_id="port", reference_impedance=50))
    else:
        raise ValueError(circuit)


def build(shape, circuit):
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    scene.add(g.TimeWindow(time=12e-12))
    region = g.DGTDDomain((0.012,) * 3)
    region.add(g.DGTDMesh(max_frequency=c / 0.040, geometry_order=1, max_size=0.003))
    for lo, hi in [(0.002, 0.004), (0.008, 0.010)]:
        region.add(
            g.Box(p1=(0.004, 0.004, lo), p2=(0.008, 0.008, hi), material_id="pec")
        )
    excite(region, placement(region, shape), circuit)
    scene.add(region)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=GEOMETRIES)
    parser.add_argument("circuit", choices=CIRCUITS)
    args = parser.parse_args()
    out = Path(f"{args.geometry}_{args.circuit}")
    g.run(
        scenes=[build(args.geometry, args.circuit)],
        outputfile=out,
        hide_progress_bars=True,
    )
    with h5py.File(out.with_suffix(".h5")) as f:
        port = f["tls/tl1" if args.circuit == "tl" else "ports/port"]
        v = port["Vtotal"][:]
        i = -port["Inetwork"][:] if args.circuit == "network" else port["Itotal"][:]
        source = (2 if args.circuit == "tl" else 1) * port["Vgenerator"][:]
        np.testing.assert_allclose(v + 50 * i, source, atol=1e-12)
        print("Gap length (mm)", 1e3 * port.attrs["GapLength"])
        print("Peak terminal voltage (V)", max(abs(v)))
        print("Peak current into the field (A)", max(abs(i)))


if __name__ == "__main__":
    main()
