"""Matched ports on an internal dielectric contact and the end of a parallel-plate guide."""

import argparse
from math import inf, sqrt
from pathlib import Path

import h5py

import gprMax as g


def build_scene(domain, rear=0.003):
    """Launch into er=4 and measure the reflection from a real step 24 mm downstream."""
    # The input mode sees dielectric, even when the region behind it is air.
    # Keeping the step *inside* the device preserves its physical reflection.
    length, width, frequency = 0.048, 0.024, 1.5e9
    end = rear + length
    scene = g.Scene()
    scene.add(domain(p1=(end, width, inf)))
    scene.add(g.DomainMode("TE"))
    scene.add(g.Discretisation((0.003,) * 3))
    scene.add(g.PMLThickness(thickness=0))
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(time=2.6e-9))
    scene.add(g.Material(id="dielectric", er=4, mr=1, se=0, sm=0))
    scene.add(g.Box(p1=(rear, 0, 0), p2=(rear + length / 2, width, inf), material_id="dielectric"))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=frequency, id="pulse"))
    scene.add(g.EigenmodeBand(id="band", fmin=frequency, fmax=frequency, points=1))
    for number, x, direction in ((1, rear, "+"), (2, end, "-")):
        scene.add(
            g.EigenmodePort(
                port=number,
                p1=(x, 0, inf),
                p2=(x, width, inf),
                direction=direction,
                modes=1,
                anchors="auto",
                matched=True,
            )
        )
    scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="pulse"))
    return scene


def solve(domain, rear, stem):
    g.run(
        scenes=[build_scene(domain, rear)],
        outputfile=stem,
        **({"cpu_precision": "double"} if domain is g.Domain else {}),
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(stem.with_suffix(".h5")) as result:
        ports = [result[f"eigenmode_ports/port{n}"] for n in (1, 2)]
        if not all(port["power_wave_valid_S"][0, 0] for port in ports):
            raise ValueError("Expected propagating TEM modes at both ports")
        return tuple(complex(port["S"][0, 0]) for port in ports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("matched_contact"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Solver       Air behind port (mm)    |S11|       |S21|       Power sum")
    for domain in (g.Domain, g.DGTDDomain):
        for rear in (0.003, 0.0):
            path = args.output / f"{domain.__name__}_{int(rear * 1000)}mm"
            s11, s21 = solve(domain, rear, path)
            power = abs(s11) ** 2 + abs(s21) ** 2
            print(
                f"{domain.__name__:<13}{rear * 1000:>14.0f}       {abs(s11):.7f}   {abs(s21):.7f}   {power:.7f}"
            )

    # TEM impedance doubles at the dielectric-to-air step. A lossless
    # junction with power-normalized modes transmits 8/9 of the power.
    print(f"Analytic                          {1 / 3:.7f}   {sqrt(8 / 9):.7f}   1.0000000")


if __name__ == "__main__":
    main()
