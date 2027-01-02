"""CST frequency-domain comparison of the microstrip-fed SIW slot antenna."""

import argparse
import csv
import math
from pathlib import Path

SCALE = 0.82
CUTS_GHZ = (9, 10, 10.18, 11)
# Direct solves on a 20 MHz grid around the dip and near the lower band edge.
SAMPLES_MHZ = sorted({
    *range(8000, 12001, 200),
    *range(8020, 8181, 20),
    *range(9500, 10601, 20),
    9950, 10110, 10130, 10170, 10190, 10350,
})
# Adapt near the reflection dip and check the sensitive 9 GHz cuts.
ADAPT_MHZ = (10120, 9000)
DELTA_S = 0.0015


def mm(x):
    """Scale the drawing coordinates to the comparison model in millimetres."""
    return f"{x * SCALE:.12g}"


def brick(name, material, x, y, z):
    return f"""With Brick
 .Reset
 .Name "{name}"
 .Component "SIW"
 .Material "{material}"
 .Xrange "{mm(x[0])}", "{mm(x[1])}"
 .Yrange "{mm(y[0])}", "{mm(y[1])}"
 .Zrange "{mm(z[0])}", "{mm(z[1])}"
 .Create
End With"""


def history(modes=6):
    """Build an editable CST project using the same drawing as the DGTD comparison."""
    taper_start = -18
    feed = taper_start - 5
    yield (
        "Frequency domain model",
        """ChangeSolverType "HF Frequency Domain"
With Units
 .Geometry "mm"
 .Frequency "GHz"
 .Time "ns"
End With
Solver.FrequencyRange "8", "12"
With Background
 .ResetBackground
 .Type "Normal"
 .Epsilon "1"
 .Mue "1"
 .XminSpace "12"
 .XmaxSpace "12"
 .YminSpace "12"
 .YmaxSpace "12"
 .ZminSpace "12"
 .ZmaxSpace "12"
End With
With Boundary
 .Xmin "open"
 .Xmax "open"
 .Ymin "open"
 .Ymax "open"
 .Zmin "open"
 .Zmax "open"
 .Xsymmetry "none"
 .Ysymmetry "none"
 .Zsymmetry "none"
End With""",
    )
    conductivity = 2 * math.pi * 1e10 * 8.8541878128e-12 * 4.3 * 0.02
    yield (
        "Lossy board material",
        f"""With Material
 .Reset
 .Name "FR4"
 .Type "Normal"
 .Epsilon "4.3"
 .Mue "1"
 .Kappa "{conductivity:.12g}"
 .Colour "0.24", "0.60", "0.43"
 .Transparency "0.55"
 .Create
End With
Component.New "SIW"
""",
    )
    yield "FR4 substrate", brick("board", "FR4", (feed, 12.5), (-6.5, 6.5), (0, 1.6))
    yield "Ground plane", brick("ground", "PEC", (feed, 12.5), (-6.5, 6.5), (0, 0))
    points = [
        (feed, -1.5),
        (taper_start, -1.5),
        (-6, -2.8),
        (-6, -6.5),
        (12.5, -6.5),
        (12.5, 6.5),
        (-6, 6.5),
        (-6, 2.8),
        (taper_start, 1.5),
        (feed, 1.5),
        (feed, -1.5),
    ]
    profile = "\n".join(
        f' .{"LineTo" if i else "Point"} "{mm(x)}", "{mm(y)}"'
        for i, (x, y) in enumerate(points)
    )
    yield (
        "Microstrip taper and lid",
        f"""With Extrude
 .Reset
 .Name "lid"
 .Component "SIW"
 .Material "PEC"
 .Mode "Pointlist"
 .Height "0"
 .Origin "0", "0", "{mm(1.6)}"
 .Uvector "1", "0", "0"
 .Vvector "0", "1", "0"
{profile}
 .Create
End With""",
    )
    yield (
        "Offset slot",
        brick("slot", "PEC", (1, 10), (1.3, 2.3), (1.6, 1.6))
        + '\nSolid.Subtract "SIW:lid", "SIW:slot"',
    )
    centres = [(x, y) for x in range(-5, 12, 2) for y in (-5, 5)]
    centres.extend((11, y) for y in range(-3, 4, 2))
    yield (
        "Side fences and end short",
        "\n".join(
            f"""With Cylinder
 .Reset
 .Name "via_{i:02d}"
 .Component "SIW"
 .Material "PEC"
 .OuterRadius "{mm(0.6)}"
 .InnerRadius "0"
 .Axis "z"
 .Zrange "0", "{mm(1.6)}"
 .Xcenter "{mm(x)}"
 .Ycenter "{mm(y)}"
 .Segments "0"
 .Create
End With"""
            for i, (x, y) in enumerate(centres)
        ),
    )
    yield "PEC port backing", brick("back", "PEC", (feed - 0.5, feed), (-6, 6), (0, 6))
    yield (
        "Fundamental microstrip mode",
        f"""With Port
 .Reset
 .PortNumber "1"
 .NumberOfModes "{modes}"
 .ReferencePlaneDistance "0"
 .Coordinates "Free"
 .Orientation "xmin"
 .PortOnBound "False"
 .Xrange "{mm(feed)}", "{mm(feed)}"
 .Yrange "{mm(-6)}", "{mm(6)}"
 .Zrange "0", "{mm(6)}"
 .Create
End With""",
    )
    for f in CUTS_GHZ:
        yield (
            f"Far field at {f} GHz",
            f"""With Monitor
 .Reset
 .Name "farfield (f={f})"
 .Domain "Frequency"
 .FieldType "Farfield"
 .Frequency "{f}"
 .Create
End With""",
        )
    ordered = [*ADAPT_MHZ, *(mhz for mhz in SAMPLES_MHZ if mhz not in ADAPT_MHZ)]
    intervals = "\n".join(
        f' .AddSampleInterval "{mhz / 1000:g}", "{mhz / 1000:g}", "1", "Single", "{mhz in ADAPT_MHZ}"'
        for mhz in ordered
    )
    # Retain higher modes at the boundary while exciting only the first mode.
    stimulation = ' .Stimulation "1", "1"\n' if modes > 1 else ""
    yield (
        "Adaptive tetrahedral sweep",
        f"""With FDSolver
 .SetMethod "Tetrahedral", "Discrete samples only"
{stimulation} .OrderTet "Second"
 .SetOpenBCTypeTet "PML"
 .AccuracyTet "1e-6"
 .AutoNormImpedance "False"
 .MaxCPUs "12"
 .MeshAdaptionTet "True"
 .ResetSampleIntervals "all"
{intervals}
End With
With MeshAdaption3D
 .SetType "HighFrequencyTet"
 .EnablePortPropagationConstantAdaptation "True"
 .PropagationConstantAccuracy "0.0005"
 .NumberOfPropConstChecks "2"
 .MinPasses "4"
 .MaxPasses "14"
 .SubsequentChecksOnlyOnce "False"
 .MaxDeltaS "{DELTA_S}"
 .NumberOfDeltaSChecks "2"
 .ClearStopCriteria
 .AddStopCriterion "All S-Parameters", "{DELTA_S}", "2", "True"
End With""",
    )


def vba_path(path):
    text = str(path)
    if "\r" in text or "\n" in text:
        raise ValueError("CST paths must fit on one line")
    return text.replace('"', '""')


def geometry(project, path):
    """Record material assignments and body sizes in mm² and mm³ for inspection."""
    project.schematic.execute_vba_code(f"""Sub Main
Dim i As Long
Dim key As String
Open "{vba_path(path)}" For Output As #1
For i = 0 To Solid.GetNumberOfShapes - 1
 key = Solid.GetNameOfShapeFromIndex(i)
 Print #1, key; vbTab; Solid.GetMaterialNameForShape(key); vbTab; Solid.GetVolume(key); vbTab; Solid.GetArea(key)
Next i
Close #1
End Sub""")


def farfields(project, folder, excitation):
    """Request signed xz/yz cuts and a sphere to check the directivity scaling."""
    for ghz in CUTS_GHZ:
        print("Evaluating directivity at", ghz, "GHz", flush=True)
        name = f"farfield (f={ghz}) [{excitation}]"
        path = folder / f"directivity_{ghz}.tsv"
        project.schematic.execute_vba_code(f"""Sub Main
Dim ff As String
Dim i As Long, j As Long, n As Long
Dim theta As Double, phi As Double
Dim values As Variant
ff = "{name}"
SelectTreeItem("Farfields\\{name}")
With FarfieldPlot
 .Reset
 .SetPlotMode "directivity"
 .SetScaleLinear True
 n = 0
 For j = 0 To 90 Step 90
  For i = -180 To 180 Step 3
   phi = j
   If i < 0 Then phi = phi + 180
   theta = Abs(i)
   .AddListEvaluationPoint theta, phi, 0, "spherical", "frequency", {ghz}
   n = n + 1
  Next i
 Next j
 For i = 0 To 35
  theta = 2.5 + 5 * i
  For j = 0 To 355 Step 5
   .AddListEvaluationPoint theta, j, 0, "spherical", "frequency", {ghz}
   n = n + 1
  Next j
 Next i
 .CalculateList ff
 values = .GetList("Spherical abs")
 Open "{vba_path(path)}" For Output As #1
 For i = 0 To n - 1
  Print #1, values(i)
 Next i
 Close #1
End With
End Sub""")


def solve(folder, modes):
    from cst.interface import DesignEnvironment

    env = DesignEnvironment.new(gui_linux=False)
    try:
        env.set_quiet_mode(True)
        p = env.new_mws()
        try:
            p.save(str(folder / "siw.cst"))
            for label, commands in history(modes):
                print("Building", label, flush=True)
                p.model3d.add_to_history(label, commands)
            p.save()
            geometry(p, folder / "bodies.tsv")
            print("SOLVING", flush=True)
            ok = p.model3d.run_solver()
            print("Solver returned", ok, flush=True)
            p.save()
            if not ok:
                raise RuntimeError("CST failed. Check the solver log.")
            farfields(p, folder, "1" if modes == 1 else "1(1)")
        finally:
            print(
                [
                    m["text"]
                    for m in p.get_messages() or []
                    if m["type"] in ("WARNING", "ERROR")
                ],
                flush=True,
            )
            p.close()
    finally:
        env.close()


def export_sweep(folder):
    """Export complex port-mode amplitudes and identify direct solver samples."""
    from cst.results import ProjectFile

    project = ProjectFile(str(folder / "siw.cst"))
    results = project.get_3d()

    def read(item):
        data = results.get_result_item("1D Results\\" + item)
        return data.get_xdata(), data.get_ydata()

    # CST includes mode indices in result names only for multimode ports.
    items = set(results.get_tree_items())
    single = r"1D Results\S-Parameters\S1,1" in items
    excitation = "1" if single else "1(1)"
    reflection = rf"S-Parameters\S{excitation},{excitation}"
    freq, s11 = read(reflection)
    grid, ref = read(r"Reference Impedance\ZRef 1(1)")
    solved, line_z = read(r"Port Information\Line Impedance\1(1)")
    if (
        len(grid) != len(freq)
        or any(abs(x - y) > 1e-10 for x, y in zip(grid, freq))
        or any(freq[i] <= freq[i - 1] for i in range(1, len(freq)))
        or len(s11) != len(freq)
    ):
        raise ValueError("CST output frequencies do not agree")
    direct = {round(f * 1e9) for f in solved}
    if (
        len(ref) != len(freq)
        or len(line_z) != len(solved)
        or not {mhz * 1_000_000 for mhz in SAMPLES_MHZ}.issubset(direct)
        or direct != {round(f * 1e9) for f in freq}
    ):
        raise ValueError("Missing direct CST solution at a comparison frequency")
    with (folder / "reflection.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "frequency_hz",
                "S11_real",
                "S11_imag",
                "Zref_real_ohm",
                "Zref_imag_ohm",
                "solved",
            ]
        )
        for ghz, s, z in zip(freq, s11, ref):
            hz = round(ghz * 1e9)
            w.writerow([hz, s.real, s.imag, z.real, z.imag, int(hz in direct)])
    with (folder / "port.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["frequency_hz", "Zline_real_ohm", "Zline_imag_ohm"])
        for ghz, z in zip(solved, line_z):
            w.writerow([round(ghz * 1e9), z.real, z.imag])

    # A lossy evanescent mode can have nonzero phase and attenuation constants.
    # Save both so that the decay can be compared with the length of the feed.
    with (folder / "modes.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["mode", "frequency_hz", "alpha_per_m", "beta_rad_per_m"])
        number = 1
        while rf"1D Results\Port Information\Gamma\1({number})" in items:
            f_mode, gamma = read(rf"Port Information\Gamma\1({number})")
            if f_mode != solved or len(gamma) != len(solved):
                raise ValueError("Inconsistent port propagation frequencies")
            for ghz, value in zip(f_mode, gamma):
                w.writerow([number, round(ghz * 1e9), value.real, value.imag])
            number += 1
        if number == 1:
            raise ValueError("Missing CST propagation constants")

    with (folder / "mesh.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["pass", "tetrahedra", "frequency_hz", "S11_real", "S11_imag", "delta_S"]
        )
        for mhz in ADAPT_MHZ:
            ghz = mhz / 1000
            base = rf"Adaptive Meshing\f={ghz:g}"
            passes, cells = read(base + r"\Meshcells")
            _, s = read(base + "\\" + reflection)
            _, delta = read(base + r"\S-Parameters\Delta\All S-Parameters")
            if (
                len(passes) != len(cells)
                or len(passes) != len(s)
                or len(delta) + 1 != len(s)
            ):
                raise ValueError(f"Incomplete mesh history at {ghz:g} GHz")
            for i, x in enumerate(s):
                w.writerow(
                    [
                        int(passes[i]),
                        int(cells[i]),
                        mhz * 1_000_000,
                        x.real,
                        x.imag,
                        delta[i - 1] if i else "",
                    ]
                )
            print(
                f"{int(cells[-1])} cells, last maximum change across S-parameters at {ghz:g} GHz {delta[-1]:.6g}."
            )
            if len(delta) < 2 or not all(v < DELTA_S for v in delta[-2:]):
                print(
                    f"Mesh adaptation at {ghz:g} GHz did not meet the two-check target."
                )
    with (folder / "efficiency.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["frequency_hz", "radiation_efficiency", "total_efficiency"])
        f_rad, rad = read(rf"Efficiencies\Rad. Efficiency [{excitation}]")
        f_tot, tot = read(rf"Efficiencies\Tot. Efficiency [{excitation}]")
        if f_rad != f_tot or {round(f * 1e9) for f in f_rad} != {
            round(f * 1e9) for f in CUTS_GHZ
        }:
            raise ValueError("Inconsistent efficiency frequencies")
        for ghz, eta, eta_tot in zip(f_rad, rad, tot):
            w.writerow([round(ghz * 1e9), eta.real, eta_tot.real])
    idx = min(range(len(s11)), key=lambda i: abs(s11[i]))
    print(
        f"{len(direct)} direct solves, {len(freq)} sweep points. Sampled minimum at {freq[idx]:.3f} GHz, {20 * math.log10(abs(s11[idx])):.3f} dB."
    )


def export_cuts(folder):
    """Validate the solid-angle integral before converting linear directivity to dBi."""
    angles = list(range(-180, 181, 3))
    n = len(angles)
    checks = []
    samples = []
    for ghz in CUTS_GHZ:
        values = [
            float(line)
            for line in (folder / f"directivity_{ghz}.tsv")
            .read_text(encoding="utf-8-sig")
            .splitlines()
        ]
        if len(values) != 2 * n + 36 * 72 or any(
            not math.isfinite(v) or v < 0 for v in values
        ):
            raise ValueError(f"Invalid directivity samples at {ghz} GHz")
        sphere = values[2 * n :]
        weights = [
            math.sin(math.radians(2.5 + 5 * j)) for j in range(36) for _ in range(72)
        ]
        mean = sum(v * w for v, w in zip(sphere, weights)) / sum(weights)
        checks.append((round(ghz * 1e9), mean, 10 * math.log10(mean)))
        if abs(mean - 1) > 0.01:
            print(
                f"Mean spherical directivity is {mean:.5g} at {ghz} GHz. Keeping CST values unchanged."
            )
        if any(v == 0 for v in values[: 2 * n]):
            raise ValueError(
                f"Zero directivity cannot be expressed in finite dBi at {ghz} GHz"
            )
        db = [10 * math.log10(v) for v in values[: 2 * n]]
        for i in (0, n // 2, n - 1):
            if abs(db[i] - db[n + i]) > 1e-6:
                raise ValueError("Principal cuts disagree at the poles")
        samples.append(db)
    with (folder / "cuts.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["angle_deg"]
            + [f"{plane}_{ghz:g}GHz_dBi" for plane in ("xz", "yz") for ghz in CUTS_GHZ]
        )
        for i, angle in enumerate(angles):
            w.writerow(
                [angle] + [cut[i + offset] for offset in [0, n] for cut in samples]
            )

    with (folder / "normalization.csv").open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["frequency_hz", "sphere_mean_linear", "offset_dB"])
        w.writerows(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New directory for the project and data"
    )
    parser.add_argument(
        "--modes",
        type=int,
        default=6,
        help="Number of port modes retained in CST. Only mode 1 is excited.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Regenerate CSVs from an existing closed project and its directivity tables",
    )
    args = parser.parse_args()
    if args.modes < 1:
        parser.error("Retain at least one port mode")
    folder = args.directory.resolve()
    if not args.export_only:
        vba_path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        solve(folder, args.modes)
    export_sweep(folder)
    export_cuts(folder)


if __name__ == "__main__":
    main()
