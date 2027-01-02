"""Run a two-point discrete port with CST Studio Suite's frequency-domain solver."""

import argparse
import csv
from pathlib import Path
import re


def brick(name, z1, z2):
    return f"""With Brick
 .Reset
 .Name "{name}"
 .Component "dipole"
 .Material "PEC"
 .Xrange "-2","2"
 .Yrange "-2","2"
 .Zrange "{z1}","{z2}"
 .Create
End With"""


HISTORY = {
    "Units and frequency band": '''ChangeSolverType "HF Frequency Domain"
With Units
 .Geometry "mm"
 .Frequency "GHz"
 .Time "ns"
End With
Solver.FrequencyRange "2", "3"''',
    "Open domain": """With Background
 .ResetBackground
 .Type "Normal"
 .Epsilon "1"
 .Mue "1"
 .XminSpace "30"
 .XmaxSpace "30"
 .YminSpace "30"
 .YmaxSpace "30"
 .ZminSpace "30"
 .ZmaxSpace "30"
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
    "PEC rods": 'Component.New "dipole"\n' + brick("minus", -25, -2) + "\n" + brick("plus", 2, 25),
    "50 ohm two point discrete port": """With DiscretePort
 .Reset
 .PortNumber "1"
 .Type "SParameter"
 .Impedance "50"
 .Radius "0.5"
 .SetP1 "False","0","0","-2"
 .SetP2 "False","0","0","2"
 .InvertDirection "False"
 .LocalCoordinates "False"
 .Monitor "True"
 .Create
End With""",
    "Adaptive CST frequency sweep": """With FDSolver
 .SetMethod "Tetrahedral","General purpose"
 .MeshAdaptionTet "True"
 .ResetSampleIntervals "all"
 .AddSampleInterval "", "", "1", "Automatic", "True"
 .AddSampleInterval "", "", "", "Automatic", "False"
End With""",
}


def run(path):
    """Solve the full dipole with CST's automatic mesh and frequency refinement."""
    from cst.interface import DesignEnvironment

    env = DesignEnvironment.new()
    try:
        env.set_quiet_mode(True)
        project = env.new_mws()
        try:
            project.save(str(path))
            for name, commands in HISTORY.items():
                project.model3d.add_to_history(name, commands)
            project.save()
            if not project.model3d.run_solver():
                raise RuntimeError(f"CST solve failed. See {project.get_messages()}")
            project.save()
        finally:
            project.close()
    finally:
        env.close()


def export(path, output):
    """Mark the frequencies CST solved directly within the broadband sweep."""
    from cst.results import ProjectFile

    project = ProjectFile(str(path))
    results = project.get_3d()
    curve = results.get_result_item(r"1D Results\S-Parameters\S1,1")
    reference = results.get_result_item(r"1D Results\Reference Impedance\ZRef 1(1)")
    frequencies = curve.get_xdata()
    if any(abs(z - 50) > 1e-8 for z in reference.get_ydata()):
        raise ValueError("Expected a 50 ohm port reference.")

    log = (path.with_suffix("") / "Result" / "Model.log").read_text(errors="replace")
    samples = re.findall(r"Calculation \d+(?: of \d+)? \(Frequency: ([\d.]+) GHz\)", log)
    solved = {round(float(freq) * 1e9) for freq in samples}
    hz = [round(freq * 1e9) for freq in frequencies]
    if not solved or not solved.issubset(hz):
        raise ValueError("Cannot locate the CST solver samples on the exported frequency grid.")

    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("frequency_hz", "R_ohm", "X_ohm", "S_real", "S_imag", "solved"))
        for f, s in zip(hz, curve.get_ydata(), strict=True):
            z = 50 * (1 + s) / (1 - s)
            writer.writerow((f, z.real, z.imag, s.real, s.imag, int(f in solved)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New folder for the CST project and cst.csv")
    folder = parser.parse_args().directory.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    model = folder / "dipole.cst"
    run(model)
    export(model, folder / "cst.csv")
