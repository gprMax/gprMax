"""Build and run the COMSOL RF frequency-domain reference in a separate run directory."""

import argparse
import json
from pathlib import Path
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--detail-only", action="store_true", help="Solve just the twelve additional reflection frequencies"
    )
    parser.add_argument("--comsol", type=Path, default=Path("C:/Program Files/COMSOL/COMSOL64/Multiphysics"))
    a = parser.parse_args()
    work = a.directory.resolve()
    work.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    params = json.loads((here / "geometry.json").read_text())
    params["frequencies_GHz"] = (
        params["reflection_detail_GHz"]
        if a.detail_only
        else sorted(set(params["frequencies_GHz"] + params["reflection_detail_GHz"]))
    )
    declarations = []
    for key, val in params.items():
        value = ",".join(map(str, val)) if isinstance(val, list) else str(val)
        declarations.append(f"input.setProperty({json.dumps(key)}, {json.dumps(value)});")
    program = (here / "PatchFEM.java").read_text().replace("// GEOMETRY_FROM_JSON", "\n".join(declarations))
    source = work / "PatchFEM.java"
    source.write_text(program)
    subprocess.run(
        [
            a.comsol / "java/win64/jre/bin/javac.exe",
            "-proc:none",
            "-cp",
            str(a.comsol / "plugins/*"),
            "-d",
            work,
            source,
        ],
        check=True,
    )
    with (work / "console.log").open("w") as log:
        subprocess.run(
            [
                a.comsol / "bin/win64/comsolbatch.exe",
                "-np",
                "6",
                "-prefsdir",
                work / "prefs",
                "-tmpdir",
                work / "tmp",
                "-configuration",
                work / "config",
                "-inputfile",
                work / "PatchFEM.class",
                "-outputfile",
                work / "solution.mph",
                "-batchlog",
                work / "fem.log",
            ],
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    lines = (work / "console.log").read_text().splitlines()
    rows = [s.removeprefix("PATCH_SAMPLE,") for s in lines if s.startswith("PATCH_SAMPLE,")]
    triangles = [s.removeprefix("FEED_TRIANGLE,") for s in lines if s.startswith("FEED_TRIANGLE,")]
    if not triangles:
        raise RuntimeError("COMSOL did not export the port mesh")
    (work / "port_mesh.csv").write_text("\n".join(triangles) + "\n")
    if len(rows) != 74 * len(params["frequencies_GHz"]):
        raise RuntimeError(f"COMSOL did not export the patch sweep; see {work/'fem.log'}")
    (work / "patch_cut.csv").write_text(
        "Hz,theta_deg,phi_deg,S11_re,S11_im,Ex_re,Ex_im,Ey_re,Ey_im,Ez_re,Ez_im\n" + "\n".join(rows) + "\n"
    )
