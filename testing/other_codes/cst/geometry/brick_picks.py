"""Reproduce the CST brick reference table using separate CAD and CST Python environments."""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

from cases import HEADER, brick


def _ends(variant, index, code, a, b):
    if variant == 2:
        if code == "L":
            ends = (-0.125, 0)
        elif code == "H":
            ends = (1, 1.125)
        else:
            i, j = divmod(int(code), 3)
            ends = ((-0.31, 0, 0.15)[i], (0.56, 1, 1.17)[j])
        return [a + (b - a) * v for v in ends]
    delta = 3 if variant == 0 else 2 + index
    if code == "L":
        return a - delta, a
    if code == "H":
        return b, b + delta
    inner = b - 3 if variant == 0 else a + int((b - a) * 0.65)
    i, j = divmod(int(code), 3)
    return a + (i - 1) * delta, (inner, b, b + delta)[j]


_BOUNDS = (
    ((0, 0, 0), (12, 16, 20)),
    ((-7, 4, -2), (18, 22, 11)),
    ((3.625, -2.125, 5.5), (13.875, 11.5, 12.875)),
)


def _sheet_cases(variant):
    for op in ("Add", "Intersect", "Subtract", "Imprint"):
        for axis in range(3):
            for mode in "PDBXUL" if op == "Imprint" else "P":
                for flags in product("012345678", repeat=2):
                    if op == "Subtract" and all(i in "1245" for i in flags):
                        continue
                    if op == "Imprint" and mode == "X" and flags == ("2", "2"):
                        continue
                    key = op + "xyz"[axis] + mode + "".join(flags)
                    lo, hi = map(list, _BOUNDS[variant])
                    a, b = lo[axis], hi[axis]
                    x, y = lo.copy(), hi.copy()
                    transverse = [i for i in range(3) if i != axis]
                    for i, flag in zip(transverse, flags):
                        x[i], y[i] = _ends(variant, i, flag, lo[i], hi[i])
                    # P = coplanar, D/B/X = tool below, above, or crossing
                    # the sheet, U/L = sheet on upper/lower face of a brick.
                    spans = {
                        "P": (a, a),
                        "D": (a - 1, a),
                        "B": (a, a + 2),
                        "X": (a - 1, a + 2),
                        "U": (b, b),
                        "L": (a, a),
                    }
                    x[axis], y[axis] = spans[mode]
                    if mode not in "UL":
                        hi[axis] = a
                    yield key, op, lo, hi, x, y


def arrangements(variant, *, imprint=False, sheets=False, mixed=False):
    if mixed:
        # Rectangular sheet reaching exactly one side of a brick face.
        # Change the relative sense of a single axis without moving it.
        for key, op, lo, hi, x, y in _sheet_cases(variant):
            if op != "Imprint" or key[-3] not in "UL":
                continue
            if "6" in key[-2:] and any(i in "0378" for i in key[-2:]):
                for parity, axis in product(range(2), range(3)):
                    yield f"{op}{parity}{axis}{key[-4:]}", op, lo, hi, x, y
        return
    if sheets:
        yield from _sheet_cases(variant)
        return
    lo, hi = _BOUNDS[variant]
    for operation in ("Imprint",) if imprint else ("Subtract", "Add", "Intersect"):
        values = "012345678LH" if operation in ("Add", "Imprint") else "012345678"
        for flags in product(values, repeat=3):
            if not imprint and sum(c in "LH" for c in flags) > 1:
                continue  # No area of contact.
            if operation == "Subtract" and all(c in "1245" for c in flags):
                continue  # Empty result.
            if imprint and "".join(flags) in ("222", "666"):
                continue  # Strict containment without touching boundaries.
            x, y = zip(*(_ends(variant, i, c, lo[i], hi[i]) for i, c in enumerate(flags)))
            yield operation + "".join(flags), operation, lo, hi, x, y


def interior_point(kind, entity):
    """A mass centre can be outside an L-shaped face or inside a hole."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN

    from gprMax.cad import occ

    if kind != "Face":
        return occ.properties(entity)[1].tolist()
    f = BRepAdaptor_Surface(entity)
    u0, u1, v0, v1 = occ.BRepTools.UVBounds_s(entity)
    for s, t in product((0.39, 0.66, 0.12, 0.88, 0.015, 0.985), repeat=2):
        uv = gp_Pnt2d(u0 + s * (u1 - u0), v0 + t * (v1 - v0))
        if BRepClass_FaceClassifier(entity, uv, occ.TOL).State() == TopAbs_IN:
            return f.Value(*uv.Coord()).Coord()
    raise ValueError("Could not place a probe strictly inside the face")


def prepare(root, *, imprint=False, sheets=False, mixed=False):
    import numpy as np
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from gprMax.cad import occ
    from gprMax.toolboxes.cst.axial import Block
    from gprMax.toolboxes.cst.brick_picks import KINDS, incidence

    def box(a, b):
        axes = np.flatnonzero(np.subtract(b, a))
        if len(axes) == 2:
            i = axes[0]
            x, y = list(a), list(b)
            x[i], y[i] = b[i], a[i]
            return occ.face(occ.polygon([a, x, b, y]))
        return BRepPrimAPI_MakeBox(occ.point(a), occ.point(b)).Shape()

    root.mkdir(parents=True, exist_ok=False)
    for variant in range(3):
        rows = {}
        for key, op, lo, hi, x, y in arrangements(variant, imprint=imprint, sheets=sheets, mixed=mixed):
            if op == "Imprint":
                _, shape = occ.imprint(box(lo, hi), box(x, y))
            else:
                shape = occ.boolean(op.lower(), box(lo, hi), [box(x, y)]).Shape()
            base = Block(np.array(lo), np.eye(3), np.subtract(hi, lo))
            match = incidence(shape, base, base.local(x), base.local(y))
            if not match:
                raise ValueError(f"Unrecognised topology for {key} in variant {variant}, {lo} {hi} {x} {y}")
            tag, groups = match
            # CST reports both sides of a sheet in Solid.GetArea.
            sheet = occ.dimension(shape) == 2
            rows[key] = dict(
                topology=tag,
                properties=[
                    0 if sheet else occ.properties(shape, 3)[0],
                    occ.properties(shape, 2)[0] * (2 if sheet else 1),
                ],
                queries=[[interior_point(kind, item) for item in items] for kind, items in zip(KINDS, groups)],
            )
        (root / f"probes{variant}.json").write_text(json.dumps(rows, allow_nan=False), encoding="ascii")


def _query(key, groups):
    lines = [f'Print #1, "{key}"; vbTab; Solid.GetVolume("part:{key}"); vbTab; Solid.GetArea("part:{key}");']
    for kind, points in zip(("Face", "Edge", "Vertex"), groups):
        for pt in points:
            if len(pt) != 3 or not all(math.isfinite(x) for x in pt):
                raise ValueError("Invalid probe position")
            pos = ",".join(f"{x:.14g}" if abs(x) > 1e-11 else "0" for x in pt)
            lines.append(f'Print #1, vbTab; Pick.Get{kind}IdFromPoint("part:{key}",{pos});')
    return "\n".join([*lines, 'Print #1, ""'])


def _batch(environment, path, work):
    project = environment.new_mws()
    try:
        project.model3d.add_to_history("Units", HEADER)
        for start in range(0, len(work), 6):
            items = work[start : start + 6]
            project.model3d.add_to_history(items[0][0], "\n".join(code for _, code, _ in items))
            script = "\n".join(cmd for _, _, cmd in items)
            project.schematic.execute_vba_code(f'''Sub Main
Open "{path}" For Append As #1
{script}
Close #1
End Sub''')
    finally:
        project.close()


def _plans(root, *, imprint=False):
    for n, variant in enumerate((0, 1, 2) if imprint else (0, 1, 2, 0, 2)):
        probes = json.loads((root / f"probes{variant}.json").read_text(encoding="ascii"))
        yield n, variant, probes, root / f"boxes{n}.tsv"


def mirror(key, axis, *, origin="Free"):
    """Reverse handedness without changing the positions relative to the stock."""
    direction = ",".join(str(int(i == axis)) for i in range(3))
    return f"""With Transform
 .Reset
 .Name "part:{key}"
 .Origin "{origin}"
 .Center 0,0,0
 .PlaneNormal {direction}
 .Transform "Shape","Mirror"
End With
"""


def measure(root, *, mirrored=False, imprint=False, sheets=False, mixed=False):
    import cst.interface

    if any(c in str(root) for c in '"\r\n'):
        raise ValueError("Use a directory without quotes or newlines")
    env = cst.interface.DesignEnvironment.new(gui_linux=False)
    try:
        with env.quiet_mode_enabled():
            for n, variant, probes, path in _plans(root, imprint=imprint or mixed):
                path.touch(exist_ok=False)
                work = []
                for key, op, lo, hi, x, y in arrangements(variant, imprint=imprint, sheets=sheets, mixed=mixed):
                    if n >= 3:
                        if op != "Subtract":
                            continue
                        op = "Insert"
                    reflect = key[-6] == "1" if mixed else mirrored
                    code = (
                        brick(key, "PEC", lo, hi)
                        + brick("tool" + key, "PEC" if sheets or mixed else "Vacuum", x, y)
                        + (mirror("tool" + key, int(key[-5]), origin="ShapeCenter") if mixed else "")
                        + (mirror(key, variant) + mirror("tool" + key, variant) if reflect else "")
                        + f'Solid.{op} "part:{key}", "part:tool{key}"\n'
                    )
                    queries = probes[key]["queries"]
                    if reflect:
                        for group in queries:
                            for point in group:
                                point[variant] *= -1
                    work.append((key, code, _query(key, queries)))
                for start in range(0, len(work), 180):
                    _batch(env, path, work[start : start + 180])
                    print(path.name, min(start + 180, len(work)), len(work), flush=True)
    finally:
        env.close()


def _records(path, probes):
    records = {}
    for line in path.read_text(encoding="ascii").splitlines():
        key, volume, area, *raw = line.split()
        if key in records:
            raise ValueError(f"Duplicate case {key} in {path}")
        case = probes[key]
        for actual, expected in zip((volume, area), case["properties"]):
            if not math.isclose(float(actual), expected, rel_tol=1e-7, abs_tol=1e-6):
                raise ValueError(f"Shape mismatch on {key} in {path}")
        groups = []
        for points in case["queries"]:
            ids = list(map(int, raw[: len(points)]))
            if len(set(ids)) != len(points) or min(ids) < 1:
                raise ValueError(f"Invalid or ambiguous IDs for {key} in {path}")
            groups.append(" ".join(map(str, ids)))
            raw = raw[len(points) :]
        if raw:
            raise ValueError(f"Unexpected IDs for {key} in {path}")
        records[key] = (case["topology"], *groups)
    return records


def collate(root, output, *, imprint=False, sheets=False, mixed=False):
    samples = []
    for n, variant, probes, path in _plans(root, imprint=imprint or mixed):
        sample = _records(path, probes)
        required = {
            k
            for k, *_ in arrangements(variant, imprint=imprint, sheets=sheets, mixed=mixed)
            if n < 3 or k.startswith("Subtract")
        }
        if sample.keys() != required:
            raise ValueError(f"Unexpected or missing cases in {path}")
        samples.append(sample)
    records = {}
    for key, row in samples[0].items():
        if all(group.get(key, row) == row for group in samples[1:]):
            records[key] = row
    print(f"{len(records)} consistent arrangements, {len(samples[0]) - len(records)} omitted")
    with output.open("x", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("operation", "configuration", "topology", "faces", "edges", "vertices"))
        width = 6 if mixed else 4 if sheets else 3
        for key, row in sorted(records.items()):
            writer.writerow((key[:-width].lower(), key[-width:], *row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "measure", "collate"))
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--imprint", action="store_true", help="Measure subdivisions of the first brick's faces")
    group.add_argument("--sheets", action="store_true", help="Measure planar Boolean and sheet imprint operations")
    group.add_argument("--mixed-sheets", action="store_true", help="Reflect a rectangular stamp relative to a brick")
    parser.add_argument(
        "--mirrored", action="store_true", help="Mirror both bricks before each Boolean during measurement"
    )
    args = parser.parse_args()
    folder = args.directory.resolve()
    options = dict(imprint=args.imprint, sheets=args.sheets, mixed=args.mixed_sheets)
    if args.mixed_sheets and args.mirrored:
        parser.error("--mixed-sheets already checks both orientations of the brick")
    if args.stage == "prepare":
        prepare(folder, **options)
    elif args.stage == "measure":
        measure(folder, mirrored=args.mirrored, **options)
    else:
        name = "mixed_sheet_ids.csv" if args.mixed_sheets else "sheet_ids.csv" if args.sheets else "brick_ids.csv"
        collate(folder, folder / name, **options)
