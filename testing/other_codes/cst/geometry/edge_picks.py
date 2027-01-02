"""Measure pick IDs for edge blends and chamfers using independent CST projects."""

import argparse
import csv
import json
import math
from itertools import combinations
from pathlib import Path

from brick_picks import _query, interior_point, mirror
from cases import HEADER, brick


def selections():
    for count in (1, 2, 3):
        for ids in combinations(range(1, 13), count):
            yield ids
            if count > 1:
                yield ids[::-1]
    for ids in [
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (1, 3, 5, 7),
        (2, 4, 6, 8),
        (4, 6, 9, 10),
        (2, 8, 11, 12),
        (3, 7, 9, 11),
        (1, 5, 10, 12),
        tuple(range(1, 9)),
        tuple(range(1, 13)),
    ]:
        yield ids
        yield ids[::-1]


def _build(key, op, ids, lo, hi, radius):
    from gprMax.toolboxes.cst.coordinates import BRICK_EDGES, BRICK_LOOPS

    cmd = brick(key, "PEC", lo, hi)
    for i in ids:
        cmd += f'Pick.PickEdgeFromId "part:{key}","{i}","{BRICK_EDGES[i - 1][0]}"\n'
    if op == "blend":
        return cmd + f'Solid.BlendEdge "{radius}"\n'
    # Use an adjacent reference face for the last selected edge.
    face = next(j for j, loop in enumerate(BRICK_LOOPS, 1) if set(BRICK_EDGES[ids[-1] - 1]) <= set(loop))
    return cmd + f'Solid.ChamferEdge "{radius}","45","False","{face}"\n'


def _model(cmd):
    from gprMax.toolboxes.cst.geometry import GeometryHistory
    from gprMax.toolboxes.cst.project import Project, _commands

    history = GeometryHistory(Project({}, (2e9, 3e9)))
    for name, args in _commands(cmd.splitlines()):
        history.apply(name, args)
    return history.cad


def _plans(lo, hi, radius, edits, before=None, after=None):
    from gprMax.toolboxes.cst.edge_picks import edit_name

    for op in ("blend", "chamfer"):
        for i, ids in enumerate(selections()):
            if edits and len(ids) > 1:
                continue
            key = op[0] + str(i)
            cmd = _build(key, op, ids, lo, hi, radius)
            if before is not None:
                cmd = cmd.replace("Pick.PickEdgeFromId", mirror(key, before) + "Pick.PickEdgeFromId", 1)
            if after is not None:
                cmd += mirror(key, after)
            if not edits:
                yield key, op, ids, cmd
                continue
            body = _model(cmd).body("part:" + key)
            if len(body.faces) != 7:
                raise ValueError("Generate the main edge ID table before measuring edits")
            for index, face in sorted(body.faces.items()):
                pick = f'Pick.PickFaceFromId "part:{key}", "{index}"\n'
                for mode in ("solid", "local", "refit"):
                    for sign in (-1, 1):
                        amount = sign * radius * 0.35
                        label = edit_name(body.edge_feature, face, index, mode, amount)
                        if mode == "refit" and "-refit-" not in label:
                            continue
                        number = "p" if sign > 0 else "n"
                        name = f"{key}f{index}{mode[0]}{number}"
                        if mode == "solid":
                            action = f'Solid.OffsetSelectedFaces "{amount}"\n'
                        else:
                            action = f'With LocalModification\n.Reset\n.Name "part:{key}"\n.SetConsiderBlends "{mode == "refit"}"\n.OffsetSelectedFaces "{amount}"\nEnd With\n'
                        code = (
                            (cmd + pick + action)
                            .replace(f'"{key}"', f'"{name}"')
                            .replace(f'"part:{key}"', f'"part:{name}"')
                        )
                        yield name, label, ids, code


def prepare(root, edits, mirrored=False, late=False):
    import numpy as np

    from gprMax.cad import occ
    from gprMax.toolboxes.cst.axial import Block
    from gprMax.toolboxes.cst.brick_picks import KINDS
    from gprMax.toolboxes.cst.edge_picks import incidence
    from gprMax.toolboxes.cst.topology import midpoint

    root.mkdir(parents=True, exist_ok=False)
    for v, (lo, hi, radius) in enumerate(
        [
            ((-2, -4, -1), (3, 4, 6), 0.8),
            ((1.5, -2.5, -4.625), (14.75, 5, 1.25), 0.5),
            ((-13, 1.625, 4), (-4, 14.5, 15), 1.25),
        ]
    ):
        block = Block(np.array(lo), np.eye(3), np.subtract(hi, lo))
        before = v if mirrored else None
        after = ((v + int(mirrored)) % 3) if late else None
        for axis in (before, after):
            if axis is None:
                continue
            reflection = np.eye(3)
            reflection[axis, axis] = -1
            block = block.transformed(reflection, np.zeros(3))
        probes = {}
        for key, op, ids, cmd in _plans(lo, hi, radius, edits, before, after):
            try:
                shape = _model(cmd).body("part:" + key).shape
                match = incidence(shape, block)
                if not match:
                    continue
                tag, groups = match
                queries = [
                    [midpoint(item).tolist() if kind == "Edge" else interior_point(kind, item) for item in group]
                    for kind, group in zip(KINDS, groups)
                ]
                probes[key] = dict(
                    operation=op,
                    edges=ids,
                    code=cmd,
                    topology=tag,
                    properties=[occ.properties(shape, d)[0] for d in (3, 2)],
                    queries=queries,
                )
            except (ValueError, RuntimeError) as exc:
                print(f"Skipping {key} ({exc})")
        (root / f"edges{v}.json").write_text(json.dumps(probes, allow_nan=False), encoding="ascii")
        print(f"Prepared {len(probes)} cases for variant {v}", flush=True)


def measure(root):
    import cst.interface

    if any(c in str(root) for c in '"\r\n'):
        raise ValueError("Use a directory without quotes or newlines")
    env = cst.interface.DesignEnvironment.new(gui_linux=False)
    try:
        with env.quiet_mode_enabled():
            for v in range(3):
                probes = json.loads((root / f"edges{v}.json").read_text(encoding="ascii"))
                dest = root / f"results{v}.tsv"
                dest.touch(exist_ok=False)
                keys = list(probes)
                for first in range(0, len(keys), 200):
                    project = env.new_mws()
                    try:
                        project.model3d.add_to_history("setup", HEADER)
                        for k in keys[first : first + 200]:
                            case = probes[k]
                            try:
                                project.model3d.add_to_history(k, case["code"])
                            except Exception as exc:
                                # CST can reject an edge combination even if OCCT can build it.
                                if "add_to_history" not in str(exc) or "connection" in str(exc).lower():
                                    raise
                                continue
                            project.schematic.execute_vba_code(f'''Sub Main
Open "{dest}" For Append As #1
{_query(k, case["queries"])}
Close #1
End Sub''')
                    finally:
                        project.close()
                    print(f"Measured variant {v} through {keys[min(first + 199, len(keys) - 1)]}", flush=True)
    finally:
        env.close()


def _record(case, values):
    if not all(math.isclose(a, float(b), rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(case["properties"], values[:2])):
        return
    nums = list(map(int, values[2:]))
    groups = []
    for points in case["queries"]:
        ids, nums = nums[: len(points)], nums[len(points) :]
        if len(set(ids)) != len(points) or min(ids) < 1:
            return
        groups.append(" ".join(map(str, ids)))
    if not nums:
        return (case["operation"], " ".join(map(str, case["edges"])), case["topology"], *groups)


def collate(root, output):
    samples = []
    for v in range(3):
        probes = json.loads((root / f"edges{v}.json").read_text(encoding="ascii"))
        rows = {}
        for line in (root / f"results{v}.tsv").read_text(encoding="ascii").splitlines():
            key, *vals = line.split()
            if key in rows:
                raise ValueError(f"Duplicate edge measurement {key}")
            rows[key] = _record(probes[key], vals)
        samples.append(rows)
    matched = {
        row[:2]: row[2:] for key, row in samples[0].items() if row and all(s.get(key) == row for s in samples[1:])
    }
    stable = []
    for (op, labels), record in matched.items():
        ids = list(map(int, labels.split()))
        reverse = " ".join(labels.split()[::-1])
        if ids == sorted(ids) and matched.get((op, reverse)) == record:
            stable.append((op, labels, *record))
    print(f"{len(stable)} selections matched in all three projects and both pick orders")
    if not stable:
        raise ValueError("No consistent edge records")
    with output.open("x", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("operation", "selection", "topology", "faces", "edges", "vertices"))
        writer.writerows(stable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "measure", "collate"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=Path("edge_ids.csv"))
    parser.add_argument("--edits", action="store_true", help="Prepare subsequent local face edits")
    parser.add_argument("--mirrored", action="store_true", help="Mirror before edge treatment")
    parser.add_argument("--mirror-after", action="store_true", help="Mirror between edge treatment and face edit")
    args = parser.parse_args()
    if args.command == "collate":
        collate(args.directory, args.output)
    elif args.command == "prepare":
        if args.mirror_after and not args.edits:
            parser.error("--mirror-after is used with --edits")
        prepare(args.directory.resolve(), args.edits, args.mirrored, args.mirror_after)
    else:
        measure(args.directory.resolve())
