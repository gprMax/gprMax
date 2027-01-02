"""Look up CST's persistent pick numbers for a Boolean between two bricks.

An identical solid can have different face numbers depending on which end
of the cutter was flush, extended, or inside. For each arrangement the
table records the IDs at points on the actual CST result. The ordering is
geometric, so neither OCCT traversal order nor the dimensions are keys.
See testing/other_codes/cst/geometry/brick_picks.py for the measurements.
"""

import csv
import zlib
from functools import cache
from importlib.resources import files

import numpy as np

from gprMax.cad import occ

from .coordinates import BRICK_FACES

_TOL = 10 * occ.TOL
KINDS = ("Face", "Edge", "Vertex")


def _records(mirrored=False, imprint=False, sheet=False):
    filename = ("mirror_" if mirrored else "") + (
        "sheet_ids.csv" if sheet else "imprint_brick_ids.csv" if imprint else "brick_ids.csv"
    )
    return _read_table(filename)


@cache
def _read_table(filename):
    table = files(__package__).joinpath(filename)
    if not table.is_file():
        return {}
    with table.open(encoding="ascii", newline="") as source:
        rows = csv.reader(source)
        next(rows)
        return {(op, key): (tag, groups) for op, key, tag, *groups in rows}


def _position(lower, upper, size):
    """Encode the relation of the two end planes to the corresponding stock planes."""
    if abs(upper) < _TOL:
        return "L"
    if abs(lower - size) < _TOL:
        return "H"
    if upper < 0 or lower > size:
        return None
    start = 0 if abs(lower) < _TOL else int(np.sign(lower))
    end = 0 if abs(upper - size) < _TOL else int(np.sign(upper - size))
    return str(3 * (start + 1) + end + 1)


def incidence(shape, base, lo, hi):
    """Order each set by the vertices incident on its members.

    A vertex lies on one of at most four planes in each direction. The
    resulting integer triples also identify holes and disconnected pieces.
    Check the whole incidence pattern before applying any reference number.
    """
    planes = []
    for lower, upper, size in zip(lo, hi, base.size):
        ordered = np.sort([0, lower, upper, size])
        planes.append(ordered[np.r_[True, np.diff(ordered) > _TOL]])
    codes = {}
    for v in occ.parts(shape, "Vertex"):
        point = base.local(occ.properties(v)[1])
        code = 0
        for direction, (p, x) in enumerate(zip(planes, point)):
            i = int(np.argmin(abs(p - x)))
            if abs(p[i] - x) > _TOL:
                return None
            code += i * 4**direction
        if hash(v) in codes:
            return None
        codes[hash(v)] = code
    return ordered_entities(shape, codes)


def ordered_entities(shape, codes, *, ignore_poles=False):
    """Sort by vertex incidence, rejecting entities that share the same key."""
    from OCP.BRep import BRep_Tool

    groups, pattern = [], []
    for kind in KINDS:
        order = {}
        for item in occ.parts(shape, kind):
            if ignore_poles and kind == "Edge" and BRep_Tool.Degenerated_s(item):
                continue
            key = tuple(sorted(codes[hash(v)] for v in occ.parts(item, "Vertex")))
            if key in order:
                return None
            order[key] = item
        pattern.append(sorted(order))
        groups.append([order[key] for key in pattern[-1]])
    return f"{zlib.crc32(str(pattern).encode('ascii')):08x}", groups


def _sheet_position(target, tool, lo, hi, operation):
    """Classify contact along the collapsed dimension, then the two in-plane spans."""
    a, b = target.sheet_axis, tool.sheet_axis
    if a is not None and b is not None:
        if a != b or abs(lo[a]) > _TOL:
            return None
        mode = "P"  # Coplanar sheets.
    elif operation != "imprint":
        return None
    elif a is None:
        if abs(lo[b]) < _TOL:
            mode = "L"
        elif abs(lo[b] - target.block.size[b]) < _TOL:
            mode = "U"
        else:
            return None
    elif abs(hi[a]) < _TOL:
        mode = "D"  # Tool entirely below the sheet.
    elif abs(lo[a]) < _TOL:
        mode = "B"  # Bottom of the tool on the sheet.
    elif lo[a] < 0 < hi[a]:
        mode = "X"
    else:
        return None
    axis = b if a is None else a
    size = (target.block or target.sheet).size
    spans = [_position(lo[i], hi[i], size[i]) for i in range(3) if i != axis]
    if any(s in (None, "L", "H") for s in spans):
        return None
    return "xyz"[axis] + mode + "".join(spans)


def assign(result, target, tool, operation):
    """Return whether this is a supported arrangement, even if its IDs are ambiguous."""
    base, cutter = target.block or target.sheet, tool.block or tool.sheet
    if not base or not cutter or base.edits or cutter.edits:
        return False
    # The sheet records cover the positive collapsed face. Reversing
    # an individual sheet can change ACIS's edge traversal order.
    for body in (target, tool):
        if body.sheet and occ.plane_normal(body.shape) @ body.sheet.basis[:, body.sheet_axis] < 0:
            return False
    lo = base.local(cutter.origin)
    hi = lo + cutter.size
    relative = None
    if not np.allclose(base.basis, cutter.basis, atol=1e-10, rtol=0):
        if operation != "imprint" or not (target.block and tool.sheet):
            return False
        # A reflection about the stamp centre can leave its footprint
        # unchanged while changing the order of new edge and face IDs.
        signs = np.sign(np.diag(base.basis.T @ cutter.basis))
        flipped = np.flatnonzero(signs < 0)
        if len(flipped) != 1 or not np.allclose(base.basis * signs, cutter.basis, atol=1e-10, rtol=0):
            return False
        relative = flipped[0]
        lo, hi = np.sort([lo, lo + signs * cutter.size], axis=0)
    if target.sheet or tool.sheet:
        key = _sheet_position(target, tool, lo, hi, operation)
        if key is None:
            return False
        if relative is None:
            record = _records(base.mirrored, sheet=True).get((operation, key))
        else:
            key = f"{int(base.mirrored)}{relative}{key}"
            record = _read_table("mixed_sheet_ids.csv").get((operation, key))
        if record is None:
            return False
    else:
        flags = [_position(*p) for p in zip(lo, hi, base.size)]
        if None in flags:
            return False
        touching = sum(f in ("L", "H") for f in flags)
        if touching and operation != "imprint" and (operation != "add" or touching > 1):
            return False
        record = _records(base.mirrored, operation == "imprint").get((operation, "".join(flags)))
    if record:
        match = incidence(result.shape, base, lo, hi)
        if match is not None and match[0] == record[0]:
            for table, entities, ids in zip(
                (result.faces, result.edges, result.vertices), match[1], record[1], strict=True
            ):
                table.update(zip(map(int, ids.split()), entities, strict=True))
            if target.sheet:
                result.align_u = dict.fromkeys(result.faces, next(iter(target.align_u.values())))
            else:
                _plane_directions(result, target, tool, lo, hi)
    # Unstable references or a different kernel split: leave the shape usable
    # for coordinate picking. Never substitute similarly numbered entities.
    return True


def _plane_directions(result, target, tool, lo, hi):
    from .topology import centre, normal

    base = target.block
    for i, face in result.faces.items():
        axis = int(np.argmax(abs(normal(face) @ base.basis)))
        x = base.local(centre(face))[axis]
        for parent, ends in ((target, (0, base.size[axis])), (tool, (lo[axis], hi[axis]))):
            side = int(abs(x - ends[1]) < _TOL)
            if abs(x - ends[side]) < _TOL:
                index = BRICK_FACES.index((axis, side)) + 1
                if index in parent.align_u:
                    result.align_u[i] = parent.align_u[index]
                break
