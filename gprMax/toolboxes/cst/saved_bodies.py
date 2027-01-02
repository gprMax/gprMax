"""Optional, independent checks on the names in CST's final shape list."""

import math
import struct


def read_boxes(facets, index):
    """Read the CST 2024.5 box preview when both saved name lists agree.

    The facets in this layout describe bounding boxes, not the model's
    actual faces. Ignore other layouts, partial lists and invalid extents.
    The coordinates are single precision in the project's length unit.
    """
    if len(facets) < 56 or len(index) < 100:
        return {}
    version, mode, count, size, groups, objects, block = struct.unpack_from("<d6I", facets)
    if (version, mode, groups, objects, block) != (5.0, 5, 2 * count, count, 864 * count):
        return {}
    if struct.unpack_from("<I", index)[0] != 3 or struct.unpack_from("<II", index, 92) != (count, size):
        return {}
    start = 56 + 92 * count
    if not count or start + size + block > len(facets) or 100 + size > len(index):
        return {}
    labels = facets[start : start + size]
    boxes = {}
    names = []
    offset = 0
    for i in range(count):
        row = struct.unpack_from("<6I6f", facets, 56 + 92 * i)
        if row[:3] != (36, 2, 864) or row[4] != i:
            return {}
        raw = labels[offset : offset + row[3]]
        names.append(raw)
        offset += row[3]
        if not raw.startswith(b"solid$") or b":" not in raw:
            return {}
        try:
            key = raw[6:].decode("utf-8")
        except UnicodeDecodeError:
            return {}
        low, high = row[6:9], row[9:]
        if key in boxes or not all(math.isfinite(x) for x in row[6:]) or any(a > b for a, b in zip(low, high)):
            return {}
        boxes[key] = (low, high)
    if offset != size or b"".join(sorted(names)) != index[100 : 100 + size]:
        return {}
    return boxes


def split_order(pieces, names, boxes, scale):
    """Use a complete one-to-one match only when all pieces remain in place."""
    if any(name not in boxes for name in names):
        return None
    import numpy as np
    from scipy.spatial import cKDTree

    from gprMax.cad import occ

    actual = np.array([occ.bounds(piece).ravel() for piece in pieces])
    expected = np.array([boxes[name] for name in names]).reshape(-1, 6) * scale
    tol = 10 * occ.TOL + 2 * np.finfo(np.float32).eps * np.max(np.abs(expected), axis=1)
    matches = cKDTree(actual).query_ball_point(expected, tol, p=np.inf)
    if any(len(ids) != 1 for ids in matches):
        return None
    order = [ids[0] for ids in matches]
    return order if len(set(order)) == len(pieces) else None
