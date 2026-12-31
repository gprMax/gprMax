"""Shared CUDA, OpenCL and Metal packing and kernels for Yee terminals."""

import numpy as np


def pack_volume_edges(terminals, info, values, stride):
    """Append sparse edge lists to the existing integer and real device buffers.

    A point or segment retains its xyz row. A volume replaces xyz with
    (-coordinate offset, edge count, weight offset). Grid indices are
    nonnegative and both offsets are absolute in their respective buffers.
    The integer tail holds xyz triples. The real tail holds sum(w**2)
    followed by the weights w for each terminal. The packed axis still
    carries the axial layer count, independent of the number of edges.
    """
    indices = [info.ravel()]
    coefficients = [values.ravel()]
    ip, fp = info.size, values.size
    for i, terminal in enumerate(terminals):
        edges = getattr(terminal, "volume_edges", None)
        if edges is None:
            continue
        weights = terminal.volume_weights
        if max(ip + edges.size, fp + 1 + weights.size) > np.iinfo(np.int32).max:
            raise ValueError("Volume terminal device arrays exceed the signed 32-bit index range")
        indices[0][stride * i : stride * i + 3] = (-ip, len(edges), fp)
        indices.append(np.asarray(edges, dtype=np.int32).ravel())
        coefficients.append(np.asarray([weights @ weights], dtype=values.dtype))
        coefficients.append(np.asarray(weights, dtype=values.dtype))
        ip += edges.size
        fp += 1 + weights.size
    if len(indices) == 1:
        return info, values
    return np.concatenate(indices), np.concatenate(coefficients)


def volume_sum(info, values):
    """Gather a weighted electric field for V = -dl * weighted_field."""
    return f"""
        weighted_field = 0;
        for (int edge = 0; edge < y; ++edge) {{
            int base = -x + 3 * edge;
            int ex = {info}[base], ey = {info}[base+1], ez = {info}[base+2];
            $REAL value = polarisation == 0 ? Ex[IDX3D_FIELDS(ex,ey,ez)] :
                (polarisation == 1 ? Ey[IDX3D_FIELDS(ex,ey,ez)] : Ez[IDX3D_FIELDS(ex,ey,ez)]);
            weighted_field += {values}[z + 1 + edge] * value;
        }}
"""


def volume_correct(info, values):
    """Scatter a single circuit correction with the same weights as the gather."""
    return f"""
        for (int edge = 0; edge < y; ++edge) {{
            int base = -x + 3 * edge;
            int ex = {info}[base], ey = {info}[base+1], ez = {info}[base+2];
            $REAL change = {values}[z + 1 + edge] * correction;
            if (polarisation == 0) Ex[IDX3D_FIELDS(ex,ey,ez)] += change;
            else if (polarisation == 1) Ey[IDX3D_FIELDS(ex,ey,ez)] += change;
            else Ez[IDX3D_FIELDS(ex,ey,ez)] += change;
        }}
"""


# Inverse of terminal_geometry.device_axis. Legacy codes 0, 1, 2 stay unchanged.
DECODE_AXIS = """
    int direction = polarisation < 0 ? -1 : 1;
    int packed_axis = polarisation < 0 ? -1 - polarisation : polarisation;
    int edge_count = 1 + packed_axis / 3;
    polarisation = packed_axis % 3;
"""

_EDGE = """
        int ex = x + (polarisation == 0 ? edge : 0);
        int ey = y + (polarisation == 1 ? edge : 0);
        int ez = z + (polarisation == 2 ? edge : 0);
"""

MEAN_FIELD = (
    """
    $REAL mean_field = 0;
    for (int edge = 0; edge < edge_count; ++edge) {
    """
    + _EDGE
    + """
        mean_field += polarisation == 0 ? Ex[IDX3D_FIELDS(ex,ey,ez)] : (polarisation == 1 ? Ey[IDX3D_FIELDS(ex,ey,ez)] : Ez[IDX3D_FIELDS(ex,ey,ez)]);
    }
    mean_field /= edge_count;
"""
)

CORRECT_FIELD = (
    """
    for (int edge = 0; edge < edge_count; ++edge) {
    """
    + _EDGE
    + """
        if (polarisation == 0) Ex[IDX3D_FIELDS(ex,ey,ez)] += correction;
        else if (polarisation == 1) Ey[IDX3D_FIELDS(ex,ey,ez)] += correction;
        else Ez[IDX3D_FIELDS(ex,ey,ez)] += correction;
    }
"""
)
