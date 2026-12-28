"""Shared CUDA, OpenCL and Metal fragments for directed Yee terminals."""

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
