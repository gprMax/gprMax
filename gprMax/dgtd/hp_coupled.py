"""Trace and source constraints on local polynomial degrees."""

import numpy as np


def protected_planar(op, objects, *, terminals=True):
    """Keep both sides of driven cuts and all fitted wall rows at full degree.

    The Yee seam, guide interiors and PML are handled by hp.configure.
    Standalone compact solvers can restrict terminal rows and lifts directly.
    """
    from gprMax.user_objects.cmds_multiuse import EigenmodePort, VoltageSource

    from .plane_wave import PLANE_WAVES
    from .port_verification import padded_windows
    from .traces2d import LineTrace, port_line, rectangle
    from .voltage2d import terminal_rows

    mask = np.zeros(op.k, dtype=bool)
    for sample in op.wall_samples:
        mask[sample.cells] = True
    for obj in objects:
        if terminals and isinstance(obj, VoltageSource):
            mask[terminal_rows(op, obj)[0]] = True
        elif isinstance(obj, PLANE_WAVES):
            for edge in rectangle(obj, op.mode):
                mask[LineTrace(op, *edge).cells] = True
        elif isinstance(obj, EigenmodePort):
            guide = op.virtual_guides.get(int(obj.kwargs["port"]))
            a, b, sign = port_line(obj, op.mode)
            mask[LineTrace(op, a, b, sign, guide=guide).cells] = True
            if obj.kwargs.get("open_aperture"):
                for _, lower, upper in padded_windows(a, b):
                    mask[LineTrace(op, lower, upper, sign).cells] = True
            if guide is None and obj.kwargs.get("launch_offset"):
                mask[LineTrace(op, *port_line(obj, op.mode, launch=True)).cells] = True
    return np.flatnonzero(mask)
