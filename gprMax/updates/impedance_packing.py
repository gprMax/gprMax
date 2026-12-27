"""Shared CUDA and Metal layout for sparse FDTD impedance boundaries."""

import numpy as np


def _stencil_dtype(real, *, split=False):
    """Layout shared by NumPy and the CUDA and Metal Stencil structs."""
    # A finite sheet rim can see both traces of a normal H sample.
    terms = 5 if split else 4
    return np.dtype(
        [
            ("h_offset", np.int64, terms),
            ("h_component", np.int32, terms),
            ("component", np.int32),
            ("h_count", np.int32),
            ("order", np.int32, 2),
            ("coefficient", np.int32, 2),
            ("poles", np.int32),
            ("frozen", np.int32),
            ("start", np.int32),
            ("size", np.int32),
            ("start_y", np.int32),
            ("start_p", np.int32),
            ("start_delta", np.int32),
            ("start_pml", np.int32),
            *([("start_split", np.int32)] if split else []),
            ("h_weight", real, terms),
            ("g_over_z", real, 2),
            ("inv_z", real, 2),
            ("runtime", real, 2),
            ("pml_scale", real),
        ],
        align=True,
    )


def _stencils(system, shape):
    """Resolve the compiled H samples relative to each E location once.

    Use the actual sample coordinates, including any virtual-guide padding.
    The offsets can be negative or exceed a signed 32-bit field index.
    """
    edges = system.edge_info
    index = np.ravel_multi_index(edges[:, 1:4].T, shape)
    split = getattr(system, "split", None)
    layout = _stencil_dtype(system.edge_runtime.dtype, split=split is not None)
    data = np.zeros(system.edge_count, dtype=layout)
    data["component"] = edges[:, 0]
    if split is not None:
        data["component"][split.edge_trace >= 0] = 3
    data["runtime"] = system.edge_runtime
    data["h_count"] = edges[:, 5]
    terms = data["h_component"].shape[1]
    if np.any(edges[:, 5] > terms):
        raise ValueError(f"A Yee edge has at most {terms} magnetic circulation samples")
    for term in range(terms):
        rows = np.flatnonzero(edges[:, 5] > term)
        h = edges[rows, 4] + term
        info = system.h_info[h]
        data["h_component"][rows, term] = info[:, 0]
        data["h_offset"][rows, term] = np.ravel_multi_index(info[:, 1:].T, shape) - index[rows]
        data["h_weight"][rows, term] = system.h_weight[h]
        if split is not None:
            secondary = rows[split.h_trace[h] >= 0]
            data["h_component"][secondary, term] = 3
            data["h_offset"][secondary, term] = 0
    for port in range(2):
        rows = np.flatnonzero(edges[:, 7] > port)
        p = edges[rows, 6] + port
        models = system.port_info[p, 0]
        data["order"][rows, port] = system.model_info[models, 0]
        data["coefficient"][rows, port] = system.model_info[models, 1]
        data["g_over_z"][rows, port] = system.port_g_over_Z0[p]
        data["inv_z"][rows, port] = system.port_inv_Z0[p]
    if system.pole_coeffs.size:
        data["poles"] = np.diff(system.pole_offsets)
    if len(getattr(system, "pml_edge_indices", ())):
        data["pml_scale"][system.pml_edge_indices] = system.pml_edge_scale
    frozen = getattr(system, "virtual_frozen_edges", None)
    if frozen is not None and len(frozen):
        held = np.ravel_multi_index(np.asarray(frozen).T, (3, *shape))
        data["frozen"] = np.isin(np.ravel_multi_index(edges[:, :4].T, (3, *shape)), held)
    return index, data


def _pack_edges(system, shape, driven=()):
    """Group identical stencils. Return gather maps from the original history arrays."""
    if max(system.edge_count, len(system.state_y), len(system.state_p)) > np.iinfo(np.int32).max:
        raise ValueError("Device surface-impedance records exceed the signed 32-bit index range")
    index, data = _stencils(system, shape)
    # Split off driven rows so a SIMD group needs no per-edge lookup for source
    # increments. The zero tag is replaced by a packed offset after sorting.
    data["start_delta"] = -1
    if len(driven):
        data["start_delta"][driven] = 0
    # data is zero-initialized, including padding. Use a byte key to compare
    # all the coefficients exactly, retaining the original order within a class.
    key = data.view(np.dtype((np.void, data.itemsize))).ravel()
    _, unique, groups, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True
    )
    stencils = data[unique]
    rows = np.argsort(groups, kind="stable").astype(np.int32)
    starts = np.cumsum(counts) - counts
    stencils["start"] = starts
    stencils["size"] = counts
    # Each pair gives 32 lanes their stencil and the first local edge.
    warps = (counts + 31) // 32
    group = np.repeat(np.arange(len(counts)), warps)
    first = np.arange(len(group)) - (np.cumsum(warps) - warps)[group]
    schedule = np.column_stack((group, 32 * first)).astype(np.int32)

    # Within a group, use pole-major storage without padding short runs.
    y_map = np.empty(len(system.state_y), dtype=np.int32)
    p_map = np.empty(len(system.state_p), dtype=np.int32)
    ny, npoles = 0, 0
    for stencil in stencils:
        start, size = int(stencil["start"]), int(stencil["size"])
        original = rows[start : start + size]
        stencil["start_y"] = ny
        stencil["start_p"] = npoles
        for port, order in enumerate(stencil["order"]):
            if order:
                p = system.edge_info[original, 6] + port
                offset = system.port_info[p, 1]
                stop = ny + size * int(order)
                y_map[ny:stop] = (offset + np.arange(order, dtype=np.int32)[:, None]).ravel()
                ny = stop
        poles = int(stencil["poles"])
        if poles:
            offset = system.pole_offsets[original]
            stop = npoles + size * poles
            p_map[npoles:stop] = (offset + np.arange(poles, dtype=np.int32)[:, None]).ravel()
            npoles = stop
    return stencils, schedule, index[rows], rows, y_map[:ny], p_map[:npoles]


def _scratch_rows(stencils, mask, start_field):
    """Index only the selected stencil groups, preserving their device order."""
    if not mask.any():
        return np.empty(0, dtype=np.int32)
    sizes = stencils["size"][mask]
    stencils[start_field][mask] = np.cumsum(sizes) - sizes
    return np.flatnonzero(np.repeat(mask, stencils["size"])).astype(np.int32)


def _split_traces(system, stencils, rows):
    """Build a compact E/H trace table only for rows using a secondary field.

    The physical cell stays in the packed row for ordinary H neighbours.
    Secondary indices vary by lane, so keep them outside the shared stencil.
    """
    split = system.split
    mask = (stencils["component"] == 3) | (stencils["h_component"] == 3).any(axis=1)
    selected = rows[_scratch_rows(stencils, mask, "start_split")]
    edges = system.edge_info[selected]
    traces = np.full((len(selected), 6), -1, dtype=np.int32)
    traces[:, 0] = split.edge_trace[selected]
    for term in range(5):
        valid = edges[:, 5] > term
        traces[valid, term + 1] = split.h_trace[edges[valid, 4] + term]
    return traces
