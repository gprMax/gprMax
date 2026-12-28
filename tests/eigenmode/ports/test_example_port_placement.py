"""Matched port placement in the eight numbered eigenmode examples."""

from importlib import import_module

import numpy as np
import pytest

import gprMax
from gprMax.model import Model


@pytest.mark.parametrize(
    "example, port_count",
    [
        ("example_1_straight_waveguide.straight_waveguide", 2),
        ("example_2_curved_waveguide.curved_waveguide", 2),
        ("example_3_antenna_and_farfield.horn_antenna", 1),
        ("example_4_complete_s_matrix.complete_s_matrix", 2),
        ("example_5_phased_array.phased_array", 4),
        ("example_6_near_cutoff.near_cutoff", 2),
        ("example_7_auto_degenerate_te11.auto_degenerate_te11", 2),
        ("example_8_C2v_square_anisotropic_crossing.auto_mode_crossing", 2),
    ],
)
def test_matched_ports_at_guide_ends(tmp_path, monkeypatch, example, port_count):
    scene = import_module(f"examples.features.eigenmode_ports.{example}").build_scene()
    if isinstance(scene, tuple):
        scene, _study = scene

    # Scene creation has rasterised the real geometry. Resolve the snapped
    # apertures here, before Model.build would solve modes and write plots.
    grids = []

    def capture_geometry(model):
        model.G._resolve_eigenmode_planes()
        grids.append(model.G)

    monkeypatch.setattr(Model, "build", capture_geometry)
    gprMax.run(
        scenes=[scene],
        geometry_only=True,
        outputfile=tmp_path / "guide",
        hide_progress_bars=True,
        log_level=40,
    )
    (grid,) = grids
    air = next(m.numID for m in grid.materials if m.ID == "free_space")
    solid = grid.solid != air
    pml = grid.pmls["thickness"]
    for axis, name in enumerate("xyz"):
        slabs = np.moveaxis(solid, axis, 0)
        assert not slabs[: pml[name + "0"]].any()
        assert not slabs[len(slabs) - pml[name + "max"] :].any()

    ports = [*grid.eigenmodesources, *grid.eigenmodereceivers]
    assert len(ports) == port_count
    for port in ports:
        assert grid.virtual_waveguide_specs[port.port_index].matched
        assert port.requested_anchor_policy == "auto"
        assert port.tracking == "auto"
        assert port.tracking_config.midpoint_refinement

        # Include the first wall cell around each aperture so a hollow PEC
        # feed is visible. Check each array element independently.
        window = [slice(None)] * 3
        for axis, lo, hi in zip(port.transverse_axes, port.transverse_start, port.transverse_stop):
            window[axis] = slice(max(0, lo - 1), hi + 1)
        guide = np.moveaxis(solid[tuple(window)], port.normal_axis, 0)
        occupied = np.flatnonzero(guide.any(axis=(1, 2)))
        assert occupied.size
        end = occupied[0] if port.direction == "+" else occupied[-1] + 1
        assert port.plane_index == end
