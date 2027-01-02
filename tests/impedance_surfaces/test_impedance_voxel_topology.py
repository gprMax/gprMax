# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Local topology checks for volumetric surface-impedance geometry."""

from __future__ import annotations

import logging

import numpy as np
import pytest

import gprMax
from gprMax.impedance_traces import sectors


def test_all_volume_contacts_and_sheet_cuts_partition_the_dual_face():
    # Check every local configuration, including the 4-sector intersection.
    for mask in range(16):
        retained = tuple(i for i in range(4) if mask & (1 << i))
        for blocked in range(16):
            groups = sectors(retained, blocked)
            assert sorted(q for group in groups for q in group) == list(retained)
            joins = sum(
                q in retained and (q + 1) % 4 in retained and not blocked & (1 << q)
                for q in range(4)
            )
            assert len(groups) == max(int(bool(retained)), len(retained) - joins)
            for group in groups:
                for q in group:
                    other = (q + 1) % 4
                    if other in retained and not blocked & (1 << q):
                        assert other in group


@pytest.fixture(autouse=True)
def restore_package_logging():
    """Do not leak ``gprMax.run``'s application logger into later tests."""

    yield
    logger = logging.getLogger("gprMax")
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def _scene_with_boxes(boxes) -> gprMax.Scene:
    scene = gprMax.Scene()
    scene.add(gprMax.Domain(p1=(0.030, 0.030, 0.030)))
    scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
    scene.add(gprMax.TimeWindow(iterations=1))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.OMPThreads(1))
    scene.add(
        gprMax.SurfaceImpedance(
            id="wall",
            preset="copper",
            fit_frequency_range=(8e9, 12e9),
            fit_order="auto",
        )
    )
    for lower, upper in boxes:
        scene.add(
            gprMax.Box(
                p1=lower,
                p2=upper,
                material_id="wall",
                averaging="n",
            )
        )
    return scene


@pytest.mark.integration
@pytest.mark.parametrize("contact", ("edge", "vertex", "staircase"))
def test_quarter_cells_and_disconnected_contacts(contact, tmp_path, monkeypatch):
    import gprMax.impedance_surfaces as implementation

    captured = {}
    original = implementation.compile_impedance_surfaces

    def capture(grid):
        system = original(grid)
        captured["system"] = system
        return system

    monkeypatch.setattr(implementation, "compile_impedance_surfaces", capture)
    scene = _scene_with_boxes(
        (
            ((0.010, 0.010, 0.010), (0.016, 0.016, 0.016)),
            ((0.016, 0.013 if contact == "staircase" else 0.016,
              0.016 if contact == "vertex" else 0.010), (0.019, 0.020, 0.020)),
        )
    )
    gprMax.run(
        scenes=[scene],
        outputfile=tmp_path / "staircase",
        geometry_only=True,
        hide_progress_bars=True,
        cpu_precision="double",
    )

    system = captured["system"]
    if contact == "vertex":
        assert system.split is None
        return
    if contact == "edge":
        assert len(system.split.extra_e) == 6
        assert not len(system.split.extra_h)
    reentrant = np.flatnonzero(system.edge_fraction == 0.25)
    assert reentrant.size > 0
    for edge_index in reentrant:
        edge = system.edge_info[edge_index]
        assert edge[5] == 2
        assert edge[7] == 2
        h_slice = slice(edge[4], edge[4] + edge[5])
        port_slice = slice(edge[6], edge[6] + edge[7])
        np.testing.assert_allclose(np.abs(system.h_weight[h_slice]), 0.0005)
        np.testing.assert_allclose(system.port_g[port_slice], -0.0005)
        assert len(set(system.port_normal[port_slice, 0])) == 2
