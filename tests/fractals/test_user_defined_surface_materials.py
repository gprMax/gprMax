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

"""End-to-end tests for user-defined ``water`` and ``grass`` materials.

``#add_surface_water`` and ``#add_grass`` use the model's own material when one
named ``water`` or ``grass`` exists. That material may be a plain ``#material``
with no dispersion, or carry its own Debye pole. Each model is built through
``gprMax.run`` and the material stamped into the geometry is read back from a
``GeometryObjectsWrite`` file.
"""

import h5py
import numpy as np
import pytest

import gprMax

DL = 1e-3
N = 20
TOP = 10


def _scene(name, objects_file, er=30, tau=None):
    """Fractal box with either surface water or grass on its upper face."""
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(DL, DL, DL)))
    scene.add(gprMax.Domain(p1=(N * DL, N * DL, N * DL)))
    scene.add(gprMax.PMLThickness(thickness=0))
    scene.add(gprMax.TimeWindow(iterations=2))
    scene.add(gprMax.Material(er=4, se=0, mr=1, sm=0, id="soil"))
    if er is not None:
        scene.add(gprMax.Material(er=er, se=0.5, mr=1, sm=0, id=name))
    if tau is not None:
        scene.add(gprMax.AddDebyeDispersion(poles=1, er_delta=[5], tau=[tau], material_ids=[name]))
    scene.add(
        gprMax.FractalBox(
            p1=(0, 0, 0),
            p2=(N * DL, N * DL, TOP * DL),
            frac_dim=1.5,
            weighting=(1, 1, 1),
            n_materials=1,
            mixing_model_id="soil",
            id="box",
            seed=1,
        )
    )
    face = {"p1": (0, 0, TOP * DL), "p2": (N * DL, N * DL, TOP * DL), "fractal_box_id": "box"}
    if name == "water":
        limits = (5 * DL, 14 * DL)
        scene.add(
            gprMax.AddSurfaceRoughness(
                frac_dim=1.5, weighting=(1, 1), limits=limits, seed=1, **face
            )
        )
        scene.add(gprMax.AddSurfaceWater(depth=TOP * DL, **face))
    else:
        limits = (12 * DL, 18 * DL)
        scene.add(gprMax.AddGrass(frac_dim=1.5, limits=limits, n_blades=10, seed=1, **face))
    scene.add(
        gprMax.GeometryObjectsWrite(
            p1=(0, 0, 0), p2=(N * DL, N * DL, N * DL), filename=str(objects_file)
        )
    )
    return scene


def _cells(tmp_path, tag, name, **kwargs):
    """Build one model and return a mask of the cells holding ``name``."""
    objects_file = tmp_path / f"{tag}_objects"
    gprMax.run(
        scenes=[_scene(name, objects_file, **kwargs)],
        n=1,
        geometry_only=True,
        outputfile=tmp_path / f"{tag}.h5",
        hide_progress_bars=True,
    )
    with h5py.File(objects_file.with_suffix(".h5"), "r") as f:
        keys = [key.decode() for key in f["material_keys"][()]]
        numID = next(i for i, key in enumerate(keys) if key.endswith(f"_{name}"))
        return f["data"][()] == numID


@pytest.mark.parametrize("name", ["water", "grass"])
def test_a_material_without_dispersion_fills_the_builtin_cells(tmp_path, name):
    builtin = _cells(tmp_path, "builtin", name, er=None)
    plain = _cells(tmp_path, "plain", name)
    assert builtin.any()
    np.testing.assert_array_equal(plain, builtin)


@pytest.mark.parametrize("name", ["water", "grass"])
def test_a_resolvable_debye_material_is_still_accepted(tmp_path, name):
    assert _cells(tmp_path, "debye", name, tau=1e-11).any()


@pytest.mark.parametrize("name", ["water", "grass"])
def test_an_unresolved_relaxation_time_is_still_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="relaxation time required to model"):
        _cells(tmp_path, "fast", name, tau=1e-13)
