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

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gprMax.eigenmode_field_output import write_eigenmode_fields

pytestmark = pytest.mark.unit


def _make_grid(*, bad_h_shape=False):
    nu, nv = 2, 3
    e_mode = tuple(np.ones((nu, nv), dtype=np.complex128) for _ in range(3))
    h_shape = (nu + 5, nv + 5) if bad_h_shape else (nu, nv)
    h_mode = tuple(np.full(h_shape, 0.5, dtype=np.complex128) for _ in range(3))
    owner = SimpleNamespace(
        transverse_axes=(0, 1),
        transverse_start=(0, 0),
        transverse_stop=(nu, nv),
        normal_axis=2,
        direction="+",
        plane_index=4,
        requested_anchor_policy="auto",
        resolved_anchor_policy="center",
        tracking="auto",
        verification="strict",
    )
    monitor = SimpleNamespace(
        port_index=1,
        output_id="port1",
        owner=owner,
        anchor_frequencies=np.array([1.0e9]),
        mode_indices=np.array([1]),
        anchor_neff=np.array([1.2 - 0.0j]),
        anchor_mode_valid=np.array([[True]]),
        anchor_mode_reference_valid=np.array([[True]]),
        anchor_mode_propagating=np.array([[True]]),
        anchor_balanced_power=np.array([[True]]),
        anchor_operator_neff=None,
        mode_anchor_policies=["center"],
        anchor_e=[[e_mode]],
        anchor_h=[[h_mode]],
    )
    return SimpleNamespace(dl=(1e-3, 1e-3, 1e-3), eigenmodeports=[monitor])


def test_write_eigenmode_fields_writes_valid_hdf5_and_updates_symlink(tmp_path):
    grid = _make_grid()
    direct = tmp_path / "direct.modes.h5"
    assert write_eigenmode_fields(direct, grid) == direct
    with h5py.File(direct, "r") as output:
        assert output.attrs["schema"] == "gprmax-eigenmode-fields"
        assert output["ports/1/fields/Ex/values"].shape == (1, 1, 2, 3)

    target = tmp_path / "target.modes.h5"
    target.write_bytes(b"stale")
    link = tmp_path / "link.modes.h5"
    try:
        link.symlink_to(target)
    except OSError as error:
        pytest.skip(f"Filesystem does not permit symlink: {error}")

    assert write_eigenmode_fields(link, grid) == link
    assert link.is_symlink()
    with h5py.File(target, "r") as output:
        assert output.attrs["schema"] == "gprmax-eigenmode-fields"
        assert output["ports/1/fields/Hz/values"].shape == (1, 1, 2, 3)
    assert not list(tmp_path.glob(".target.modes.h5.*"))


def test_write_eigenmode_fields_preserves_destination_on_midwrite_staggering_error(tmp_path):
    grid = _make_grid(bad_h_shape=True)
    dest = tmp_path / "port.modes.h5"
    sentinel = b"existing_modes_h5"
    dest.write_bytes(sentinel)

    with pytest.raises(ValueError, match="Unexpected transverse modal staggering"):
        write_eigenmode_fields(dest, grid)

    assert dest.read_bytes() == sentinel
    assert not list(tmp_path.glob(".port.modes.h5.*"))


@pytest.mark.parametrize("exists", [False, True])
def test_write_eigenmode_fields_preserves_destination_on_hdf5_write_failure(tmp_path, monkeypatch, exists):
    grid = _make_grid()
    dest = tmp_path / "port.modes.h5"
    sentinel = b"existing_modes_h5"
    if exists:
        dest.write_bytes(sentinel)

    def failing_create_dataset(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(h5py.Group, "create_dataset", failing_create_dataset)

    with pytest.raises(OSError, match="disk full"):
        write_eigenmode_fields(dest, grid)

    if exists:
        assert dest.read_bytes() == sentinel
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob(".port.modes.h5.*"))


def test_write_eigenmode_fields_creates_resolved_symlink_parent_directory(tmp_path):
    grid = _make_grid()
    nested_target = tmp_path / "nested" / "sub" / "target.modes.h5"
    link = tmp_path / "port.modes.h5"
    try:
        link.symlink_to(nested_target)
    except OSError as error:
        pytest.skip(f"Filesystem does not permit symlink: {error}")

    assert write_eigenmode_fields(link, grid) == link
    assert nested_target.is_file()
