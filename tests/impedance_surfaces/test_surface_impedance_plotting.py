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

"""Fit-plot lifecycle tests for microwave surface impedances."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from gprMax import config
from gprMax.surface_impedance_plotting import (
    plot_good_conductor_surface_impedance_fit,
    surface_impedance_fit_plot_path,
)
from gprMax.surface_impedance_presets import good_conductor_surface_impedance
from gprMax.user_objects.cmds_multiuse import SurfaceImpedance
from testing.validation.impedance_surface._wall_waveguide_common import (
    validation_cache_stem,
)


@pytest.mark.parametrize(
    "geometry_only,plot_fit,expected",
    (
        (True, False, True),
        (True, True, True),
        (False, False, False),
        (False, True, True),
    ),
)
def test_fit_plot_policy(monkeypatch, tmp_path, geometry_only, plot_fit, expected):
    output_stem = tmp_path / "model"
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(geometry_only=geometry_only))
    monkeypatch.setattr(
        config,
        "get_model_config",
        lambda: SimpleNamespace(output_file_path=output_stem),
    )
    grid = SimpleNamespace(surface_impedance_models={}, materials=[])
    surface = SurfaceImpedance(
        id="copper_wall",
        preset="copper",
        fit_frequency_range=(8e9, 12e9),
        plot_fit=plot_fit,
    )

    surface.build(grid)

    path = surface_impedance_fit_plot_path(output_stem, surface.ID)
    assert path.exists() is expected
    if expected:
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert path.stat().st_size > 10_000


def test_exact_resistance_has_no_fit_plot(monkeypatch, tmp_path):
    output_stem = tmp_path / "model"
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(geometry_only=True))
    monkeypatch.setattr(
        config,
        "get_model_config",
        lambda: SimpleNamespace(output_file_path=output_stem),
    )
    grid = SimpleNamespace(surface_impedance_models={}, materials=[])
    surface = SurfaceImpedance(id="resistive_wall", resistance=50)

    surface.build(grid)

    assert not surface_impedance_fit_plot_path(output_stem, surface.ID).exists()


def test_fit_plot_path_sanitises_model_id_without_losing_identity(tmp_path):
    path = surface_impedance_fit_plot_path(tmp_path / "model", "wall:section 1")
    assert path.parent == tmp_path
    assert "wall_section_1_" in path.name
    assert path.suffix == ".png"


def test_fit_plot_paths_distinguish_case_only_ids_on_windows(tmp_path):
    lower = surface_impedance_fit_plot_path(tmp_path / "model", "wall")
    upper = surface_impedance_fit_plot_path(tmp_path / "model", "WALL")

    assert lower.name.casefold() != upper.name.casefold()


def test_validation_cache_stem_covers_values_not_dictionary_order():
    first = validation_cache_stem(
        "wall",
        {"band": np.asarray((80e9, 100e9)), "time_window": np.float64(380e-12)},
    )
    equivalent = validation_cache_stem(
        "wall",
        {"time_window": 380e-12, "band": [80e9, 100e9]},
    )
    changed = validation_cache_stem(
        "wall",
        {"band": [80e9, 101e9], "time_window": 380e-12},
    )

    assert first == equivalent
    assert first != changed


def _fake_good_conductor_model():
    return SimpleNamespace(
        ID="copper_wall",
        fit_fmin_hz=8e9,
        fit_fmax_hz=12e9,
        impedance=lambda frequencies: good_conductor_surface_impedance(frequencies, 5.8e7),
    )


@pytest.mark.unit
@pytest.mark.parametrize("exists", [False, True])
def test_fit_plot_preserves_destination_and_clears_figure_on_failure(tmp_path, monkeypatch, exists):
    dest = tmp_path / "fit.png"
    sentinel = b"existing_fit_plot"
    if exists:
        dest.write_bytes(sentinel)
    captured = {}

    def failing_savefig(self, fname, *args, **kwargs):
        captured["figure"] = self
        Path(fname).write_bytes(b"corrupted_partial")
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)

    with pytest.raises(OSError, match="disk full"):
        plot_good_conductor_surface_impedance_fit(
            model=_fake_good_conductor_model(),
            conductivity_s_per_m=5.8e7,
            target_label="copper preset",
            output_path=dest,
            requested_order="auto",
            selected_pole_count=4,
            fit_tolerance=1e-2,
            sample_count=32,
        )

    assert captured["figure"].axes == []
    if exists:
        assert dest.read_bytes() == sentinel
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob(f".{dest.name}.*"))


@pytest.mark.unit
def test_fit_plot_handles_extensionless_and_symlink_outputs(tmp_path):
    model = _fake_good_conductor_model()
    extensionless = tmp_path / "fit_plot"
    result = plot_good_conductor_surface_impedance_fit(
        model=model,
        conductivity_s_per_m=5.8e7,
        target_label="copper preset",
        output_path=extensionless,
        requested_order="auto",
        selected_pole_count=4,
        fit_tolerance=1e-2,
        sample_count=32,
    )
    assert result == tmp_path / "fit_plot.png"
    assert result.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    target_noext = tmp_path / "target_image"
    target_noext.write_bytes(b"stale")
    link = tmp_path / "link.png"
    try:
        link.symlink_to(target_noext)
    except OSError as error:
        pytest.skip(f"Filesystem does not permit symlink: {error}")

    returned = plot_good_conductor_surface_impedance_fit(
        model=model,
        conductivity_s_per_m=5.8e7,
        target_label="copper preset",
        output_path=link,
        requested_order="auto",
        selected_pole_count=4,
        fit_tolerance=1e-2,
        sample_count=32,
    )
    assert returned == link
    assert link.is_symlink()
    assert target_noext.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    upper = tmp_path / "nested" / "FIT.PNG"
    upper_returned = plot_good_conductor_surface_impedance_fit(
        model=model,
        conductivity_s_per_m=5.8e7,
        target_label="copper preset",
        output_path=str(upper),
        requested_order="auto",
        selected_pole_count=4,
        fit_tolerance=1e-2,
        sample_count=32,
    )
    assert upper_returned == upper
    assert upper.name == "FIT.PNG"
    assert upper.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
