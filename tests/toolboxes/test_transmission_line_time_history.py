"""Native TL allocation endpoints are not physical plotted/exported samples."""

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.trace_time import read_time_history

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("component", ["Vinc", "Iinc", "Vtotal", "Itotal"])
@pytest.mark.parametrize("native_axis", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
def test_native_tl_histories_use_owning_grid_iterations(tmp_path, component, native_axis, extra):
    with h5py.File(tmp_path / "tl.h5", "w") as f:
        f.attrs.update(Iterations=12, dt=0.3)
        fine = f.create_group("subgrids/fine")
        fine.attrs.update(Iterations=36, dt=0.1)
        group = fine.create_group("tls/tl1")
        offset = -0.05 if component.startswith("I") else 0.0
        if native_axis:
            name = "time_current" if component.startswith("I") else "time_voltage"
            group[name] = offset + np.arange(36) * 0.1
        group[component] = np.arange(36 + extra)
        history = read_time_history(group[component])
        np.testing.assert_array_equal(history.samples, np.arange(36))
        np.testing.assert_allclose(history.time, offset + np.arange(36) * 0.1)


def test_bad_tl_length_is_not_silently_truncated(tmp_path):
    with h5py.File(tmp_path / "bad.h5", "w") as f:
        f.attrs.update(Iterations=5, dt=0.1)
        group = f.create_group("tls/tl1")
        group["Vinc"] = np.zeros(7)
        with pytest.raises(ValueError, match="Invalid physical transmission-line history length"):
            read_time_history(group["Vinc"])


def test_merged_tl_matrices_are_never_trimmed(tmp_path):
    with h5py.File(tmp_path / "merged.h5", "w") as f:
        f.attrs.update(Iterations=5, dt=0.1)
        group = f.create_group("tls/tl1")
        group["Vinc"] = np.zeros((6, 3))
        assert read_time_history(group["Vinc"], allow_matrix=True).samples.shape == (6, 3)


@pytest.mark.parametrize(
    "path,component,axis",
    [("tls/tl1", "Vinc", "time_voltage"), ("frills/frill1", "Itot", "time")],
)
@pytest.mark.parametrize("kind", ["scalar", "group", "null"])
def test_invalid_time_axis_without_iterations_reports_dataset(
    tmp_path, path, component, axis, kind
):
    with h5py.File(tmp_path / "bad_axis.h5", "w") as f:
        f.attrs["dt"] = 0.1
        group = f.create_group(path)
        group[component] = np.arange(4)
        if kind == "scalar":
            group[axis] = 0.0
        elif kind == "group":
            group.create_group(axis)
        else:
            group.create_dataset(axis, dtype="f8")

        with pytest.raises(
            ValueError, match=rf"Invalid time axis /{path}/{axis} for /{path}/{component}"
        ):
            read_time_history(group[component])


def test_voltage_axis_supplies_length_and_offset_without_iterations(tmp_path):
    with h5py.File(tmp_path / "tl.h5", "w") as f:
        f.attrs["dt"] = 0.1
        group = f.create_group("tls/tl1")
        group["Vinc"] = [2.0, 4.0, 6.0, 99.0]
        group["time_voltage"] = [0.05, 0.15, 0.25]

        history = read_time_history(group["Vinc"])

        np.testing.assert_array_equal(history.samples, [2.0, 4.0, 6.0])
        np.testing.assert_allclose(history.time, group["time_voltage"][:])
