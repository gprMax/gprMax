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

"""Regression tests: the #transmission_line excitation stop must remove only
the drive. The line, its absorbing boundary, and the antenna coupling have to
keep advancing to the end of the run, so the recorded terminal voltage and
current stay physical after the excitation window closes.
"""

import h5py
import numpy as np
import pytest

import gprMax

ITERATIONS = 400


def _scene(stop=None):
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.TimeWindow(iterations=ITERATIONS))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="w"))
    scene.add(gprMax.Domain(p1=(0.012, 0.012, 0.012)))
    scene.add(gprMax.PMLThickness(thickness=0))
    if stop is None:
        scene.add(
            gprMax.TransmissionLine(
                p1=(0.006, 0.006, 0.006),
                polarisation="z",
                resistance=50,
                waveform_id="w",
            )
        )
    else:
        scene.add(
            gprMax.TransmissionLine(
                p1=(0.006, 0.006, 0.006),
                polarisation="z",
                resistance=50,
                waveform_id="w",
                start=0.0,
                stop=stop,
            )
        )
    scene.add(gprMax.Rx(p1=(0.009, 0.006, 0.006), id="probe", outputs=["Ez"]))
    return scene


def _solve(scene, tmp_path, label):
    outputfile = tmp_path / label
    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=outputfile,
        hide_progress_bars=True,
    )
    with h5py.File(str(outputfile) + ".h5", "r") as f:
        return {
            "iterations": int(f.attrs["Iterations"]),
            "dt": float(f.attrs["dt"]),
            "Vtotal": f["tls/tl1/Vtotal"][:],
            "Itotal": f["tls/tl1/Itotal"][:],
            "Ez": f["rxs/rx1/Ez"][:],
        }


def _last_in_window(iterations, dt, stop):
    times = dt * np.arange(iterations, dtype=np.float64)
    return int(np.flatnonzero(times <= stop)[-1])


def test_transmission_line_keeps_advancing_after_excitation_stop(tmp_path):
    stop = 2e-10
    early = _solve(_scene(stop), tmp_path, "tl_early_stop")
    control = _solve(_scene(), tmp_path, "tl_full_window")

    assert early["iterations"] == ITERATIONS
    stop_index = _last_in_window(early["iterations"], early["dt"], stop)
    # The final array slot is never written during the run.
    tail = slice(stop_index + 1, early["iterations"])

    for name in ("Vtotal", "Itotal"):
        early_tail = early[name][tail]
        control_tail = control[name][tail]
        assert early_tail.size > 10
        assert np.ptp(early_tail) > 0
        assert np.count_nonzero(early_tail != early_tail[0]) > 0.1 * early_tail.size
        assert np.ptp(control_tail) > 0
        np.testing.assert_array_equal(
            early[name][: stop_index + 1], control[name][: stop_index + 1]
        )


def test_transmission_line_stop_windows_the_feed_not_the_fields(tmp_path):
    stop = 1e-10
    first = _solve(_scene(stop), tmp_path, "tl_windowed_a")
    second = _solve(_scene(stop), tmp_path, "tl_windowed_b")
    control = _solve(_scene(), tmp_path, "tl_windowed_control")

    np.testing.assert_array_equal(first["Ez"], second["Ez"])
    stop_index = _last_in_window(first["iterations"], first["dt"], stop)
    prefix = slice(0, stop_index + 1)
    np.testing.assert_array_equal(first["Ez"][prefix], control["Ez"][prefix])
    post_stop = slice(stop_index + 1, first["iterations"])
    assert np.any(first["Ez"][post_stop] != control["Ez"][post_stop])
    for name in ("Vtotal", "Itotal"):
        np.testing.assert_array_equal(first[name][prefix], control[name][prefix])
        assert np.any(first[name][post_stop] != control[name][post_stop])
