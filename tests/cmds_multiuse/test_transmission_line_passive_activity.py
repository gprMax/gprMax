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

"""Regression tests: the #transmission_line start/stop window bounds only its
excitation. The line stays present and coupled to the grid before start and
after stop, so it can act as a passive receiver and a zero-amplitude waveform
gives a passive line rather than a disconnected one.
"""

import h5py
import numpy as np

import gprMax

ITERATIONS = 400


def _scene(line_window=None, source=False):
    scene = gprMax.Scene()
    scene.add(gprMax.Discretisation(p1=(1e-3, 1e-3, 1e-3)))
    scene.add(gprMax.TimeWindow(iterations=ITERATIONS))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=5e9, id="src"))
    scene.add(gprMax.Waveform(wave_type="gaussian", amp=0, freq=5e9, id="passive"))
    scene.add(gprMax.Domain(p1=(0.012, 0.012, 0.012)))
    scene.add(gprMax.PMLThickness(thickness=0))
    if source:
        scene.add(
            gprMax.HertzianDipole(
                p1=(0.009, 0.006, 0.006),
                polarisation="z",
                waveform_id="src",
            )
        )
    if line_window is not None:
        kwargs = {}
        if line_window:
            kwargs = {"start": line_window[0], "stop": line_window[1]}
        scene.add(
            gprMax.TransmissionLine(
                p1=(0.006, 0.006, 0.006),
                polarisation="z",
                resistance=50,
                waveform_id="passive",
                **kwargs,
            )
        )
    scene.add(gprMax.Rx(p1=(0.006, 0.006, 0.006), id="probe", outputs=["Ez"]))
    return scene


def _run(scene, tmp_path, label):
    outputfile = tmp_path / label
    gprMax.run(
        scenes=[scene],
        n=1,
        outputfile=outputfile,
        hide_progress_bars=True,
    )
    with h5py.File(str(outputfile) + ".h5", "r") as f:
        result = {
            "iterations": int(f.attrs["Iterations"]),
            "dt": float(f.attrs["dt"]),
            "Ez": f["rxs/rx1/Ez"][:],
        }
        if "tls" in f:
            for name in ("Vinc", "Iinc", "Vtotal", "Itotal"):
                result[name] = f[f"tls/tl1/{name}"][:]
    return result


def test_passive_line_receives_before_start(tmp_path):
    start = 2.5e-10
    delayed = _run(_scene(line_window=(start, 4e-10), source=True), tmp_path, "delayed")
    always = _run(_scene(line_window=(), source=True), tmp_path, "always")

    times = delayed["dt"] * np.arange(delayed["iterations"], dtype=np.float64)
    start_index = int(np.flatnonzero(times >= start)[0])
    assert start_index > 10
    assert np.max(np.abs(delayed["Vtotal"][:start_index])) > 0
    assert np.max(np.abs(delayed["Itotal"][:start_index])) > 0
    np.testing.assert_array_equal(delayed["Vinc"], 0)
    np.testing.assert_array_equal(delayed["Iinc"], 0)

    # The zero-amplitude drive is identical in both runs, so the start time
    # must not change the passive response or the fields at the feed.
    for name in ("Vtotal", "Itotal", "Ez"):
        np.testing.assert_array_equal(delayed[name], always[name])


def test_zero_amplitude_line_acts_as_passive_receiver(tmp_path):
    loaded = _run(_scene(line_window=(), source=True), tmp_path, "loaded")
    reference = _run(_scene(line_window=None, source=True), tmp_path, "reference")

    assert np.max(np.abs(loaded["Vtotal"])) > 0
    assert np.max(np.abs(loaded["Itotal"])) > 0
    np.testing.assert_array_equal(loaded["Vinc"], 0)
    np.testing.assert_array_equal(loaded["Iinc"], 0)
    # The passive line loads its feed edge, so it changes the observed field.
    assert np.max(np.abs(loaded["Ez"] - reference["Ez"])) > 0


def test_zero_amplitude_line_is_silent_without_external_field(tmp_path):
    quiet = _run(_scene(line_window=(), source=False), tmp_path, "quiet")

    for name in ("Vtotal", "Itotal", "Ez"):
        np.testing.assert_array_equal(quiet[name], 0)
