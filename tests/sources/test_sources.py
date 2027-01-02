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

"""Unit tests for ``gprMax/sources.py``.

Conventions
-----------
* One behaviour per test; descriptive names following
  ``test_<unit>_<context>_<expected>``.
* Closed-form references where possible.
* Known bugs are pinned in dedicated tests with a clear docstring so a
  future fix that flips the assertion is obvious and intentional.

Out of scope (deferred — needs cython kernels + full FDTD grid):
    DiscretePlaneWave.initializeDiscretePlaneWave
    DiscretePlaneWave.grid_init
    DiscretePlaneWave.update_plane_wave_{magnetic,electric,electric_dispersive}
    DiscretePlaneWave.update_{electric,magnetic}_field_1D
    DiscretePlaneWave.getField, apply_TFSF_conditions_{electric,magnetic}
    DiscretePlaneWave._get_pml_parameters
"""

import math
import sys
import types

import numpy as np
import pytest
from scipy.constants import c

from gprMax.cython.plane_wave import getSource
from gprMax.materials import Material
from gprMax.sources import (
    DiscretePlaneWave,
    HertzianDipole,
    MagneticDipole,
    Source,
    TransmissionLine,
    VoltageSource,
    htod_src_arrays,
)
from gprMax.waveforms import Waveform as RuntimeWaveform

# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------


def _make_id_arrays(material_id=0):
    """Build a ``(IDlookup, ID, updatecoeffsE, updatecoeffsH)`` 4-tuple.

    Material ID 0 is used everywhere; ``updatecoeffsE[0, 4] = 1.0`` and
    ``updatecoeffsH[0, 4] = 1.0`` so source-update formulas reduce to
    ``waveform / spatial_volume`` and are trivial to verify by hand.
    """
    IDlookup = {"Ex": 0, "Ey": 1, "Ez": 2, "Hx": 3, "Hy": 4, "Hz": 5}
    ID = np.zeros((6, 4, 4, 4), dtype=np.int32)
    ID[...] = material_id
    updatecoeffsE = np.zeros((1, 5))
    updatecoeffsE[0, 4] = 1.0
    updatecoeffsH = np.zeros((1, 5))
    updatecoeffsH[0, 4] = 1.0
    return IDlookup, ID, updatecoeffsE, updatecoeffsH


def _zero_fields(shape=(4, 4, 4)):
    return [np.zeros(shape) for _ in range(3)]


# ---------------------------------------------------------------------------
# Source — base class
# ---------------------------------------------------------------------------


class TestSourceBase:
    def test_init_defaults(self):
        s = Source()
        assert s.polarisation is None
        assert s.start == 0.0
        assert s.stop == 0.0
        assert s.waveformID is None
        assert s.waveformvalues_wholedt is None
        assert s.waveformvalues_halfdt is None

    def test_coord_arrays_are_zero_int32(self):
        s = Source()
        assert s.coord.dtype == np.int32
        assert s.coordorigin.dtype == np.int32
        assert np.all(s.coord == 0)
        assert np.all(s.coordorigin == 0)

    @pytest.mark.parametrize("axis, idx", [("x", 0), ("y", 1), ("z", 2)])
    def test_coord_property_round_trips(self, axis, idx):
        s = Source()
        setattr(s, f"{axis}coord", 7)
        assert s.coord[idx] == 7
        assert getattr(s, f"{axis}coord") == 7

    @pytest.mark.parametrize("axis, idx", [("x", 0), ("y", 1), ("z", 2)])
    def test_coordorigin_property_round_trips(self, axis, idx):
        s = Source()
        setattr(s, f"{axis}coordorigin", 3)
        assert s.coordorigin[idx] == 3
        assert getattr(s, f"{axis}coordorigin") == 3


# ---------------------------------------------------------------------------
# VoltageSource
# ---------------------------------------------------------------------------


def _make_voltage_source(*, polarisation, resistance, waveformID="wf"):
    src = VoltageSource()
    src.ID = "vs"
    src.polarisation = polarisation
    src.resistance = resistance
    src.waveformID = waveformID
    return src


class TestVoltageSourceInit:
    def test_inherits_source_defaults(self):
        s = VoltageSource()
        assert s.polarisation is None
        assert s.resistance is None


class TestVoltageSourceCalculateWaveformValues:
    @pytest.mark.parametrize("resistance", [0, 50])
    def test_populates_only_required_lattice_inside_window(
        self, fake_grid, make_constant_waveform, resistance
    ):
        w = make_constant_waveform(ID="wf", value=2.5)
        G = fake_grid(iterations=10, dt=1e-12, waveforms=[w])
        src = _make_voltage_source(polarisation="x", resistance=resistance)
        src.start = 0.0
        src.stop = G.timewindow

        src.calculate_waveform_values(G)

        # All in-window values equal the constant waveform value (2.5).
        # _ConstantWaveform returns 2.5 for any t >= 0.
        values = src.waveformvalues_wholedt if resistance == 0 else src.waveformvalues_halfdt
        unused = src.waveformvalues_halfdt if resistance == 0 else src.waveformvalues_wholedt
        np.testing.assert_array_equal(values[:-1], 2.5)
        assert values[-1] == (0 if resistance else 2.5)
        assert unused is None
        # Shape is iterations + 1 (so the solver can index past the last step).
        assert values.shape == (G.iterations + 1,)

    def test_zero_outside_window(self, fake_grid, make_constant_waveform):
        w = make_constant_waveform(value=1.0)
        G = fake_grid(iterations=10, dt=1.0, waveforms=[w])
        src = _make_voltage_source(polarisation="x", resistance=50.0)
        # The half-step samples at 3.5, 4.5 and 5.5 lie inside the gate.
        src.start = 3.0
        src.stop = 6.0

        src.calculate_waveform_values(G)

        # Outside window: zero. Inside: 1.0.
        for it in range(G.iterations + 1):
            t = G.dt * (it + 0.5)
            expected = 1.0 if src.start <= t <= src.stop else 0.0
            assert src.waveformvalues_halfdt[it] == expected

    def test_reuses_precomputed_values_from_matching_source(
        self, fake_grid, make_constant_waveform
    ):
        """Per ``sources.py:131-138``: if another source in
        ``G.voltagesources`` has the same ``waveformID`` and the default
        ``start=0``/``stop=timewindow`` window, its precomputed arrays
        are reused (identity-equal numpy view).
        """
        w = make_constant_waveform(value=3.0)
        existing = _make_voltage_source(polarisation="x", resistance=50.0)
        existing.start = 0
        G = fake_grid(iterations=10, dt=1.0, waveforms=[w], voltagesources=[existing])
        existing.stop = G.timewindow
        existing.calculate_waveform_values(G)
        sentinel_half = existing.waveformvalues_halfdt
        sentinel_whole = existing.waveformvalues_wholedt

        new = _make_voltage_source(polarisation="y", resistance=10.0)
        new.start = 0
        new.stop = G.timewindow
        new.calculate_waveform_values(G)

        assert new.waveformvalues_halfdt is sentinel_half
        assert new.waveformvalues_wholedt is sentinel_whole


class TestVoltageSourceUpdateElectric:
    @pytest.mark.parametrize(
        "polarisation, field_idx, d_other",
        [("x", 0, ("dy", "dz")), ("y", 1, ("dx", "dz")), ("z", 2, ("dx", "dy"))],
    )
    def test_resistive_decrements_E_by_documented_formula(
        self, fake_grid, polarisation, field_idx, d_other
    ):
        """Per ``sources.py:179-205`` resistive case:
            E -= coeff * waveform[it] / (R * d_a * d_b)
        with ``coeff = updatecoeffsE[material, 4]``.
        """
        IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        G = fake_grid(dt=1.0, dx=1.0, dy=1.0, dz=1.0, iterations=5, IDlookup=IDlookup, ID=ID)
        Ex, Ey, Ez = _zero_fields()

        src = _make_voltage_source(polarisation=polarisation, resistance=2.0)
        src.start = 0.0
        src.stop = G.timewindow
        src.xcoord = src.ycoord = src.zcoord = 1
        src.waveformvalues_halfdt = np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
        src.waveformvalues_wholedt = np.zeros(6)

        src.update_electric(1, updatecoeffsE, ID, Ex, Ey, Ez, G)

        target = [Ex, Ey, Ez][field_idx]
        # coeff=1, waveform=4, R=2, d_a=d_b=1 → 1*4/(2*1*1) = 2.0; field decrements.
        assert target[1, 1, 1] == pytest.approx(-2.0)

    @pytest.mark.parametrize(
        "polarisation, field_idx, d_along",
        [("x", 0, "dx"), ("y", 1, "dy"), ("z", 2, "dz")],
    )
    def test_hard_source_overwrites_E_with_negated_waveform(
        self, fake_grid, polarisation, field_idx, d_along
    ):
        """Per ``sources.py:187`` hard-source case (``resistance == 0``):
        E[i,j,k] = -waveform_wholedt[it + 1] / d_along
        """
        IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        G = fake_grid(dt=1.0, dx=2.0, dy=2.0, dz=2.0, iterations=5, IDlookup=IDlookup, ID=ID)
        Ex, Ey, Ez = _zero_fields()

        src = _make_voltage_source(polarisation=polarisation, resistance=0)
        src.start = 0.0
        src.stop = G.timewindow
        src.xcoord = src.ycoord = src.zcoord = 1
        src.waveformvalues_halfdt = np.zeros(6)
        src.waveformvalues_wholedt = np.array([0.0, 7.0, 3.0, 0.0, 0.0, 0.0])

        # Seed the cell with a known value to confirm the assignment is a
        # *replacement*, not a decrement.
        target = [Ex, Ey, Ez][field_idx]
        target[1, 1, 1] = 999.0

        src.update_electric(1, updatecoeffsE, ID, Ex, Ey, Ez, G)

        # -1 * 3 / 2 = -1.5
        assert target[1, 1, 1] == pytest.approx(-1.5)

    def test_outside_window_is_noop(self, fake_grid):
        IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        G = fake_grid(dt=1.0, iterations=5, IDlookup=IDlookup, ID=ID)
        Ex, Ey, Ez = _zero_fields()

        src = _make_voltage_source(polarisation="x", resistance=0)
        src.start = 2.0
        src.stop = 3.0
        src.xcoord = src.ycoord = src.zcoord = 1
        src.waveformvalues_halfdt = np.zeros(6)
        src.waveformvalues_wholedt = np.full(6, 5.0)

        src.update_electric(0, updatecoeffsE, ID, Ex, Ey, Ez, G)

        assert Ex[1, 1, 1] == 0.0


class TestVoltageSourceCreateMaterial:
    def test_resistance_zero_returns_without_modifying_grid(self, fake_grid):
        IDlookup, ID, _, _ = _make_id_arrays()
        material = Material(0, "free_space")
        G = fake_grid(IDlookup=IDlookup, ID=ID, materials=[material])

        src = _make_voltage_source(polarisation="x", resistance=0)
        src.ID = "vs"
        src.xcoord = src.ycoord = src.zcoord = 1
        src.create_material(G)

        assert len(G.materials) == 1
        assert G.materials[0] is material

    @pytest.mark.parametrize(
        "polarisation, conductivity_factor",
        [
            ("x", lambda dx, dy, dz, R: dx / (R * dy * dz)),
            ("y", lambda dx, dy, dz, R: dy / (R * dx * dz)),
            ("z", lambda dx, dy, dz, R: dz / (R * dx * dy)),
        ],
    )
    def test_resistive_appends_new_material_with_added_conductivity(
        self, fake_grid, polarisation, conductivity_factor
    ):
        IDlookup, ID, _, _ = _make_id_arrays()
        base = Material(0, "free_space")
        base.se = 0.01
        G = fake_grid(
            dx=0.001,
            dy=0.002,
            dz=0.003,
            IDlookup=IDlookup,
            ID=ID,
            materials=[base],
        )

        src = _make_voltage_source(polarisation=polarisation, resistance=50.0)
        src.ID = "vs"
        src.xcoord = src.ycoord = src.zcoord = 1
        src.create_material(G)

        assert len(G.materials) == 2
        new_mat = G.materials[1]
        assert new_mat.ID == "free_space+vs"
        assert new_mat.averagable is False
        expected_se = 0.01 + conductivity_factor(G.dx, G.dy, G.dz, src.resistance)
        assert new_mat.se == pytest.approx(expected_se)
        # The grid's ID lookup at this cell now points at the new material.
        assert G.ID[IDlookup[f"E{polarisation}"], 1, 1, 1] == new_mat.numID


# ---------------------------------------------------------------------------
# HertzianDipole
# ---------------------------------------------------------------------------


def _make_hertzian(*, polarisation, dl=1.0, waveformID="wf"):
    src = HertzianDipole()
    src.ID = "hd"
    src.polarisation = polarisation
    src.dl = dl
    src.waveformID = waveformID
    return src


class TestHertzianDipoleInit:
    def test_dl_default_is_zero(self):
        assert HertzianDipole().dl == 0.0


class TestHertzianDipoleCalculateWaveformValues:
    def test_only_halfdt_array_populated(self, fake_grid, make_constant_waveform):
        w = make_constant_waveform(value=2.0)
        G = fake_grid(iterations=5, dt=1.0, waveforms=[w])
        src = _make_hertzian(polarisation="z")
        src.start = 0.0
        src.stop = G.timewindow

        src.calculate_waveform_values(G)

        assert src.waveformvalues_halfdt is not None
        assert src.waveformvalues_wholedt is None  # never set
        np.testing.assert_array_equal(src.waveformvalues_halfdt[:-1], 2.0)
        assert src.waveformvalues_halfdt[-1] == 0


class TestNonWaveformExcitationPassthrough:
    def test_object_without_validate_is_sampled_unchanged(self, fake_grid):
        class BandpassLike:
            ID = "wf"

            @staticmethod
            def calculate_value(time, dt):
                return 1.0

        G = fake_grid(iterations=5, dt=1.0, waveforms=[BandpassLike()])
        src = _make_hertzian(polarisation="z")
        src.start = 0.0
        src.stop = G.timewindow

        src.calculate_waveform_values(G)

        np.testing.assert_array_equal(src.waveformvalues_halfdt[:-1], 1.0)
        assert src.waveformvalues_halfdt[-1] == 0


class TestHertzianDipoleUpdateElectric:
    @pytest.mark.parametrize(
        "polarisation, field_idx",
        [("x", 0), ("y", 1), ("z", 2)],
    )
    def test_decrements_E_by_documented_formula(self, fake_grid, polarisation, field_idx):
        """Per ``sources.py:303-325``:
        E -= coeff * waveform * dl / (dx*dy*dz)
        """
        IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        G = fake_grid(dt=1.0, dx=1.0, dy=1.0, dz=1.0, iterations=5, IDlookup=IDlookup, ID=ID)
        Ex, Ey, Ez = _zero_fields()

        src = _make_hertzian(polarisation=polarisation, dl=2.0)
        src.start = 0.0
        src.stop = G.timewindow
        src.xcoord = src.ycoord = src.zcoord = 1
        src.waveformvalues_halfdt = np.array([0.0, 3.0, 0.0, 0.0, 0.0, 0.0])

        src.update_electric(1, updatecoeffsE, ID, Ex, Ey, Ez, G)

        target = [Ex, Ey, Ez][field_idx]
        # coeff=1, waveform=3, dl=2, volume=1 → 6.0 decrement
        assert target[1, 1, 1] == pytest.approx(-6.0)


# ---------------------------------------------------------------------------
# MagneticDipole
# ---------------------------------------------------------------------------


def _make_magnetic(*, polarisation, waveformID="wf"):
    src = MagneticDipole()
    src.ID = "md"
    src.polarisation = polarisation
    src.waveformID = waveformID
    return src


class TestMagneticDipoleCalculateWaveformValues:
    def test_only_wholedt_array_populated(self, fake_grid, make_constant_waveform):
        w = make_constant_waveform(value=1.5)
        G = fake_grid(iterations=5, dt=1.0, waveforms=[w])
        src = _make_magnetic(polarisation="y")
        src.start = 0.0
        src.stop = G.timewindow

        src.calculate_waveform_values(G)

        assert src.waveformvalues_wholedt is not None
        assert src.waveformvalues_halfdt is None
        assert np.all(src.waveformvalues_wholedt == 1.5)


class TestMagneticDipoleUpdateMagnetic:
    @pytest.mark.parametrize(
        "polarisation, field_idx",
        [("x", 0), ("y", 1), ("z", 2)],
    )
    def test_decrements_H_by_documented_formula(self, fake_grid, polarisation, field_idx):
        """Per ``sources.py:382-401``:
        H -= coeff * waveform / (dx*dy*dz)
        """
        IDlookup, ID, _, updatecoeffsH = _make_id_arrays()
        G = fake_grid(dt=1.0, dx=1.0, dy=1.0, dz=1.0, iterations=5, IDlookup=IDlookup, ID=ID)
        Hx, Hy, Hz = _zero_fields()

        src = _make_magnetic(polarisation=polarisation)
        src.start = 0.0
        src.stop = G.timewindow
        src.xcoord = src.ycoord = src.zcoord = 1
        src.waveformvalues_wholedt = np.array([0.0, 7.0, 0.0, 0.0, 0.0, 0.0])

        src.update_magnetic(1, updatecoeffsH, ID, Hx, Hy, Hz, G)

        target = [Hx, Hy, Hz][field_idx]
        assert target[1, 1, 1] == pytest.approx(-7.0)


# ---------------------------------------------------------------------------
# htod_src_arrays — pinned bugs
# ---------------------------------------------------------------------------


class _FakeGpuArrayModule:
    """Stand-in for ``pycuda.gpuarray`` that returns the input numpy array
    untouched. Lets tests inspect what would have been shipped to the GPU.
    """

    @staticmethod
    def to_gpu(arr):
        return arr


class TestHtodSrcArraysBackendValidation:
    """Verify backend validation in ``htod_src_arrays`` rejects non-accelerators before allocation."""

    @pytest.mark.parametrize("solver", ["cpu", "unknown_solver", None])
    def test_rejects_unsupported_solver_before_allocation(self, monkeypatch, solver):
        from gprMax import config

        config.sim_config.general["solver"] = solver

        def _fail_zeros(*args, **kwargs):
            pytest.fail("np.zeros was called; validation must occur before array allocation")

        monkeypatch.setattr(np, "zeros", _fail_zeros)
        with pytest.raises(ValueError, match=f"Unknown device solver {solver!r} for source arrays"):
            htod_src_arrays([], None)


class TestHtodSrcArraysVoltageSourceDeadCodeBug:
    """Pin the dead-code override at ``sources.py:448-449``.

    Even when ``resistance == 0`` (hard source), the unconditional
    overwrite after the if/else makes ``srcwaves`` end up as
    ``waveformvalues_halfdt`` instead of the intended
    ``waveformvalues_wholedt``. When the source is fixed (the two
    redundant lines deleted), this test must flip its assertion.
    """

    def test_hard_voltage_source_srcwaves_currently_uses_halfdt(self, fake_grid, monkeypatch):
        from gprMax import config

        # The autouse source_config fixture already gives us a fresh dict;
        # mutate it in place to flip the solver to "cuda" for this test.
        config.sim_config.general["solver"] = "cuda"

        # Inject a fake pycuda.gpuarray that just returns its input.
        fake_pycuda = types.ModuleType("pycuda")
        fake_gpuarray = _FakeGpuArrayModule()
        fake_pycuda.gpuarray = fake_gpuarray
        monkeypatch.setitem(sys.modules, "pycuda", fake_pycuda)
        monkeypatch.setitem(sys.modules, "pycuda.gpuarray", fake_gpuarray)

        G = fake_grid(iterations=2)

        # Hard source: resistance == 0.
        src = _make_voltage_source(polarisation="x", resistance=0)
        src.xcoord = src.ycoord = src.zcoord = 0
        # Distinguishable arrays so we can tell which one was shipped.
        src.waveformvalues_halfdt = np.array([1.0, 2.0, 3.0])
        src.waveformvalues_wholedt = np.array([10.0, 20.0, 30.0])

        _, _, srcwaves = htod_src_arrays([src], G)

        # Upstream fixed: hard source now correctly ships wholedt values.
        assert np.array_equal(srcwaves[0], src.waveformvalues_wholedt)


# ---------------------------------------------------------------------------
# TransmissionLine
# ---------------------------------------------------------------------------


class TestTransmissionLineInit:
    def test_dl_equals_sqrt3_c_dt(self):
        tl = TransmissionLine(iterations=100, dt=1e-12)
        assert tl.dl == pytest.approx(math.sqrt(3) * c * 1e-12)

    def test_nl_equals_round_two_thirds_iterations(self):
        tl = TransmissionLine(iterations=1000, dt=1e-12)
        # round_value(0.667 * 1000) → 667
        assert tl.nl == 667

    def test_voltage_and_current_arrays_sized_nl(self):
        tl = TransmissionLine(iterations=100, dt=1e-12)
        assert tl.voltage.shape == (tl.nl,)
        assert tl.current.shape == (tl.nl,)

    def test_incident_arrays_sized_iterations_plus_one(self):
        tl = TransmissionLine(iterations=100, dt=1e-12)
        assert tl.Vinc.shape == (101,)
        assert tl.Iinc.shape == (101,)
        assert tl.Vtotal.shape == (101,)
        assert tl.Itotal.shape == (101,)

    def test_default_positions(self):
        tl = TransmissionLine(iterations=100, dt=1e-12)
        assert tl.srcpos == 5
        assert tl.antpos == 10
        assert tl.abcv0 == 0 and tl.abcv1 == 0


class TestTransmissionLineCalculateWaveformValues:
    def test_populates_both_arrays(self, fake_grid, make_constant_waveform):
        w = make_constant_waveform(value=1.0)
        G = fake_grid(iterations=5, dt=1.0, waveforms=[w])
        tl = TransmissionLine(iterations=5, dt=1.0)
        tl.waveformID = "wf"
        tl.start = 0.0
        tl.stop = G.timewindow

        tl.calculate_waveform_values(G)

        assert np.all(tl.waveformvalues_wholedt == 1.0)
        np.testing.assert_array_equal(tl.waveformvalues_halfdt[:-1], 1.0)
        assert tl.waveformvalues_halfdt[-1] == 0

    def test_drive_is_zero_outside_start_stop_window(self, fake_grid, make_constant_waveform):
        w = make_constant_waveform(value=1.0)
        G = fake_grid(iterations=10, dt=1.0, waveforms=[w])
        tl = TransmissionLine(iterations=10, dt=1.0)
        tl.waveformID = "wf"
        tl.start = 3.0
        tl.stop = 6.0

        tl.calculate_waveform_values(G)

        # The gate includes t=6, but the half-step at index 6 samples t=6.5.
        whole = np.zeros(11)
        whole[3:7] = 1.0
        half = np.zeros(11)
        half[3:6] = 1.0
        np.testing.assert_array_equal(tl.waveformvalues_wholedt, whole)
        np.testing.assert_array_equal(tl.waveformvalues_halfdt, half)


class TestTransmissionLineUpdateABC:
    def test_abc_coefficient_matches_closed_form(self, fake_grid):
        """``h = (c*dt - dl) / (c*dt + dl)``. Set voltage[0]=0, voltage[1]=v
        and prior abcv0/abcv1 to known values; after ``update_abc`` we have
        ``voltage[0] = h*(voltage[1] - abcv0) + abcv1``.
        """
        dt = 1e-12
        tl = TransmissionLine(iterations=20, dt=dt)
        tl.voltage[0] = 0.0
        tl.voltage[1] = 1.0
        tl.abcv0 = 0.5
        tl.abcv1 = 0.25
        G = fake_grid(dt=dt)

        h_expected = (c * dt - tl.dl) / (c * dt + tl.dl)
        expected_v0 = h_expected * (tl.voltage[1] - 0.5) + 0.25

        tl.update_abc(G)

        assert tl.voltage[0] == pytest.approx(expected_v0)
        # abcv0/abcv1 advance to the previous voltage[0]/voltage[1].
        assert tl.abcv0 == pytest.approx(expected_v0)
        assert tl.abcv1 == 1.0


class TestTransmissionLineCalculateIncidentVI:
    def test_shortens_nl_to_antpos_plus_one(self, fake_grid, make_constant_waveform):
        dt = 1e-12
        tl = TransmissionLine(iterations=50, dt=dt)
        tl.resistance = 50.0
        tl.waveformID = "wf"
        tl.start = 0.0
        w = make_constant_waveform(value=0.0)
        G = fake_grid(iterations=50, dt=dt, waveforms=[w])
        tl.stop = G.timewindow
        tl.calculate_waveform_values(G)

        tl.calculate_incident_V_I(G)

        assert tl.nl == tl.antpos + 1

    def test_internal_line_too_short_for_antenna_raises(self, fake_grid, make_constant_waveform):
        """A time window that yields 10 or fewer internal cells cannot place
        the injector and antenna; fail before indexing past the arrays."""
        dt = 1e-12
        tl = TransmissionLine(iterations=10, dt=dt)
        tl.resistance = 50.0
        tl.waveformID = "wf"
        tl.start = 0.0
        w = make_constant_waveform(value=0.0)
        G = fake_grid(iterations=10, dt=dt, waveforms=[w])
        tl.stop = G.timewindow
        tl.calculate_waveform_values(G)

        with pytest.raises(ValueError, match="increase the model time window"):
            tl.calculate_incident_V_I(G)


class TestTransmissionLineUpdateElectric:
    @pytest.mark.parametrize(
        "polarisation, field_idx, d_along",
        [("x", 0, "dx"), ("y", 1, "dy"), ("z", 2, "dz")],
    )
    def test_sets_E_from_voltage(self, fake_grid, polarisation, field_idx, d_along):
        dt = 1e-12
        tl = TransmissionLine(iterations=20, dt=dt)
        tl.resistance = 50.0
        tl.polarisation = polarisation
        tl.xcoord = tl.ycoord = tl.zcoord = 1
        tl.start = 0.0
        tl.stop = 100.0
        # Pre-load voltage and current arrays so update_voltage runs
        # deterministically; the new E should be -voltage[antpos]/d.
        tl.voltage[tl.antpos] = 0.4
        tl.waveformvalues_wholedt = np.zeros(21)
        tl.waveformvalues_halfdt = np.zeros(21)
        IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        G = fake_grid(dt=dt, dx=1.0, dy=1.0, dz=1.0, IDlookup=IDlookup, ID=ID)
        Ex, Ey, Ez = _zero_fields()

        tl.update_electric(0, updatecoeffsE, ID, Ex, Ey, Ez, G)

        # update_voltage runs first; with zero waveform & zero current it
        # only applies the resistance*c*dt/dl correction (zero diff → no
        # change). voltage[antpos] stays 0.4.
        target = [Ex, Ey, Ez][field_idx]
        assert target[1, 1, 1] == pytest.approx(-0.4)


class TestTransmissionLineUpdateMagnetic:
    @pytest.mark.parametrize(
        "polarisation, calc_method, expected_current",
        [
            ("x", "calculate_Ix", 0.7),
            ("y", "calculate_Iy", 0.3),
            ("z", "calculate_Iz", -0.5),
        ],
    )
    def test_pulls_current_from_grid_calculate_I(
        self, fake_grid, polarisation, calc_method, expected_current
    ):
        dt = 1e-12
        tl = TransmissionLine(iterations=20, dt=dt)
        tl.resistance = 50.0
        tl.polarisation = polarisation
        tl.xcoord = tl.ycoord = tl.zcoord = 1
        tl.start = 0.0
        tl.stop = 100.0
        tl.waveformvalues_halfdt = np.zeros(21)
        IDlookup, ID, _, updatecoeffsH = _make_id_arrays()
        G = fake_grid(dt=dt, dx=1.0, dy=1.0, dz=1.0, IDlookup=IDlookup, ID=ID)
        # Stub the calculate_I* methods on the fake grid.
        setattr(G, calc_method, lambda i, j, k: expected_current)
        Hx, Hy, Hz = _zero_fields()

        tl.update_magnetic(0, updatecoeffsH, ID, Hx, Hy, Hz, G)

        assert tl.current[tl.antpos] == pytest.approx(expected_current)


# ---------------------------------------------------------------------------
# DiscretePlaneWave
# ---------------------------------------------------------------------------


class TestDiscretePlaneWaveInit:
    def test_m_array_shape_and_dtype(self):
        dpw = DiscretePlaneWave(G=None)
        assert dpw.m.shape == (4,)
        assert dpw.m.dtype == np.int32

    def test_origin_array_shape_and_zero_default(self):
        dpw = DiscretePlaneWave(G=None)
        assert dpw.origin.shape == (3,)
        assert dpw.origin.dtype == np.int32
        assert np.all(dpw.origin == 0)

    def test_projections_array_is_float64_length_6(self):
        dpw = DiscretePlaneWave(G=None)
        assert dpw.projections.shape == (6,)
        assert dpw.projections.dtype == np.float64

    def test_default_scalar_fields(self):
        dpw = DiscretePlaneWave(G=None)  # __init__ does not use G
        assert dpw.materialID is None  # upstream made material optional
        assert dpw.pml_cells is None  # resolved from the precision at set-up
        assert dpw.termination_options == {}
        assert dpw.buffercells_axial == 5
        assert dpw.axial == 0
        assert dpw.speed == c

    def test_unsatisfiable_tolerance_raises_value_error(self, fake_grid):
        """Raise a clear error when no direction meets the tolerance."""
        dpw = DiscretePlaneWave(G=None)
        dpw.theta = 45.0
        dpw.phi = 23.0
        dpw.max_angle_diff = 1e-9
        with pytest.raises(ValueError, match="max_angle_diff"):
            dpw.initializeDiscretePlaneWave(fake_grid())


class TestFindDpwIntegersOptimized:
    """``find_dpw_integers_optimized`` is pure math: given a propagation
    direction (theta, phi) and grid spacing, return the smallest integer
    vector (m_x, m_y, m_z) whose physical direction matches within the
    tolerance.

    These tests exercise the axial cases (where the answer is exact) and
    one non-axial case where the answer is non-trivial.
    """

    def _solve(self, dpw, theta_deg, phi_deg, tol_deg=0.5, ds=(1.0, 1.0, 1.0)):
        return dpw.find_dpw_integers_optimized(theta_deg, phi_deg, ds, tol_deg)

    def test_propagation_along_plus_x_axis(self):
        """theta=90°, phi=0° points along +x. m_vec should be ±(1, 0, 0)
        for a uniform grid.
        """
        dpw = DiscretePlaneWave(G=None)
        m_vec, _, _, total_err = self._solve(dpw, theta_deg=90.0, phi_deg=0.0)
        assert m_vec is not None
        # Magnitudes (1, 0, 0); sign chosen by the algorithm.
        assert np.abs(m_vec).tolist() == [1, 0, 0]
        assert total_err == pytest.approx(0.0, abs=1e-6)

    def test_propagation_along_plus_z_axis(self):
        """theta=0° points along +z."""
        dpw = DiscretePlaneWave(G=None)
        m_vec, _, _, total_err = self._solve(dpw, theta_deg=0.0, phi_deg=0.0)
        assert m_vec is not None
        assert np.abs(m_vec).tolist() == [0, 0, 1]
        assert total_err == pytest.approx(0.0, abs=1e-6)

    def test_negative_tolerance_returns_none(self):
        """A negative tolerance is unsatisfiable (errors are always >= 0),
        so the function should return ``None`` with NaN angles/errors
        instead of inventing a wrong answer. Tests the empty-candidate
        guard at ``sources.py:2095-2097``.
        """
        dpw = DiscretePlaneWave(G=None)
        m_vec, angles, errs, total_err = self._solve(
            dpw, theta_deg=37.0, phi_deg=23.0, tol_deg=-1.0
        )
        assert m_vec is None
        assert math.isnan(angles[0]) and math.isnan(angles[1])
        assert math.isnan(errs[0]) and math.isnan(errs[1])
        assert math.isnan(total_err)

    def test_no_solution_does_not_print_to_stdout(self, capsys):
        """Do not print a warning directly to stdout."""
        dpw = DiscretePlaneWave(G=None)
        m_vec, _, _, _ = self._solve(dpw, theta_deg=37.0, phi_deg=23.0, tol_deg=-1.0)
        assert m_vec is None
        assert "No DPW solution" not in capsys.readouterr().out

    def test_oblique_uniform_grid_produces_small_integers(self):
        """45/45 oblique on a uniform grid should resolve to a small
        integer triple within a 1° tolerance.
        """
        dpw = DiscretePlaneWave(G=None)
        m_vec, _, _, total_err = self._solve(dpw, theta_deg=45.0, phi_deg=45.0, tol_deg=1.0)
        assert m_vec is not None
        assert max(abs(int(x)) for x in m_vec) < 10
        assert total_err <= 1.0


class TestDpwCalculateWaveformValuesNonCython:
    """The non-cython fallback path of
    ``DiscretePlaneWave.calculate_waveform_values`` is testable directly.
    """

    def _ready_dpw(self, *, freq=1e9):
        dpw = DiscretePlaneWave(G=None)
        # The non-cython path reads only `self.m[3]`, `self.ds`, `self.speed`,
        # `self.start`, `self.stop`, `self.waveform`, and `G.dt`/`G.iterations`.
        # Use the smallest m-vector that drives the loop bodies once.
        dpw.m = np.array([1, 1, 1, 1], dtype=np.int32)
        dpw.ds = 1.0
        dpw.speed = c
        dpw.start = 0.0
        dpw.stop = 1.0
        return dpw

    def test_array_shapes(self, fake_grid, make_constant_waveform):
        dpw = self._ready_dpw()
        dpw.waveform = make_constant_waveform(value=0.5)
        G = fake_grid(iterations=3, dt=1.0)

        dpw.calculate_waveform_values(G, cythonize=False)

        # Shape is (iterations + 1, 3, m[3])
        assert dpw.waveformvalues_wholedt.shape == (4, 3, 1)
        assert dpw.waveformvalues_halfdt.shape == (4, 3, 1)

    def test_zero_outside_window(self, fake_grid, make_constant_waveform):
        dpw = self._ready_dpw()
        # Window is t in [0, 1]; with dt=10, iteration 1 → t≈10 which is
        # outside the window, so both arrays should remain zero there.
        dpw.start = 0.0
        dpw.stop = 0.5
        dpw.waveform = make_constant_waveform(value=7.0)
        G = fake_grid(iterations=2, dt=10.0)

        dpw.calculate_waveform_values(G, cythonize=False)

        # iteration=1 → time1 ≈ 15 - offset; always > 0.5 → zero.
        assert np.all(dpw.waveformvalues_halfdt[1] == 0)
        assert np.all(dpw.waveformvalues_wholedt[1] == 0)


class TestDpwWaveformPrecomputation:
    def test_whole_step_uses_own_component_half_cell_offset(self, fake_grid):
        class TimeWaveform:
            type = "user"
            freq = 1.0

            @staticmethod
            def validate():
                """Mirror Waveform.validate(); fixed parameters are pre-validated."""

            @staticmethod
            def calculate_value(time, dt):
                return time

        dpw = DiscretePlaneWave(G=None)
        dpw.m = np.array([2, 10, 10, 10], dtype=np.int32)
        dpw.ds = 1.0
        dpw.speed = 1.0
        dpw.start = 0.0
        dpw.stop = 1e9
        dpw.waveform = TimeWaveform()

        G = fake_grid(iterations=1, dt=100.0)
        dpw.calculate_waveform_values(G, cythonize=False)

        # Ex is collocated half an x-projection cell from the auxiliary-grid
        # origin: 100 - |m_x|/2 = 99, not 98 (a full-cell offset) and not
        # 90 (the transverse Hy/Hz staggering).
        assert dpw.waveformvalues_wholedt[1, 0, 0] == pytest.approx(99.0)

    def test_cython_and_reference_histories_match_including_amplitude(self, fake_grid):
        waveform = RuntimeWaveform()
        waveform.ID = "pulse"
        waveform.type = "gaussian"
        waveform.freq = 1e9
        waveform.amp = 2.5

        dpw = DiscretePlaneWave(G=None)
        dpw.m = np.array([1, 2, 3, 3], dtype=np.int32)
        dpw.ds = 1e-4
        dpw.speed = c
        dpw.start = 0.0
        dpw.stop = 20e-12
        dpw.waveform = waveform
        grid = fake_grid(iterations=12, dt=1e-12)

        dpw.calculate_waveform_values(grid, cythonize=False)
        expected_whole = dpw.waveformvalues_wholedt.copy()
        expected_half = dpw.waveformvalues_halfdt.copy()
        dpw.calculate_waveform_values(grid, cythonize=True)

        np.testing.assert_allclose(dpw.waveformvalues_wholedt, expected_whole, rtol=1e-13)
        np.testing.assert_allclose(dpw.waveformvalues_halfdt, expected_half, rtol=1e-13)


class TestDpwInitializeFields1D:
    """The pure-Python 1D field initialisation fallbacks are testable
    directly and must mirror the Cython ``initializeMagneticFields`` /
    ``initializeElectricFields`` behaviour (plane_wave.pyx).
    """

    def _ready_dpw(self, make_waveform):
        dpw = DiscretePlaneWave(G=None)
        # A negative m component (any theta > 90 degrees produces one) plus
        # six distinct projections, so neither a signed transverse offset nor
        # a wrong projection slice can pass unnoticed.
        dpw.m = np.array([-1, 2, 3, 3], dtype=np.int32)
        dpw.source_offsets_e = (1, 0, 0)
        dpw.source_offsets_h = (0, 1, 1)
        dpw.ds = 1e-4
        dpw.speed = c
        dpw.start = 0.0
        dpw.stop = 20e-12
        # amp of 1.0 keeps parity exact: the precomputed histories include
        # the waveform amplitude while the on-the-fly getSource path does not.
        dpw.waveform = make_waveform("gaussian", freq=1e9, amp=1.0)
        dpw.projections = np.arange(1.0, 7.0)
        return dpw

    def test_magnetic_nonprecompute_matches_precomputed_history(self, fake_grid, make_waveform):
        dpw = self._ready_dpw(make_waveform)
        G = fake_grid(iterations=12, dt=1e-12)
        dpw.calculate_waveform_values(G, cythonize=False)

        dpw.H_fields = np.zeros((3, dpw.m[3] + 1))
        dpw.initialize_magnetic_fields_1D(G, 5, precompute=False)

        expected = dpw.projections[3:6, None] * dpw.waveformvalues_halfdt[5]
        for axis, first in enumerate(dpw.source_offsets_h):
            np.testing.assert_allclose(
                dpw.H_fields[axis, first : first + dpw.m[3]], expected[axis], rtol=1e-12
            )

    def test_electric_nonprecompute_matches_precomputed_history(self, fake_grid, make_waveform):
        dpw = self._ready_dpw(make_waveform)
        G = fake_grid(iterations=12, dt=1e-12)
        dpw.calculate_waveform_values(G, cythonize=False)

        dpw.E_fields = np.zeros((3, dpw.m[3] + 1))
        dpw.initialize_electric_fields_1D(G, 5, precompute=False)

        expected = dpw.projections[0:3, None] * dpw.waveformvalues_wholedt[6]
        for axis, first in enumerate(dpw.source_offsets_e):
            np.testing.assert_allclose(
                dpw.E_fields[axis, first : first + dpw.m[3]], expected[axis], rtol=1e-12
            )

    def test_magnetic_nonprecompute_respects_start_window(self, fake_grid, make_waveform):
        dpw = self._ready_dpw(make_waveform)
        dpw.start = 2.5e-12
        G = fake_grid(iterations=12, dt=1e-12)

        # Before the window: (0 + 0.5) * dt < start, so nothing is sourced.
        dpw.H_fields = np.zeros((3, dpw.m[3] + 1))
        dpw.initialize_magnetic_fields_1D(G, 0, precompute=False)
        assert np.all(dpw.H_fields == 0)

        # Inside the window the evaluation time is shifted by the start.
        iteration = 5
        dpw.H_fields = np.zeros((3, dpw.m[3] + 1))
        dpw.initialize_magnetic_fields_1D(G, iteration, precompute=False)
        for dimension in range(3):
            for r in range(dpw.m[3]):
                time = (
                    (iteration + 0.5) * G.dt
                    - (
                        r
                        + (abs(dpw.m[(dimension + 1) % 3]) + abs(dpw.m[(dimension + 2) % 3])) * 0.5
                    )
                    * dpw.ds
                    / dpw.speed
                    - dpw.start
                )
                expected = dpw.projections[dimension + 3] * getSource(
                    time,
                    dpw.waveform.freq,
                    dpw.waveform.type.encode("UTF-8"),
                    G.dt,
                )
                first = dpw.source_offsets_h[dimension]
                assert dpw.H_fields[dimension, first + r] == pytest.approx(expected)


pytestmark = pytest.mark.unit

@pytest.mark.parametrize("kind", ["voltage", "dipole", "line"])
def test_generator_gates_on_its_physical_sample_clock(fake_grid, make_constant_waveform, kind):
    dt = 1e-12
    grid = fake_grid(iterations=48, dt=dt, waveforms=[make_constant_waveform(value=2.)])
    if kind == "line":
        source = TransmissionLine(iterations=48, dt=dt)
        source.resistance, source.waveformID, source.polarisation = 50., "wf", "z"
    elif kind == "dipole":
        source = _make_hertzian(polarisation="z")
    else:
        source = _make_voltage_source(polarisation="z", resistance=50.)
    source.start, source.stop = 1.4 * dt, 1.6 * dt
    source.calculate_waveform_values(grid)
    np.testing.assert_array_equal(np.flatnonzero(source.waveformvalues_halfdt), [1])
    if kind == "line":
        np.testing.assert_array_equal(source.waveformvalues_wholedt, 0)
        source.calculate_incident_V_I(grid)
        grid.calculate_Iz = lambda *xyz: 0.
        fields = _zero_fields()
        for i in range(20):
            source.update_magnetic(i, None, None, *fields, grid)
            source.update_electric(i, None, None, *fields, grid)
        assert source.voltage[source.antpos] != 0
    else:
        grid.IDlookup, ID, updatecoeffsE, _ = _make_id_arrays()
        fields = _zero_fields()
        source.update_electric(1, updatecoeffsE, ID, *fields, grid)
        assert fields[2][0, 0, 0] != 0
