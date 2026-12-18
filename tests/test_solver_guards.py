# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Unit tests for Solver divergence guard and energy-decay early stopping."""

from types import SimpleNamespace

import numpy as np
import pytest

import gprMax.config as config
from gprMax.solvers import Solver


class _DummyUpdates:
    def __init__(self, grid, *, on_step=None):
        self.grid = grid
        self._on_step = on_step
        self.finalised = False
        self.steps = 0

    def __getattr__(self, name):
        if name.startswith(("update_", "store_", "observe_")):
            if name == "update_electric_b" and self._on_step is not None:
                return lambda *a, **kw: self._step()
            return lambda *a, **kw: None
        raise AttributeError(name)

    def _step(self):
        self._on_step(self.steps, self.grid)
        self.steps += 1

    def time_start(self):
        pass

    def finalise(self):
        self.finalised = True

    def calculate_solve_time(self):
        return 0.01


def _make_solver(monkeypatch, updates, *, abort=False, decay_db=None, interval=1):
    args = SimpleNamespace(
        abort_on_divergence=abort,
        stop_on_decay_db=decay_db,
        check_interval=interval,
    )
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(get_model_config=lambda: SimpleNamespace(args=args)),
    )
    solver = object.__new__(Solver)
    solver.updates = updates
    return solver


def test_solver_aborts_on_nan_divergence(monkeypatch):
    grid = SimpleNamespace(
        Ex=np.zeros((2, 2, 2)),
        Ey=np.zeros((2, 2, 2)),
        Ez=np.zeros((2, 2, 2)),
        Hx=np.zeros((2, 2, 2)),
        Hy=np.zeros((2, 2, 2)),
        Hz=np.zeros((2, 2, 2)),
    )

    def blow_up(step, g):
        if step == 2:
            g.Ez[0, 0, 0] = np.nan

    updates = _DummyUpdates(grid, on_step=blow_up)
    solver = _make_solver(monkeypatch, updates, abort=True, interval=1)

    with pytest.raises(RuntimeError, match="Simulation diverged .* iteration 2"):
        solver._solve(range(10))

    assert updates.finalised is True
    assert updates.steps == 3


def test_solver_stops_early_on_energy_decay(monkeypatch):
    grid = SimpleNamespace(
        Ex=np.zeros((2, 2, 2)),
        Ey=np.zeros((2, 2, 2)),
        Ez=np.zeros((2, 2, 2)),
        Hx=np.zeros((2, 2, 2)),
        Hy=np.zeros((2, 2, 2)),
        Hz=np.zeros((2, 2, 2)),
    )

    def decay(step, g):
        if step == 0:
            g.Ez.fill(1.0)
        elif step >= 3:
            g.Ez.fill(1e-4)

    updates = _DummyUpdates(grid, on_step=decay)
    solver = _make_solver(monkeypatch, updates, decay_db=40.0, interval=1)

    solver._solve(range(20))

    assert updates.finalised is True
    assert updates.steps == 4


def test_solver_rejects_invalid_guard_parameters(monkeypatch):
    grid = SimpleNamespace()
    updates = _DummyUpdates(grid)

    solver_bad_interval = _make_solver(monkeypatch, updates, abort=True, interval=0)
    with pytest.raises(ValueError, match="check_interval must be >= 1"):
        solver_bad_interval._solve(range(5))

    solver_bad_db = _make_solver(monkeypatch, updates, decay_db=0.0, interval=1)
    with pytest.raises(ValueError, match="stop_on_decay_db must be > 0"):
        solver_bad_db._solve(range(5))
