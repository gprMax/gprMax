"""Fit 2D interface profiles from finite rectangular pulse experiments.

The two probe arrays supply normalized quadratic models for upstream and
downstream residuals. Each column is a one-sided derivative of the complete
coupled simulation at geometric storage. Re-run the resulting coefficients
with validate_matching2d and cavity2d to check the nonlinear response.
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import inf
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from scipy.optimize import minimize

import gprMax as g
from gprMax.dgtd import subgrid2d
from gprMax.dgtd.matching2d import _PROFILES, MatchingProfile2D

DX = 0.005
CASES = ("offset", "low", "matched", "axial", "oblique")
MODES = ("TM", "TE")


def scene(mode, er, case, coupled):
    """Separate calibration shots from the 18x18 validation box."""
    model = g.Scene()
    model.add(g.DomainMode(mode=mode))
    domain = (0.38, 0.38, inf)
    model.add(g.Domain(p1=domain))
    model.add(g.Discretisation(p1=(DX,) * 3))
    model.add(g.OMPThreads(n=1))
    model.add(g.TimeWindow(iterations=int(170 * np.sqrt(er))))
    model.add(g.PMLThickness(thickness=8))
    if er > 1:
        model.add(g.Material(id="medium", er=er, mr=1, se=0.01 if case == "offset" else 0, sm=0))
        model.add(g.Box(p1=(0, 0, 0), p2=domain, material_id="medium"))
    freq = (2.5e9 if case == "low" else 4.5e9) / np.sqrt(er)
    if coupled:
        a, b = (0.16, 0.15, 0), (0.22, 0.23, inf)
        insert = g.SubGridDGTD(p1=a, p2=b, interface_matching="broadband")
        if er > 1:
            insert.add(g.Box(p1=a, p2=b, material_id="medium"))
        insert.add(
            g.DGTDMesh(max_frequency=2 * freq, geometry_order=2, match_yee=case == "matched")
        )
        insert.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
        model.add(insert)
    model.add(g.Waveform(wave_type="ricker", amp=1, freq=freq, id="pulse"))
    if case in ("axial", "oblique"):
        params = dict(
            p1=(0.07, 0.07, inf),
            p2=(0.31, 0.31, inf),
            psi=90 if mode == "TM" else 0,
            waveform_id="pulse",
        )
        if case == "axial":
            model.add(g.DiscretePlaneWaveAxial(axis="x", **params))
        else:
            model.add(g.DiscretePlaneWaveAngles(theta=90, phi=30, **params))
    else:
        source = g.HertzianDipole if mode == "TM" else g.MagneticDipole
        y = 0.15 if case == "offset" else 0.19
        model.add(source(p1=(0.085, y, inf), polarisation="z", waveform_id="pulse"))
    for x, y in product((0.125, 0.255), (0.125, 0.15, 0.175, 0.19, 0.205, 0.23, 0.255)):
        model.add(g.Rx(p1=(x, y, inf), outputs=["Ez" if mode == "TM" else "Hz"]))
    return model


def candidate(mode, x, n=4):
    """Use only the normal stiffness present in the selected polarization."""
    rows = np.ones((n, 4))
    rows[0, ::2] = 0.5
    rows[:, [0, 1, 2 if mode == "TM" else 3]] += x[:12].reshape(4, 3)[:n]
    return MatchingProfile2D("broadband" if n == 4 else "compact", rows, weight=x[-1])


def measure(job):
    cache, mode, er, case = job
    path = cache / f"{mode}_{er}_{case}.npz"
    if path.is_file():
        return
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "shot"
        component = "Ez" if mode == "TM" else "Hz"

        def pulse(x):
            override = {} if x is None else {(mode, er): (candidate(mode, x),)}
            with patch.dict(_PROFILES, override):
                g.run(
                    scenes=[scene(mode, er, case, x is not None)],
                    outputfile=output,
                    cpu_precision="double",
                    hide_progress_bars=True,
                    log_level=40,
                )
            with h5py.File(output.with_suffix(".h5")) as data:
                return np.array([data[f"rxs/rx{i}/{component}"][:] for i in range(1, 15)]).reshape(
                    2, -1
                )

        # Keep the mesh identical in the finite differences.
        reader = subgrid2d.read_mesh_2d
        mesh = None

        def read_mesh(*args, **kwargs):
            nonlocal mesh
            if mesh is None:
                mesh = reader(*args, **kwargs)
            return mesh

        with patch.object(subgrid2d, "read_mesh_2d", read_mesh):
            ref = pulse(None)
            base = pulse(np.zeros(13))
            step = 0.001
            jac = np.array([(pulse(x) - base) / step for x in step * np.eye(13)])
            errors = np.concatenate([(base - ref)[None], jac])
            # Keep a Gram matrix per array. Evaluating [1,x]' G [1,x]
            # then gives predicted error power relative to the geometric run.
            gram = np.einsum("ijk,ljk->jil", errors, errors)
            if not np.isfinite(gram).all() or np.any(gram[:, 0, 0] <= 0):
                raise ArithmeticError(f"Invalid calibration response in {path}")
            print(
                path.name,
                np.linalg.norm(base - ref, axis=1) / np.linalg.norm(ref, axis=1),
                flush=True,
            )
            np.savez(path, gram=gram / gram[:, 0, 0, None, None])


def jobs(cache):
    return [
        (cache, mode, er, case)
        for mode, er, case in product(MODES, (1, 4), CASES)
        if er == 1 or case not in ("axial", "oblique")
    ]


def margin(rows, er, mode):
    """Screen the slow Yee block at the tangential band edge.

    The square-cell Courant number is 1/sqrt(2 er), so k = 4/CFL^2.
    The transverse second difference contributes four and each interior
    site has two axial neighbors. Eliminate the homogeneous semi-infinite
    tail using its decaying root, taking the limit at vacuum CFL.
    """
    k = 8 * er
    d = k - 6
    tail = 2 / (d + np.sqrt(d * d - 4))
    c, m, r, b = np.vstack((rows, np.ones(4))).T
    if mode == "TM":
        diag = k * c[1:] - 4 * r[1:] - 1 / m[1:] - 1 / m[:-1]
        off = 1 / m[1:-1]
    else:
        diag = k * m - 4 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]]
        off = 1 / c[1:]
    diag[-1] -= tail
    return np.linalg.eigvalsh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))[0]


def fit(cache, mode, er, n):
    paths = sorted(
        cache / f"{m}_{e}_{case}.npz" for _, m, e, case in jobs(cache) if (m, e) == (mode, er)
    )
    grams = []
    for path in paths:
        with np.load(path) as data:
            grams.append(data["gram"])
    grams = np.stack(grams)

    # Redistribute each mass or stiffness without changing its total.
    def unpack(y):
        v = np.zeros((4, 3))
        v[: n - 1] = y[: 3 * (n - 1)].reshape(-1, 3)
        v[n - 1] = -v.sum(axis=0)
        return np.r_[v.ravel(), y[-1] if n == 4 else 0] * 0.01

    def power(x):
        v = np.r_[1, x]
        return v @ grams @ v

    def objective(y):
        # Reward the worst upstream power reduction (last variable), as
        # well as the mean reduction, and penalize large mass changes.
        x = unpack(y[:-1])
        p = power(x)
        return p[:, 0].mean() + 0.2 * p[:, 1].mean() + 2 * (x @ x) - 0.5 * y[-1]

    def guard(y):
        x = unpack(y[:-1])
        r = candidate(mode, x, n).rows
        p = power(x)
        through_limit = 0.92 if er == 1 else 1.02
        return np.r_[
            1 - y[-1] - p[:, 0],
            through_limit - p[:, 1],
            0.08 - np.abs(x),
            margin(r, er, mode) - 0.04,
        ]

    res = minimize(
        objective,
        np.zeros(3 * (n - 1) + 1 + int(n == 4)),
        method="SLSQP",
        bounds=[(-8, 8)] * (3 * (n - 1)) + [(-5, 5)] * int(n == 4) + [(0, 1)],
        constraints=dict(type="ineq", fun=guard),
        options=dict(ftol=1e-10, maxiter=150),
    )
    if not res.success or guard(res.x).min() < -1e-7:
        raise ArithmeticError(f"Failed {mode} er={er} {n}-row calibration: {res.message}")
    x = np.round(unpack(res.x[:-1]), 7)
    profile = candidate(mode, x, n)
    print(
        mode,
        er,
        profile.name,
        "margin",
        margin(profile.rows, er, mode),
        "ratios",
        np.round(np.sqrt(power(x)), 3),
        flush=True,
    )
    print(np.round(profile.rows, 7).tolist(), "weight", profile.weight, flush=True)
    return profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/dgtd_2d/fit"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--check", action="store_true", help="Compare the fit with the runtime tables"
    )
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure, jobs(args.cache)))
    for mode, er, n in product(MODES, (1, 4), (3, 4)):
        result = fit(args.cache, mode, er, n)
        if args.check:
            active = next(p for p in _PROFILES[mode, er] if p.name == result.name)
            np.testing.assert_allclose(result.rows, active.rows, atol=2e-5, rtol=0)
            np.testing.assert_allclose(result.weight, active.weight, atol=2e-5, rtol=0)
