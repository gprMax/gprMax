"""PEC cavities and oblique wave packets on conforming mixed-order triangles."""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.hp import configure
from gprMax.dgtd.lts import dyadic_strides
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry


def build(x, y, family, degrees, method, *, policy=None, pilot=None, objects=()):
    """Unit epsilon and mu, with an automatic policy or two explicit degree zones."""
    u, v = np.meshgrid(x, y)
    ids = np.arange(u.size).reshape(u.shape)
    a, b, c, d = (i.ravel() for i in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    tri = np.vstack((np.c_[a, b, c], np.c_[c, b, d]))
    border = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    mesh = SimpleNamespace(
        points=np.c_[u.ravel(), v.ravel()],
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=np.c_[border, np.roll(border, -1)],
        edge_group=["pec"] * len(border),
        tri_group=["free_space"] * len(tri),
    )
    if degrees[0] != degrees[1]:
        if policy is not None:
            raise ValueError("Use equal ceilings with an automatic hp policy")
        policy = _DegreePolicy(orders=lambda r: np.where(r[:, 0] < x[len(x) // 2], *degrees))
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=max(degrees),
        courant=0.5 if method == "rk4" else 0.25,
        time_integrator=method,
        lts_levels=3,
        mode=mode2d_geometry("2D " + family + "z"),
        bounds=((x[0], y[0], 0), (x[-1], y[-1], np.inf)),
        hp_refinement=policy,
    )
    op = DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0)
    configure(op, objects, pilot=pilot)
    return Evolution2D(op, np.zeros_like(op.uv))


def sample(op, initial):
    """Use identical nodal initial data on the incident side for each reference pair."""
    if op.hp is None:
        return initial(op.uv).ravel()
    values = np.empty((op.hp.offsets[-1], 3))
    for degree in np.unique(op.hp.orders):
        ids = np.flatnonzero(op.hp.orders == degree)
        nodes = Simplex(int(degree), 2).nodes
        index = op.hp.offsets[ids, None] + np.arange(len(nodes))
        values[index] = initial(nodes @ op.xyz[ids])
    return values.ravel()


def advance(system, initial, steps, dt, strides, threads):
    ticks = max(strides) if strides is not None else 1
    plan = SimpleNamespace(dt=dt, ticks=int(ticks), strides=strides)
    stepper = PlanarStepper(OpenMP(threads), system, (), plan)
    stepper.state[:] = sample(system.op, initial)
    energy = system.op.energy(stepper.fields())
    for section in range(4):
        for _ in range(steps // (4 * int(ticks))):
            stepper.step()
        if section == 0:
            quarter = stepper.fields().copy()
    return quarter, stepper.fields(), energy


def cavity_modes(family, xy, mode=(1, 1)):
    """Exact nodal fields at time zero and a quarter period in a PEC square."""
    m, n = mode
    x, y = np.pi * xy.transpose(2, 0, 1)
    x, y = m * x, n * y
    z = np.zeros_like(x)
    sincos = np.sin(x) * np.cos(y)
    cossin = np.cos(x) * np.sin(y)
    if family == "TM":
        a = [np.sin(x) * np.sin(y), z, z]
        b = [z, -n * sincos, m * cossin]
    else:
        a = [z, z, np.cos(x) * np.cos(y)]
        b = [-n * cossin, m * sincos, z]
    return np.stack(a, axis=-1), np.stack(b, axis=-1) / np.hypot(m, n)


def cavity(n, family, method, threads, *, high_order=False):
    """Follow the fundamental mode for one period, checking both dt and dt/2."""
    s = np.linspace(0, 1, n + 1)
    plans = ((4, 4), (5, 5), (6, 6), (4, 6), (6, 4)) if high_order else ((2, 2), (2, 3), (3, 3))
    for degrees in plans:
        system = build(0.2 * s + 0.8 * s**2, s, family, degrees, method)
        op = system.op
        period = np.sqrt(2)
        ticks = 4 if method == "lts-ab3" else 1
        steps = 4 * ticks * int(np.ceil(period / (4 * ticks * op.dt_limit)))
        strides = None if method == "rk4" else dyadic_strides(op.dt_limits, period / steps, ticks)
        bary, weight = quadrature(2, 18 if high_order else 12)
        evaluation = op.ref.basis(bary)
        weights = 2 * op.mass.sum(axis=(1, 2))[:, None, None] * weight[:, None]
        a, b = cavity_modes(family, bary @ op.xyz)

        def inner(u, v):
            return np.sum(weights * u * v)

        for mult in (1, 2):
            count = mult * steps
            dt = period / count
            quarter, end, energy = advance(
                system, lambda xy: cavity_modes(family, xy)[0], count, dt, strides, threads
            )
            error, final = evaluation @ quarter - b, evaluation @ end
            field = np.sqrt(inner(error, error) / inner(b, b))
            frequency = np.arctan2(inner(final, b), inner(final, a)) / (2 * np.pi)
            yield dict(
                mode=family,
                method=method,
                n=n,
                left=degrees[0],
                right=degrees[1],
                dofs=system.size,
                nnz=system.matrix.nnz,
                steps=count,
                dt=dt,
                max_stride=int(np.max(strides)) if strides is not None else 1,
                quarter_l2=field,
                relative_frequency_shift=frequency,
                energy_ratio=op.energy(end) / energy,
            )


def packet(family, xy):
    """A PEC channel mode with a Gaussian spread of forward-going oblique waves."""
    x, y = xy.transpose(2, 0, 1)
    ky = 4 * np.pi
    k0 = ky / np.tan(np.deg2rad(30))
    kx = np.arange(1.0, 51.0)
    k = np.hypot(kx, ky)
    weight = np.exp(-0.5 * ((kx - k0) * 0.2) ** 2)
    weight /= weight.sum()
    phase = (x[..., None] + 1) * kx
    scalar = np.cos(phase) @ weight
    transverse = np.sin(phase) @ (weight * ky / k)
    axial = np.cos(phase) @ (weight * kx / k)
    s, c = np.sin(ky * y), np.cos(ky * y)
    if family == "TM":
        return np.stack((scalar * s, transverse * c, -axial * s), axis=-1)
    return np.stack((transverse * s, axial * c, scalar * c), axis=-1)


def interface(n, family, threads):
    """Compare only the incident half after the packet has crossed the degree step."""
    x, y = np.linspace(-2, 2, 4 * n + 1), np.linspace(0, 0.25, n // 4 + 1)
    duration = 2.2
    ref = Simplex(3, 2)
    for left, right in ((2, 3), (3, 2)):
        mixed = build(x, y, family, (left, right), "rk4")
        native = build(x, y, family, (left, left), "rk4")
        op = mixed.op
        upstream = op.xyz[:, :, 0].mean(axis=1) < 0
        steps = 4 * int(np.ceil(duration / (4 * min(op.dt_limit, native.op.dt_limit))))

        def initial(xy):
            return packet(family, xy)

        for mult in (1, 2):
            count = steps * mult
            dt = duration / count
            _, field, mixed_energy = advance(mixed, initial, count, dt, None, threads)
            _, uniform, baseline = advance(native, initial, count, dt, None, threads)
            difference = field - native.op.ref.basis(ref.nodes) @ uniform
            difference[~upstream] = 0
            ratio = op.energy(difference) / baseline
            yield dict(
                mode=family,
                n=n,
                left=left,
                right=right,
                dofs=mixed.size,
                steps=count,
                dt=dt,
                upstream_residual_db=10 * np.log10(ratio),
                upstream_energy_ratio=ratio,
                uniform_retained_energy=native.op.energy(uniform) / baseline,
                mixed_retained_energy=op.energy(field) / mixed_energy,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("cavity", "interface", "both", "high-order"), default="both"
    )
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", help="Run only the coarsest mesh")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = (("cavity", (4, 8, 12)), ("interface", (12, 16, 24)))
    if args.case == "high-order":
        cases = (("high-order", (2, 3, 4)),)
    for case, levels in cases:
        if args.case not in (case, "both"):
            continue
        with (args.output / (case + ".csv")).open("x", newline="") as f:
            writer = None
            for n in levels[:1] if args.quick else levels:
                for family in ("TM", "TE"):
                    methods = ("rk4",) if case == "interface" else ("rk4", "lts-ab3")
                    for method in methods:
                        run = (
                            cavity(n, family, method, args.threads, high_order=case == "high-order")
                            if case != "interface"
                            else interface(n, family, args.threads)
                        )
                        for row in run:
                            if writer is None:
                                writer = csv.DictWriter(
                                    f, fieldnames=list(row), lineterminator="\n"
                                )
                                writer.writeheader()
                            data = {
                                k: v if isinstance(v, str) else f"{v:.12g}" for k, v in row.items()
                            }
                            writer.writerow(data)
                            f.flush()
                            print(data, flush=True)


if __name__ == "__main__":
    main()
