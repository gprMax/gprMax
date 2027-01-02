"""Port-order convergence, trace transfer and physical polarization channels."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.port_projection import trace_projection
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.vector_modes import ApertureFEM, port_order
from gprMax.dgtd.vector_port import _launch_channel, _power_and_duals


def _port(xy, tri, order=2, **kwargs):
    medium = np.tile([1 / epsilon_0, 1 / mu_0, 0, 0, np.sqrt(mu_0 / epsilon_0)], (len(tri), 1))
    return ApertureFEM(xy, tri, medium, Simplex(order, 2).nodes, order=order, **kwargs)


def _rings(symmetry=16, jitter=0.0, inner=0.0):
    # 32 fixed rim facets. Alternating diagonals preserve 16-fold symmetry
    # unless the interior nodes are perturbed.
    theta = 2 * np.pi * np.arange(32) / 32
    unit = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    rng = np.random.default_rng(212)
    rings = []
    for j, r in enumerate(np.linspace(inner, 0.012, 4)):
        if 0 < j < 3:
            r = r + 0.0008 * np.cos(symmetry * theta) + jitter * rng.uniform(-1.0, 1.0, len(theta))
        rings.append(unit * np.asarray(r)[..., None])
    if inner:
        points = np.concatenate(rings)
        t, base = [], 32
    else:
        points = np.vstack(([0.0, 0.0], *rings[1:]))
        t = [(0, j + 1, (j + 1) % 32 + 1) for j in range(32)]
        base = 33
    for start in range(base, len(points), 32):
        for j in range(32):
            a, b = start + j, start + (j + 1) % 32
            if j % 2:
                t.extend(((a - 32, a, b - 32), (a, b, b - 32)))
            else:
                t.extend(((a - 32, a, b), (a - 32, b, b - 32)))
    return points, np.asarray(t)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_aperture_order_controls(p):
    assert port_order("auto", p) == min(p, 2)
    assert port_order("match", p) == p
    assert port_order(p, p) == p
    for bad in (p + 1, False, 0, 1.5, "P2", None):
        with pytest.raises(ValueError, match="element_order"):
            port_order(bad, p)


@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
@pytest.mark.parametrize(
    "control,error",
    [
        ({"element_order": 3}, "element_order"),
        ({"symmetry": "C∞v"}, "symmetry"),
        ({"symmetry": "Cs", "mode_polarizations": "y"}, "mode_polarizations"),
    ],
)
def test_geometry_only_checks_port_controls(owner, control, error):
    domain = owner(p1=(-0.01,) * 3, p2=(0.01,) * 3)
    domain.add(
        g.EigenmodePort(
            port=1,
            p1=(0, 0, 0),
            p2=(0.004, 0.004, 0),
            direction="+",
            modes=(1,),
            matched=True,
            **control,
        )
    )
    with pytest.raises(ValueError, match=error):
        domain.make_spec()


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_trace_projection_conserves_a_polynomial_and_discontinuous_mean(p):
    ref = Simplex(p, 2)
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    op = SimpleNamespace(ref=SimpleNamespace(triangle=ref), vertices=vertices)
    source = np.array([[0, 1, 2], [0, 2, 3]])

    def profile(faces):
        x, y = (ref.nodes @ vertices[faces])[..., :2].transpose(2, 0, 1)
        return np.stack((x**p + 2 * y**p, (x + 1j * y) ** p), -1)

    for target in (np.array([[2, 0, 3], [1, 0, 2]]), np.array([[3, 1, 0], [3, 2, 1]])):
        apply, _ = trace_projection(op, source, target, [0, 1])
        np.testing.assert_allclose(apply(profile(source)), profile(target), atol=1e-12)
    jump = np.broadcast_to(np.array([-1.0, 1.0])[:, None, None], (2, ref.count, 1))
    mean = (ref.mass @ apply(jump)).sum(axis=1)
    np.testing.assert_allclose(mean, 0, atol=1e-13)
    with pytest.raises(ValueError, match="same cross section"):
        trace_projection(op, source[:1], target, [0, 1])


def test_higher_order_line_integral_on_coaxial_tem():
    # Cumulative voltage, physical mass and E/H impedance all enter Z0.
    xy, tri = _rings(inner=0.005)
    fem = _port(xy, tri, order=4)
    frame = fem.track(fem.solve(3e9, 2))
    volts = fem.terminal_voltages(frame)
    assert np.isfinite(volts[0]) and np.isnan(volts[1])
    z = abs(volts[0]) ** 2 / 2
    np.testing.assert_allclose(z, np.sqrt(mu_0 / epsilon_0) * np.log(0.012 / 0.005) / (2 * np.pi), rtol=0.001)


@pytest.mark.parametrize("n", [4, 8, 16])
def test_aperture_and_mesh_symmetry_are_independent(n):
    xy, tri = _rings(n)
    fem = _port(xy, tri)
    frame = fem.track(fem.solve(24e9, 18))
    assert frame.symmetry == 32 and frame.mesh_symmetry == n
    assert (0, 1) in frame.groups
    assert (abs(frame.beta[3] - frame.beta[4]) < 1e-8) == (n >= 8)
    assert (abs(frame.beta[12] - frame.beta[13]) < 1e-8) == (n == 16)
    if n == 16:
        # A higher azimuthal pair has vanishing transverse mean.
        assert (12, 13) in frame.groups
        assert frame.channel_residual[12:14].max() < 1e-7
        assert frame.divergence[12:14].max() < 1e-7
        # A user axis for TE11 must leave the zero-mean TE21 pair available.
        oriented = fem.track(fem.solve(14e9, 6), requested_modes=(1, 2, 4, 5), mode_polarizations="y")
        assert (0, 1) in oriented.groups and (3, 4) in oriented.groups


def test_perturbed_mesh_preserves_split_roots_and_launch_phase():
    fem = _port(*_rings(8, jitter=0.00023), symmetry="C16v")
    raw = fem.solve(14e9, 4)
    beta = raw.beta.copy()
    frame = fem.track(raw, mode_polarizations="y", requested_modes=(1,))
    assert frame.mesh_symmetry == 1 and frame.symmetry == 16
    assert (0, 1) in frame.groups and abs(beta[0] - beta[1]) > 1e-7
    assert not frame.is_eigenmode[:2].any()
    np.testing.assert_array_equal(beta, frame.beta)
    assert np.linalg.norm(frame.transform[:2, :2] - np.diag(frame.transform.diagonal()[:2])) > 0.01
    e, h, dh, de, _, power = _power_and_duals(frame.electric[:2], frame.magnetic[:2], fem.mass)
    assert power.all()
    distance = 0.12
    # Propagating a compensated launch back to the reference cut must
    # cancel the orthogonal polarization, even for a one-channel request.
    es, hs = _launch_channel(frame, e, h, 0, distance)
    v = np.einsum("fqd,mfqd->m", es, fem.mass @ dh)
    i = np.einsum("fqd,mfqd->m", hs, fem.mass @ de)
    np.testing.assert_allclose(v, i, atol=1e-11)
    received = frame.propagation(distance)[:2, :2] @ v
    np.testing.assert_allclose(received, [np.exp(-1j * beta[0] * distance), 0], atol=1e-10)
    again = fem.track(fem.solve(15e9, 4), frame, mode_polarizations="y", requested_modes=(1,))
    assert np.all(again.overlap[:2] > 0.999)
    assert np.all(_power_and_duals(again.electric[:2], again.magnetic[:2], fem.mass)[-1])
    # An existing span must meet the same spectral criterion as a new one.
    gap = again.gap[0] / 2
    fresh = fem.track(fem.solve(15e9, 4), gap=gap)
    assert (0, 1) not in fresh.groups
    continued = fem.track(fem.solve(15e9, 4), frame, gap=gap)
    assert (0, 1) not in continued.groups


def test_te21_pair_survives_square_root_splitting_near_cutoff():
    # An asymmetric interior mesh splits the two polarizations of a round
    # guide. Locate their actual discrete cutoffs from the vacuum dispersion.
    fem = _port(*_rings(8, jitter=5e-5), symmetry="C16v")
    gap = 1e-5
    first = fem.track(fem.solve(14e9, 6), gap=gap)
    assert (3, 4) in first.groups
    cutoffs = np.sqrt(first.frequency**2 - (first.beta[3:5] * c / (2 * np.pi)) ** 2).real
    frequency = 1.00005 * max(cutoffs)
    raw = fem.solve(frequency, 6)
    beta = raw.beta[3:5].copy()
    a, b = beta * c / (2 * np.pi * frequency)
    assert 10 * gap < abs(a - b) < 1e-3
    assert abs(a**2 - b**2) < gap
    # Discovery at cutoff works even without an earlier anchor.
    fresh = fem.track(fem.solve(frequency, 6), gap=gap)
    assert (3, 4) in fresh.groups
    np.testing.assert_allclose(fresh.gap[3:5], abs(a**2 - b**2), rtol=1e-6)
    continued = fem.track(raw, first, gap=gap)
    assert (3, 4) in continued.groups
    assert min(continued.overlap[3:5]) > 0.8
    np.testing.assert_allclose(np.sort_complex(continued.beta[3:5]), np.sort_complex(beta))


def test_rotation_only_group_cannot_authorize_polarization_of_split_roots():
    fem = _port(*_rings(8, jitter=0.00023), symmetry="C16")
    raw = fem.solve(14e9, 4)
    assert raw.aperture_group.name == "C16"
    assert abs(raw.beta[0] - raw.beta[1]) > 1e-7
    with pytest.raises(ValueError, match="mode_polarizations.*C16"):
        fem.track(raw, mode_polarizations="y", requested_modes=(1,))


def test_small_anisotropy_and_one_impedance_edge_break_symmetry():
    xy, t = _rings(8)

    def tensors(f):
        eps = np.tile(epsilon_0 * np.array([1.00001, 1.0, 1.0]), (len(t), 1))
        return eps, np.full_like(eps, mu_0)

    fem = _port(xy, t, frequency_tensors=tensors)
    frame = fem.track(fem.solve(14e9, 4))
    assert frame.symmetry == 2 and 0 < frame.gap[0] < 1e-5
    assert (0, 1) not in frame.groups
    with pytest.raises(ValueError, match="spectrally resolved"):
        fem.track(fem.solve(14e9, 4), degenerate=(1, 2))
    with pytest.raises(ValueError, match="material"):
        _port(xy, t, frequency_tensors=tensors, symmetry="C8v").solve(14e9, 4)
    edge = (len(xy) - 2, len(xy) - 1)
    with pytest.raises(ValueError, match="wall"):
        _port(xy, t, wall_impedances={edge: 0.02}, symmetry="C8v")
    fem = _port(xy, t, symmetry=None)
    assert fem.solve(14e9, 2).symmetry == 0
